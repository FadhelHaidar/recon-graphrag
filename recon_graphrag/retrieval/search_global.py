"""Global search: community-report-based scored map-reduce retrieval.

Selects community reports dynamically or at one level, shuffles for unbiased ordering,
packs into token-budgeted batches, runs parallel map calls that score
helpfulness, filters and sorts by score, and reduces into a final answer.

The optional ``map_strategy="scored_points"`` replaces batch-level answers
with strict-schema scored points selected into one budgeted context envelope.
"""

from __future__ import annotations

import asyncio
import logging
import random as _random
import time
from typing import Any

from recon_graphrag.graphdb.base import GraphStore
from recon_graphrag.llm.base import BaseLLM
from recon_graphrag.models.artifacts import Citation
from recon_graphrag.models.types import SearchResult
from recon_graphrag.observability import (
    run_scope,
    token_stage,
    track_usage,
    usage_snapshot,
)
from recon_graphrag.retrieval._common import (
    ALLOWED_REFERENCE_TYPES,
    extract_json_object,
    extract_report_json_refs,
    extract_report_text_refs,
)
from recon_graphrag.retrieval._global_helpers import (
    GlobalSearchDiagnostics,
    MapBatch,
    PartialAnswer,
    _diag_to_dict,
    _MapPointsError,
    _parse_rating_json,
    build_point_partial,
    create_map_batches,
    pack_point_context,
    pack_reduce_partials,
    parse_json_object,
    parse_map_response,
    parse_point_response,
)
from recon_graphrag.retrieval._global_prompts import (
    DEFAULT_MAP_PROMPT,
    DEFAULT_POINT_MAP_PROMPT,
    DEFAULT_REDUCE_PROMPT,
    GENERAL_KNOWLEDGE_INSTRUCTION,
    GLOBAL_POINT_RESPONSE_FORMAT,
    GLOBAL_RATING_PROMPT,
    GLOBAL_RATING_RESPONSE_FORMAT,
    MAP_STRATEGIES,
    POINT_OMITTED_NOTICE,
)
from recon_graphrag.retrieval.citations import resolve_reference_citations
from recon_graphrag.retrieval.community_levels import (
    CommunityLevelSelector,
    resolve_community_level,
)
from recon_graphrag.retrieval.graph_evidence import GraphEvidenceBuilder
from recon_graphrag.utils.tokens import ApproximateTokenCounter, TokenCounter

logger = logging.getLogger(__name__)

# Cypher LIMIT value used when no report limit is configured.
_UNBOUNDED_ROWS = 2**31 - 1


class GlobalSearchRetriever:
    """Global search: dynamic or fixed-level reports, scored map-reduce."""

    def __init__(
        self,
        graph_store: GraphStore,
        llm: BaseLLM,
        map_prompt: str | None = None,
        reduce_prompt: str | None = None,
        graph_name: str = "entity-graph",
        token_counter: TokenCounter | None = None,
        map_budget_tokens: int = 12000,
        reduce_budget_tokens: int = 12000,
        map_concurrency: int = 5,
        max_map_calls: int | None = None,
        max_reports: int | None = None,
        max_map_tokens: int | None = None,
        allow_general_knowledge: bool = False,
        track_token_usage: bool = True,
        *,
        map_strategy: str = "batch",
    ):
        if map_strategy not in MAP_STRATEGIES:
            raise ValueError(
                f"map_strategy must be one of {MAP_STRATEGIES}, got {map_strategy!r}"
            )
        self.graph_store = graph_store
        self.llm = track_usage(llm) if track_token_usage else llm
        self.map_strategy = map_strategy
        default_prompt = (
            DEFAULT_POINT_MAP_PROMPT
            if map_strategy == "scored_points"
            else DEFAULT_MAP_PROMPT
        )
        self.map_prompt = map_prompt or default_prompt
        self.reduce_prompt = reduce_prompt or DEFAULT_REDUCE_PROMPT
        self.graph_name = graph_name
        self.token_counter = token_counter or ApproximateTokenCounter()
        self.map_budget_tokens = map_budget_tokens
        self.reduce_budget_tokens = reduce_budget_tokens
        self.map_concurrency = map_concurrency
        self.max_map_calls = max_map_calls
        self.max_reports = max_reports
        self.max_map_tokens = max_map_tokens
        self.allow_general_knowledge = allow_general_knowledge

    def _finish_search_result(
        self,
        *,
        query: str,
        start: float,
        diag: GlobalSearchDiagnostics,
        answer: str,
        context: str = "",
        citations: list[Citation] | None = None,
        graph: dict | None = None,
        extra_metadata: dict | None = None,
        synthesis_skipped: bool = False,
    ) -> SearchResult:
        diag.elapsed_ms = int((time.monotonic() - start) * 1000)
        metadata = {**_diag_to_dict(diag), **(extra_metadata or {})}
        if synthesis_skipped:
            metadata["synthesize_response"] = False
            metadata["response_synthesis_skipped"] = True
        token_usage = usage_snapshot(self.llm)
        if token_usage is not None:
            metadata["token_usage"] = token_usage
        return SearchResult(
            query=query,
            mode="global",
            answer=answer,
            context=context,
            metadata=metadata,
            citations=list(citations) if citations is not None else [],
            graph=graph if graph is not None else {},
        )

    @staticmethod
    def _alias_reports(
        reports: list[dict], diag: GlobalSearchDiagnostics
    ) -> tuple[list[dict], dict[str, dict]]:
        diag.selected_report_keys = [
            {"community_id": str(r["id"]), "level": r["level"]} for r in reports
        ]
        # IDs are only unique within a level; opaque aliases avoid map ambiguity.
        counts: dict[str, int] = {}
        for report in reports:
            rid = str(report["id"])
            counts[rid] = counts.get(rid, 0) + 1
        report_keys: dict[str, dict] = {}
        mapped_reports = []
        reserved_ids = set(counts)
        for index, report in enumerate(reports):
            rid = str(report["id"])
            alias = rid
            if counts[rid] > 1:
                alias = f"selected-report:{index}"
                while alias in reserved_ids:
                    alias += ":"
                reserved_ids.add(alias)
            report_keys[alias] = {"community_id": rid, "level": report["level"]}
            mapped_reports.append({**report, "id": alias})
        return mapped_reports, report_keys

    async def search(
        self,
        query: str,
        community_level: CommunityLevelSelector = None,
        random_seed: int | None = 42,
        synthesize_response: bool = True,
        include_graph_evidence: bool = False,
    ) -> SearchResult:
        """Run global search over community reports."""
        point_mode = self.map_strategy == "scored_points"
        if point_mode:
            if synthesize_response:
                raise ValueError(
                    "map_strategy='scored_points' returns evidence context and "
                    "requires synthesize_response=False"
                )
            if getattr(self.llm, "supports_structured_output", None) is False:
                raise ValueError(
                    "map_strategy='scored_points' requires an LLM adapter with "
                    "structured output support"
                )

        with run_scope():
            start = time.monotonic()
            dynamic = community_level is None
            diag = GlobalSearchDiagnostics(
                random_seed=random_seed,
                selection_mode="dynamic" if dynamic else "static",
            )

            resolved_level = await asyncio.to_thread(
                resolve_community_level,
                self.graph_store,
                self.graph_name,
                community_level,
            )
            if resolved_level is None and not dynamic:
                return self._finish_search_result(
                    query=query,
                    start=start,
                    diag=diag,
                    answer="Global search requires an explicit community level.",
                )

            diag.selected_level = resolved_level
            phase_start = time.monotonic()
            if dynamic:
                reports = await self._select_reports(query, diag)
            else:
                assert resolved_level is not None
                diag.levels_visited = [resolved_level]
                reports = await asyncio.to_thread(
                    self._read_reports, resolved_level, self.max_reports
                )
            diag.reports_available = len(reports)
            logger.debug(
                "global phase=read ms=%d reports=%d",
                int((time.monotonic() - phase_start) * 1000),
                len(reports),
            )
            if not reports:
                answer = (
                    "No relevant information found in community reports."
                    if dynamic and diag.reports_rated
                    else "No community reports found at the specified level."
                )
                return self._finish_search_result(
                    query=query, start=start, diag=diag, answer=answer
                )

            reports = [r for r in reports if r.get("report_text", "").strip()]
            diag.reports_used = len(reports)
            if not reports:
                return self._finish_search_result(
                    query=query,
                    start=start,
                    diag=diag,
                    answer="All community reports at this level are empty.",
                )

            mapped_reports, report_keys = self._alias_reports(reports, diag)
            reports = self._shuffle(mapped_reports, random_seed)
            if dynamic and self.max_reports is not None:
                reports = reports[: self.max_reports]
            diag.reports_used = len(reports)

            batches = self._create_batches(
                query,
                reports,
                max_batches=self.max_map_calls,
                max_tokens=self.max_map_tokens,
            )
            diag.map_batches = len(batches)

            phase_start = time.monotonic()
            partials = await self._map_phase(query, batches)
            diag.map_succeeded = sum(1 for p in partials if p.error is None)
            diag.map_failed = sum(1 for p in partials if p.error is not None)
            logger.debug(
                "global phase=map ms=%d batches=%d failed=%d concurrency=%d",
                int((time.monotonic() - phase_start) * 1000),
                len(batches),
                diag.map_failed,
                self.map_concurrency,
            )

            scored = [p for p in partials if p.error is None and p.helpfulness > 0]
            diag.map_filtered_zero = diag.map_succeeded - len(scored)

            point_meta: dict = {}
            point_context = ""
            point_evidence: list[PartialAnswer] = []
            if point_mode:
                point_context, point_meta, point_evidence = self._point_context(
                    query, partials, diag
                )
            if point_mode and point_meta["context_failed"]:
                return self._finish_search_result(
                    query=query,
                    start=start,
                    diag=diag,
                    answer="",
                    extra_metadata=point_meta,
                    synthesis_skipped=True,
                )

            use_general_knowledge = False
            if not scored:
                if not self.allow_general_knowledge:
                    return self._finish_search_result(
                        query=query,
                        start=start,
                        diag=diag,
                        answer="No relevant information found in community reports.",
                        extra_metadata=point_meta,
                    )
                use_general_knowledge = True
                scored = [p for p in partials if p.error is None]

            scored.sort(key=lambda p: (-p.helpfulness, p.batch_id))

            if not synthesize_response:
                context = point_context if point_mode else self._partials_context(scored)
                evidence = point_evidence if point_mode else scored
                citations = await self._resolve_citations_logged(
                    diag, evidence, report_keys
                )
                diag.reduce_partials_used = 0
                graph = (
                    await self._graph_evidence(
                        evidence, report_keys, synthesis_included=False
                    )
                    if include_graph_evidence
                    else {}
                )
                return self._finish_search_result(
                    query=query,
                    start=start,
                    diag=diag,
                    answer="",
                    context=context,
                    citations=citations,
                    graph=graph,
                    extra_metadata=point_meta,
                    synthesis_skipped=True,
                )

            usable = (
                scored
                if use_general_knowledge
                else [p for p in scored if isinstance(p.answer, str) and p.answer.strip()]
            )
            retained, partial_text = self._pack_reduce_partials(usable)
            direct: PartialAnswer | None = None
            if not retained and not use_general_knowledge:
                direct = usable[0] if usable else None
                if direct is None:
                    return self._finish_search_result(
                        query=query,
                        start=start,
                        diag=diag,
                        answer="No relevant information found in community reports.",
                    )
                retained = [direct]
                logger.debug(
                    "global phase=reduce skipped=no_whole_partial_fits batch=%s",
                    direct.batch_id,
                )

            if direct is not None:
                answer = direct.answer
            else:
                phase_start = time.monotonic()
                answer = await self._synthesize(
                    query, partial_text, use_general_knowledge=use_general_knowledge
                )
                diag.reduce_partials_used = len(retained)
                logger.debug(
                    "global phase=reduce ms=%d partials=%d",
                    int((time.monotonic() - phase_start) * 1000),
                    len(retained),
                )

            context = self._partials_context(retained)
            citations = await self._resolve_citations_logged(
                diag, retained, report_keys
            )

            phase_start = time.monotonic()
            graph = (
                await self._graph_evidence(
                    retained, report_keys, synthesis_included=direct is None
                )
                if include_graph_evidence
                else {}
            )
            logger.debug(
                "global phase=evidence ms=%d enabled=%s",
                int((time.monotonic() - phase_start) * 1000),
                include_graph_evidence,
            )

            result = self._finish_search_result(
                query=query,
                start=start,
                diag=diag,
                answer=answer,
                context=context,
                citations=citations,
                graph=graph,
            )
            logger.debug(
                "global total ms=%d level=%s reports=%d batches=%d",
                diag.elapsed_ms,
                resolved_level,
                diag.reports_used,
                diag.map_batches,
            )
            return result

    async def _resolve_citations_logged(
        self,
        diag: GlobalSearchDiagnostics,
        evidence: list[PartialAnswer],
        report_keys: dict[str, dict],
    ) -> list[Citation]:
        phase_start = time.monotonic()
        citations = await asyncio.to_thread(
            self._resolve_source_citations, diag, evidence, report_keys
        )
        logger.debug(
            "global phase=citations ms=%d refs=%d citations=%d",
            int((time.monotonic() - phase_start) * 1000),
            diag.source_references_extracted,
            diag.source_citations_resolved,
        )
        return citations

    @staticmethod
    def _eligible_report(report: dict, level: int) -> bool:
        text = report.get("report_text")
        return (
            report.get("id") is not None
            and type(report.get("level")) is int
            and report["level"] == level
            and isinstance(text, str)
            and bool(text.strip())
            and report.get("report_status") != "failed"
        )

    async def _rate_reports(self, query: str, reports: list[dict]) -> list[tuple[int, str | None]]:
        """Rate a frontier using a bounded number of cancellable workers."""
        results: list[tuple[int, str | None]] = [(1, None)] * len(reports)
        pending = iter(enumerate(reports))

        async def worker() -> None:
            for index, report in pending:
                prompt = (
                    GLOBAL_RATING_PROMPT
                    + f"Question: {query}\nCommunity report:\n{report['report_text']}"
                )
                kwargs = {}
                if getattr(self.llm, "supports_structured_output", None) is not False:
                    kwargs["response_format"] = GLOBAL_RATING_RESPONSE_FORMAT
                try:
                    with token_stage("retrieval.global_selection"):
                        response = await self.llm.ainvoke(prompt, **kwargs)
                except Exception:
                    results[index] = (1, "provider_error")
                    continue
                try:
                    value = _parse_rating_json(response.content)
                    if (
                        not isinstance(value, dict)
                        or not isinstance(value.get("reason"), str)
                        or type(value.get("rating")) is not int
                        or not 0 <= value["rating"] <= 5
                    ):
                        raise ValueError("invalid rating")
                    results[index] = (value["rating"], None)
                except (ValueError, TypeError, AttributeError):
                    results[index] = (1, "invalid_response")

        tasks = [
            asyncio.create_task(worker())
            for _ in range(min(len(reports), max(1, self.map_concurrency)))
        ]
        try:
            await asyncio.gather(*tasks)
        finally:
            for task in tasks:
                if not task.done():
                    task.cancel()
            await asyncio.gather(*tasks, return_exceptions=True)
        return results

    async def _select_reports(
        self, query: str, diag: GlobalSearchDiagnostics
    ) -> list[dict]:
        eligible_by_level: dict[int, dict[tuple[str, int], dict]] = {}
        visited: set[tuple[str, int]] = set()
        selected: dict[tuple[str, int], dict] = {}
        parents: dict[tuple[str, int], set[tuple[str, int]]] = {}

        async def read_level(level: int) -> dict[tuple[str, int], dict]:
            if level not in eligible_by_level:
                # Child API omits status; intersect with the status-filtered read.
                reports = await asyncio.to_thread(self._read_reports, level)
                eligible_by_level[level] = {
                    (str(report["id"]), level): report
                    for report in reports
                    if self._eligible_report(report, level)
                }
            return eligible_by_level[level]

        fallback_level = 0
        frontier = await read_level(0)
        while True:
            candidates = [frontier[key] for key in sorted(frontier) if key not in visited]
            for report in candidates:
                if report["level"] not in diag.levels_visited:
                    diag.levels_visited.append(report["level"])
            if fallback_level not in diag.levels_visited:
                diag.levels_visited.append(fallback_level)
            ratings = await self._rate_reports(query, candidates)
            next_frontier = {}
            for report, (rating, error) in zip(candidates, ratings, strict=True):
                key = (str(report["id"]), report["level"])
                visited.add(key)
                diag.reports_rated += 1
                if error:
                    diag.rating_errors += 1
                    diag.rating_error_counts[error] = diag.rating_error_counts.get(error, 0) + 1
                if rating == 0:
                    diag.valid_rejections += 1
                    continue
                selected[key] = report
                for parent in parents.get(key, ()):
                    selected.pop(parent, None)
                child_level = report["level"] + 1
                children = await asyncio.to_thread(
                    self.graph_store.get_child_community_reports,
                    self.graph_name,
                    str(report["id"]),
                    report["level"],
                    child_level,
                )
                for child in children:
                    if not self._eligible_report(child, child_level):
                        continue
                    child_key = (str(child["id"]), child_level)
                    child_rows = await read_level(child_level)
                    if child_key not in child_rows:
                        continue
                    parents.setdefault(child_key, set()).add(key)
                    if child_key not in visited:
                        next_frontier[child_key] = child_rows[child_key]
            if next_frontier:
                frontier = next_frontier
            elif not selected and fallback_level < 2:
                fallback_level += 1
                diag.fallback_levels_attempted.append(fallback_level)
                frontier = await read_level(fallback_level)
            else:
                break
        diag.levels_visited.sort()
        return [selected[key] for key in sorted(selected)]

    async def _graph_evidence(
        self,
        partials: list[PartialAnswer],
        report_keys: dict[str, dict],
        *,
        synthesis_included: bool,
    ) -> dict:
        """Expand the reports behind ``partials`` into entities and edges."""
        try:
            report_ids = self._resolve_used_report_ids(partials)
        except Exception:  # noqa: BLE001 - report selection is best effort
            report_ids = []
        builder = GraphEvidenceBuilder(
            graph_name=self.graph_name, mode="global", graph_store=self.graph_store
        )
        contributing_keys = [report_keys[rid] for rid in report_ids if rid in report_keys]
        levels = {key["level"] for key in contributing_keys}
        await builder.expand_communities(contributing_keys, origin="report")
        builder.set_provenance(
            retained_batches=sorted(p.batch_id for p in partials),
            contributing_reports=[key["community_id"] for key in contributing_keys],
            contributing_report_keys=contributing_keys,
            community_level=next(iter(levels)) if len(levels) == 1 else None,
            report_selection=(
                "retained_point_reports"
                if self.map_strategy == "scored_points"
                else "map_reported_else_batch"
            ),
            synthesis_included=synthesis_included,
        )
        return builder.build()

    def _read_reports(
        self, level: int, max_reports: int | None = None
    ) -> list[dict]:
        """Read community reports at a level, optionally bounded at the DB."""
        report_limit = _UNBOUNDED_ROWS if max_reports is None else max_reports
        query = """
        MATCH (c:Community {graph_name: $graph_name, level: $level})
        WHERE coalesce(c.report_status, 'success') <> 'failed'
          AND c.report_text <> ''
        RETURN c.id AS id,
               c.level AS level,
               c.report_text AS report_text
        ORDER BY c.id
        LIMIT $report_limit
        """
        return self.graph_store.execute_query(
            query,
            {
                "graph_name": self.graph_name,
                "level": level,
                "report_limit": report_limit,
            },
        )

    def _resolve_source_citations(
        self,
        diag: GlobalSearchDiagnostics,
        scored: list[PartialAnswer],
        report_keys: dict[str, dict],
    ) -> list[Citation]:
        """Resolve citations from explicit map refs and used community reports."""
        references: list[dict] = []
        seen_refs: set[tuple[str, str]] = set()
        errors: list[str] = []

        def _collect(raw_refs: list[dict]) -> None:
            for ref in raw_refs:
                if not isinstance(ref, dict):
                    continue
                target_type = str(ref.get("target_type", "")).strip()
                target_id = str(ref.get("target_id", "")).strip()
                if target_type not in ALLOWED_REFERENCE_TYPES or not target_id:
                    continue
                key = (target_type, target_id)
                if key not in seen_refs:
                    seen_refs.add(key)
                    references.append({"target_type": target_type, "target_id": target_id})

        for partial in scored:
            _collect(partial.references)

        used_report_ids: list[str] = []
        try:
            used_report_ids = self._resolve_used_report_ids(scored)
        except Exception as e:
            errors.append(f"report-id resolution failed: {e}")

        diag.source_report_ids_used = len(used_report_ids)

        try:
            ids_by_level: dict[int, list[str]] = {}
            for rid in used_report_ids:
                if rid in report_keys:
                    key = report_keys[rid]
                    ids_by_level.setdefault(key["level"], []).append(key["community_id"])
            reports = [
                report
                for level, ids in sorted(ids_by_level.items())
                for report in self._read_report_references(level, ids)
            ]
        except Exception as e:
            errors.append(f"report reference lookup failed: {e}")
            reports = []

        for report in reports:
            try:
                json_refs = self._extract_report_json_refs(report.get("report_json"))
                if json_refs:
                    _collect(json_refs)
                else:
                    _collect(
                        self._extract_report_text_refs(report.get("report_text", ""))
                    )
            except Exception as e:
                errors.append(
                    f"reference extraction failed for {report.get('id')}: {e}"
                )

        diag.source_references_extracted = len(references)

        citations: list[Citation] = []
        try:
            citations = resolve_reference_citations(
                self.graph_store, self.graph_name, references
            )
        except Exception as e:
            errors.append(f"citation resolution failed: {e}")

        diag.source_citations_resolved = len(citations)
        diag.source_resolution_errors = errors
        return citations

    @staticmethod
    def _resolve_used_report_ids(partials: list[PartialAnswer]) -> list[str]:
        """Select validated community report IDs used by helpful partials."""
        used: list[str] = []
        seen: set[str] = set()
        for partial in partials:
            batch_ids = set(partial.batch_report_ids)
            returned = [str(r) for r in (partial.report_ids or [])]
            valid = [r for r in returned if r in batch_ids]
            if not valid:
                valid = list(partial.batch_report_ids)
            for rid in valid:
                if rid and rid not in seen:
                    seen.add(rid)
                    used.append(rid)
        return used

    def _read_report_references(
        self, level: int, report_ids: list[str]
    ) -> list[dict]:
        """Fetch report JSON and rendered text for selected report IDs."""
        if not report_ids:
            return []
        query = """
        MATCH (c:Community {graph_name: $graph_name, level: $level})
        WHERE c.id IN $report_ids
        RETURN c.id AS id,
               c.report_json AS report_json,
               c.report_text AS report_text
        ORDER BY c.id
        """
        return self.graph_store.execute_query(
            query,
            {
                "graph_name": self.graph_name,
                "level": level,
                "report_ids": report_ids,
            },
        )

    @staticmethod
    def _extract_report_json_refs(report_json: str | None) -> list[dict]:
        return extract_report_json_refs(report_json)

    @staticmethod
    def _extract_report_text_refs(report_text: str) -> list[dict]:
        return extract_report_text_refs(report_text)

    @staticmethod
    def _shuffle(reports: list[dict], seed: int | None) -> list[dict]:
        """Shuffle reports with a reproducible seed."""
        shuffled = list(reports)
        rng = _random.Random(seed)
        rng.shuffle(shuffled)
        return shuffled

    def _create_batches(
        self,
        query: str,
        reports: list[dict],
        max_batches: int | None = None,
        max_tokens: int | None = None,
    ) -> list[MapBatch]:
        return create_map_batches(
            query=query,
            reports=reports,
            map_prompt=self.map_prompt,
            map_budget_tokens=self.map_budget_tokens,
            counter=self.token_counter,
            max_batches=max_batches,
            max_tokens=max_tokens,
        )

    def _point_context(
        self,
        query: str,
        partials: list[PartialAnswer],
        diag: GlobalSearchDiagnostics,
    ) -> tuple[str, dict, list[PartialAnswer]]:
        return pack_point_context(
            query,
            partials,
            diag,
            counter=self.token_counter,
            budget=self.reduce_budget_tokens,
        )

    def _point_partial(self, batch: MapBatch, response: Any) -> PartialAnswer:
        return build_point_partial(batch, response)

    async def _map_phase(
        self, query: str, batches: list[MapBatch]
    ) -> list[PartialAnswer]:
        """Run map phase with bounded concurrency and bounded pending work."""
        point_mode = self.map_strategy == "scored_points"

        async def _process_batch(batch: MapBatch) -> PartialAnswer:
            prompt = self.map_prompt.format(query=query, batch_text=batch.text)
            if point_mode:
                try:
                    with token_stage("retrieval.global_map"):
                        response = await self.llm.ainvoke(
                            prompt, response_format=GLOBAL_POINT_RESPONSE_FORMAT
                        )
                    return self._point_partial(batch, response)
                except Exception as e:
                    # Fixed reason code only: provider text never reaches logs.
                    reason = (
                        e.reason
                        if isinstance(e, _MapPointsError)
                        else "provider_error"
                    )
                    logger.warning(
                        "global map batch %s failed: %s", batch.batch_id, reason
                    )
                    return PartialAnswer(
                        batch_id=batch.batch_id,
                        answer="",
                        helpfulness=0,
                        report_ids=batch.report_ids,
                        batch_report_ids=batch.report_ids,
                        error=reason,
                    )
            try:
                with token_stage("retrieval.global_map"):
                    response = await self.llm.ainvoke(prompt)
                data = self._parse_map_response(response.content)
                return PartialAnswer(
                    batch_id=batch.batch_id,
                    answer=data.get("answer", ""),
                    helpfulness=int(data.get("helpfulness", 0)),
                    report_ids=data.get("report_ids", batch.report_ids),
                    references=data.get("references", []),
                    batch_report_ids=batch.report_ids,
                )
            except Exception as e:
                return PartialAnswer(
                    batch_id=batch.batch_id,
                    answer="",
                    helpfulness=0,
                    report_ids=batch.report_ids,
                    batch_report_ids=batch.report_ids,
                    error=str(e),
                )

        pending = iter(list(enumerate(batches)))
        partials_by_position: list[PartialAnswer | None] = [None] * len(batches)

        async def _worker() -> None:
            for position, batch in pending:
                partials_by_position[position] = await _process_batch(batch)

        workers = [
            asyncio.create_task(_worker())
            for _ in range(max(int(self.map_concurrency), 1))
        ]
        try:
            await asyncio.gather(*workers)
        finally:
            for task in workers:
                if not task.done():
                    task.cancel()
            await asyncio.gather(*workers, return_exceptions=True)

        return [p for p in partials_by_position if p is not None]

    def _parse_map_response(self, content: str) -> dict:
        return parse_map_response(content)

    def _parse_point_response(self, response: Any) -> list[dict]:
        return parse_point_response(response)

    @staticmethod
    def _json_object(content: str) -> dict:
        return parse_json_object(content)

    @staticmethod
    def _extract_json_object(content: str) -> dict:
        return extract_json_object(content, raise_on_missing=True)

    @staticmethod
    def _partials_context(partials: list[PartialAnswer]) -> str:
        """Format partial answers as the global search context text."""
        return "\n\n---\n\n".join(
            f"[Batch {p.batch_id}] (score: {p.helpfulness})\n{p.answer}"
            for p in partials
        )

    def _pack_reduce_partials(
        self, partials: list[PartialAnswer]
    ) -> tuple[list[PartialAnswer], str]:
        return pack_reduce_partials(
            partials,
            counter=self.token_counter,
            budget=self.reduce_budget_tokens,
        )

    async def _synthesize(
        self, query: str, partial_text: str, *, use_general_knowledge: bool = False
    ) -> str:
        """Send the packed partial-answer text to the reduce LLM."""
        reduce_prompt = self.reduce_prompt
        if use_general_knowledge:
            reduce_prompt = reduce_prompt + GENERAL_KNOWLEDGE_INSTRUCTION
        prompt = reduce_prompt.format(query=query, partial_text=partial_text)
        with token_stage("retrieval.global_reduce"):
            response = await self.llm.ainvoke(prompt)
        return response.content
