"""Global search: scored-points community map-reduce with optional dynamic selection."""

from __future__ import annotations

import asyncio
import logging
import random as _random
import time

from recon_graphrag.graphdb.base import GraphStore
from recon_graphrag.llm.base import BaseLLM
from recon_graphrag.models.artifacts import Citation
from recon_graphrag.models.types import SearchResult
from recon_graphrag.observability import run_scope, token_stage, track_usage, usage_snapshot
from recon_graphrag.retrieval._common import (
    ALLOWED_REFERENCE_TYPES,
    extract_report_json_refs,
    extract_report_text_refs,
)
from recon_graphrag.retrieval._global_helpers import (
    DEFAULT_POINT_MAP_PROMPT,
    DEFAULT_REDUCE_PROMPT,
    GENERAL_KNOWLEDGE_INSTRUCTION,
    GLOBAL_POINT_RESPONSE_FORMAT,
    GLOBAL_RATING_PROMPT,
    GLOBAL_RATING_RESPONSE_FORMAT,
    GlobalSearchDiagnostics,
    MapBatch,
    PartialAnswer,
    _diag_to_dict,
    _MapPointsError,
    _parse_rating_json,
    build_point_partial,
    create_map_batches,
    pack_point_context,
    strip_report_refs,
)
from recon_graphrag.retrieval.citations import resolve_reference_citations
from recon_graphrag.retrieval.community_levels import (
    CommunityLevelSelector,
    resolve_community_level,
)
from recon_graphrag.retrieval.graph_evidence import GraphEvidenceBuilder
from recon_graphrag.utils.tokens import ApproximateTokenCounter, TokenCounter

logger = logging.getLogger(__name__)
_UNBOUNDED_ROWS = 2**31 - 1


class GlobalSearchRetriever:
    """Global search over community reports using dynamic selection and scored points."""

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
        map_concurrency: int = 16,
        max_map_calls: int | None = None,
        max_reports: int | None = None,
        max_map_tokens: int | None = None,
        allow_general_knowledge: bool = False,
        track_token_usage: bool = True,
        rating_llm: BaseLLM | None = None,
        rating_threshold: int = 1,
        max_level: int | None = 2,
        keep_parent: bool = False,
        use_community_summary: bool = False,
    ):
        if isinstance(rating_threshold, bool) or not isinstance(rating_threshold, int) or not 1 <= rating_threshold <= 5:
            raise ValueError("rating_threshold must be an integer between 1 and 5")
        if max_level is not None and (isinstance(max_level, bool) or not isinstance(max_level, int) or max_level < 0):
            raise ValueError("max_level must be None or a non-negative integer")
        self.graph_store = graph_store
        self.llm = track_usage(llm) if track_token_usage else llm
        self.rating_llm = (
            (track_usage(rating_llm) if track_token_usage else rating_llm)
            if rating_llm is not None
            else self.llm
        )
        self.map_prompt = map_prompt or DEFAULT_POINT_MAP_PROMPT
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
        self.rating_threshold = rating_threshold
        self.max_level = max_level
        self.keep_parent = keep_parent
        self.use_community_summary = use_community_summary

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
    def _alias_reports(reports: list[dict], diag: GlobalSearchDiagnostics) -> tuple[list[dict], dict[str, dict]]:
        diag.selected_report_keys = [{"community_id": str(r["id"]), "level": r["level"]} for r in reports]
        counts: dict[str, int] = {}
        for report in reports:
            rid = str(report["id"])
            counts[rid] = counts.get(rid, 0) + 1
        report_keys: dict[str, dict] = {}
        mapped_reports: list[dict] = []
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
        community_level: CommunityLevelSelector = "coarsest",
        random_seed: int | None = 42,
        synthesize_response: bool = True,
        include_graph_evidence: bool = False,
        dynamic_community_selection: bool = False,
    ) -> SearchResult:
        """Run scored-points global search across community reports."""
        with run_scope():
            start = time.monotonic()
            dynamic = dynamic_community_selection
            diag = GlobalSearchDiagnostics(random_seed=random_seed, selection_mode="dynamic" if dynamic else "static")

            target_selector: CommunityLevelSelector = "coarsest" if (not dynamic and community_level is None) else community_level
            resolved_level = (
                None
                if dynamic
                else await asyncio.to_thread(
                    resolve_community_level, self.graph_store, self.graph_name, target_selector
                )
            )
            if resolved_level is None and not dynamic:
                return self._finish_search_result(
                    query=query, start=start, diag=diag, answer="Global search requires an explicit community level."
                )

            diag.selected_level = resolved_level
            phase_start = time.monotonic()
            if dynamic:
                reports = await self._select_reports(query, diag)
            else:
                assert resolved_level is not None
                diag.levels_visited = [resolved_level]
                reports = await asyncio.to_thread(self._read_reports, resolved_level, self.max_reports)
            diag.reports_available = len(reports)
            logger.debug("global phase=read ms=%d reports=%d", int((time.monotonic() - phase_start) * 1000), len(reports))
            if not reports:
                answer = (
                    "No relevant information found in community reports."
                    if dynamic and diag.reports_rated
                    else "No community reports found at the specified level."
                )
                return self._finish_search_result(query=query, start=start, diag=diag, answer=answer)

            reports = [
                r
                for r in reports
                if ((r.get("summary") or "").strip() if self.use_community_summary else False)
                or r.get("report_text", "").strip()
            ]
            diag.reports_used = len(reports)
            if not reports:
                return self._finish_search_result(
                    query=query, start=start, diag=diag, answer="All community reports at this level are empty."
                )

            mapped_reports, report_keys = self._alias_reports(reports, diag)
            reports = self._shuffle(mapped_reports, random_seed)
            if dynamic and self.max_reports is not None:
                reports = reports[: self.max_reports]
            diag.reports_used = len(reports)

            batches = self._create_batches(
                query, reports, max_batches=self.max_map_calls, max_tokens=self.max_map_tokens
            )
            diag.map_batches = len(batches)

            phase_start = time.monotonic()
            partials = await self._map_phase(query, batches)
            diag.map_succeeded = sum(1 for p in partials if p.error is None)
            diag.map_failed = sum(1 for p in partials if p.error is not None)
            logger.debug(
                "global phase=map ms=%d batches=%d failed=%d concurrency=%d",
                int((time.monotonic() - phase_start) * 1000), len(batches), diag.map_failed, self.map_concurrency,
            )

            scored = [p for p in partials if p.error is None and p.helpfulness > 0]
            diag.map_filtered_zero = diag.map_succeeded - len(scored)
            point_context, point_meta, point_evidence = pack_point_context(
                query, partials, diag, counter=self.token_counter, budget=self.reduce_budget_tokens
            )

            use_general_knowledge = False
            if point_meta["context_failed"]:
                if not synthesize_response:
                    return self._finish_search_result(
                        query=query, start=start, diag=diag, answer="", extra_metadata=point_meta, synthesis_skipped=True
                    )
                if not self.allow_general_knowledge:
                    return self._finish_search_result(
                        query=query,
                        start=start,
                        diag=diag,
                        answer="No relevant information found in community reports.",
                        extra_metadata=point_meta,
                    )
                use_general_knowledge = True
            elif not scored:
                if not self.allow_general_knowledge:
                    return self._finish_search_result(
                        query=query,
                        start=start,
                        diag=diag,
                        answer="No relevant information found in community reports.",
                        extra_metadata=point_meta,
                        synthesis_skipped=not synthesize_response,
                    )
                use_general_knowledge = True

            scored.sort(key=lambda p: (-p.helpfulness, p.batch_id))

            if not synthesize_response:
                citations = await self._resolve_citations_logged(diag, point_evidence, report_keys)
                diag.reduce_partials_used = 0
                graph = (
                    await self._graph_evidence(point_evidence, report_keys, synthesis_included=False)
                    if include_graph_evidence
                    else {}
                )
                return self._finish_search_result(
                    query=query,
                    start=start,
                    diag=diag,
                    answer="",
                    context=point_context,
                    citations=citations,
                    graph=graph,
                    extra_metadata=point_meta,
                    synthesis_skipped=True,
                )

            if not point_context.strip() and not use_general_knowledge:
                positive_points = [
                    (partial.batch_id, idx, pt)
                    for partial in scored
                    for idx, pt in enumerate(partial.points)
                    if pt["score"] > 0
                ]
                if not positive_points:
                    return self._finish_search_result(
                        query=query,
                        start=start,
                        diag=diag,
                        answer="No relevant information found in community reports.",
                        extra_metadata=point_meta,
                    )
                best_batch_id, _, best_pt = max(positive_points, key=lambda item: (item[2]["score"], item[0], -item[1]))
                answer = best_pt["description"]
                context = f"[Score {best_pt['score']}] {best_pt['description']}"
                if best_pt["report_ids"]:
                    context += "\nReports: " + ", ".join(best_pt["report_ids"])
                evidence = [
                    PartialAnswer(best_batch_id, "", 0, best_pt["report_ids"], batch_report_ids=best_pt["report_ids"])
                ]
                synthesis_included = False
            else:
                context = point_context
                evidence = point_evidence
                synthesis_included = True
                phase_start = time.monotonic()
                answer = await self._synthesize(query, point_context, use_general_knowledge=use_general_knowledge)
                diag.reduce_partials_used = point_meta["context_parts_kept"]
                logger.debug(
                    "global phase=reduce ms=%d points=%d",
                    int((time.monotonic() - phase_start) * 1000),
                    diag.reduce_partials_used,
                )

            citations = await self._resolve_citations_logged(diag, evidence, report_keys)
            graph = (
                await self._graph_evidence(evidence, report_keys, synthesis_included=synthesis_included)
                if include_graph_evidence
                else {}
            )
            result = self._finish_search_result(
                query=query,
                start=start,
                diag=diag,
                answer=answer,
                context=context,
                citations=citations,
                graph=graph,
                extra_metadata=point_meta,
            )
            logger.debug(
                "global total ms=%d level=%s reports=%d batches=%d",
                diag.elapsed_ms, resolved_level, diag.reports_used, diag.map_batches,
            )
            return result

    async def _resolve_citations_logged(
        self, diag: GlobalSearchDiagnostics, evidence: list[PartialAnswer], report_keys: dict[str, dict]
    ) -> list[Citation]:
        phase_start = time.monotonic()
        citations = await asyncio.to_thread(self._resolve_source_citations, diag, evidence, report_keys)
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
        summary = report.get("summary")
        has_text = (isinstance(text, str) and bool(text.strip())) or (
            isinstance(summary, str) and bool(summary.strip())
        )
        return (
            report.get("id") is not None
            and type(report.get("level")) is int
            and report["level"] == level
            and has_text
            and report.get("report_status") != "failed"
        )

    async def _rate_reports(self, query: str, reports: list[dict]) -> list[tuple[int, str | None]]:
        if not reports:
            return []
        request_kwargs = (
            {"response_format": GLOBAL_RATING_RESPONSE_FORMAT}
            if getattr(self.rating_llm, "supports_structured_output", None) is not False
            else {}
        )
        semaphore = asyncio.Semaphore(max(1, int(self.map_concurrency)))

        async def rate_one(report: dict) -> tuple[int, str | None]:
            body = strip_report_refs(report.get("summary") or report.get("report_text") or "")
            prompt = GLOBAL_RATING_PROMPT + f"Question: {query}\nCommunity report:\n{body}"
            async with semaphore:
                try:
                    with token_stage("retrieval.global_selection"):
                        response = await self.rating_llm.ainvoke(prompt, **request_kwargs)
                except Exception:
                    return (self.rating_threshold, "provider_error")
            try:
                value = _parse_rating_json(response.content)
                if (
                    not isinstance(value, dict)
                    or not isinstance(value.get("reason"), str)
                    or type(value.get("rating")) is not int
                    or not 0 <= value["rating"] <= 5
                ):
                    raise ValueError("invalid rating")
                return (value["rating"], None)
            except (ValueError, TypeError, AttributeError):
                return (self.rating_threshold, "invalid_response")

        tasks = [asyncio.create_task(rate_one(report)) for report in reports]
        try:
            return list(await asyncio.gather(*tasks))
        finally:
            for task in tasks:
                if not task.done():
                    task.cancel()
            await asyncio.gather(*tasks, return_exceptions=True)

    async def _select_reports(self, query: str, diag: GlobalSearchDiagnostics) -> list[dict]:
        visited: set[tuple[str, int]] = set()
        selected: dict[tuple[str, int], dict] = {}
        parents: dict[tuple[str, int], set[tuple[str, int]]] = {}
        fallback_cap = 2 if self.max_level is None else self.max_level

        async def read_level(level: int) -> dict[tuple[str, int], dict]:
            reports = await asyncio.to_thread(self._read_reports, level)
            return {(str(r["id"]), level): r for r in reports if self._eligible_report(r, level)}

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
            kept_by_level: dict[int, list[dict]] = {}
            for report, (rating, error) in zip(candidates, ratings, strict=True):
                key = (str(report["id"]), report["level"])
                visited.add(key)
                diag.reports_rated += 1
                if error:
                    diag.rating_errors += 1
                    diag.rating_error_counts[error] = diag.rating_error_counts.get(error, 0) + 1
                if rating < self.rating_threshold:
                    diag.valid_rejections += 1
                    continue
                selected[key] = report
                if not self.keep_parent:
                    for parent in parents.get(key, ()):
                        selected.pop(parent, None)
                child_level = report["level"] + 1
                if self.max_level is None or child_level <= self.max_level:
                    kept_by_level.setdefault(report["level"], []).append(report)

            next_frontier: dict[tuple[str, int], dict] = {}
            if kept_by_level:
                child_batches = await asyncio.gather(
                    *(
                        asyncio.to_thread(
                            self._read_child_reports_batch,
                            level,
                            [str(r["id"]) for r in level_reports],
                            level + 1,
                        )
                        for level, level_reports in sorted(kept_by_level.items())
                    )
                )
                for (level, _), children in zip(sorted(kept_by_level.items()), child_batches, strict=True):
                    child_level = level + 1
                    for child in children:
                        if not self._eligible_report(child, child_level):
                            continue
                        child_key = (str(child["id"]), child_level)
                        parent_id = child.get("parent_id")
                        if parent_id is not None:
                            parents.setdefault(child_key, set()).add((str(parent_id), level))
                        if child_key not in visited:
                            next_frontier[child_key] = child

            if next_frontier:
                frontier = next_frontier
            elif not selected and fallback_level < fallback_cap:
                fallback_level += 1
                diag.fallback_levels_attempted.append(fallback_level)
                frontier = await read_level(fallback_level)
            else:
                break
        diag.levels_visited.sort()
        return [selected[key] for key in sorted(selected)]

    async def _graph_evidence(
        self, partials: list[PartialAnswer], report_keys: dict[str, dict], *, synthesis_included: bool
    ) -> dict:
        try:
            report_ids = self._resolve_used_report_ids(partials)
        except Exception:  # noqa: BLE001 - report selection is best effort
            report_ids = []
        builder = GraphEvidenceBuilder(graph_name=self.graph_name, mode="global", graph_store=self.graph_store)
        contributing_keys = [report_keys[rid] for rid in report_ids if rid in report_keys]
        levels = {key["level"] for key in contributing_keys}
        await builder.expand_communities(contributing_keys, origin="report")
        builder.set_provenance(
            retained_batches=sorted(p.batch_id for p in partials),
            contributing_reports=[key["community_id"] for key in contributing_keys],
            contributing_report_keys=contributing_keys,
            community_level=next(iter(levels)) if len(levels) == 1 else None,
            report_selection="retained_point_reports",
            synthesis_included=synthesis_included,
        )
        return builder.build()

    def _read_reports(self, level: int, max_reports: int | None = None) -> list[dict]:
        query = """
        MATCH (c:Community {graph_name: $graph_name, level: $level})
        WHERE coalesce(c.report_status, 'success') <> 'failed'
          AND c.report_text <> ''
        RETURN c.id AS id, c.level AS level, c.report_text AS report_text,
               coalesce(c.summary, '') AS summary, c.rating AS rating
        ORDER BY c.id
        LIMIT $report_limit
        """
        return self.graph_store.execute_query(
            query,
            {
                "graph_name": self.graph_name,
                "level": level,
                "report_limit": _UNBOUNDED_ROWS if max_reports is None else max_reports,
            },
        )

    def _read_child_reports_batch(self, level: int, parent_ids: list[str], child_level: int) -> list[dict]:
        if not parent_ids:
            return []
        query = """
        UNWIND $parent_ids AS pid
        MATCH (child:Community)-[parent_rel:PARENT_COMMUNITY]->(p:Community {
            graph_name: $graph_name, id: pid, level: $level
        })
        WHERE (parent_rel.graph_name IS NULL OR parent_rel.graph_name = $graph_name)
          AND child.graph_name = $graph_name AND child.level = $child_level
          AND coalesce(child.report_status, 'success') <> 'failed'
          AND child.report_text <> ''
        RETURN pid AS parent_id, child.id AS id, child.level AS level,
               child.report_text AS report_text, coalesce(child.summary, '') AS summary,
               child.rating AS rating
        ORDER BY child.id
        """
        return self.graph_store.execute_query(
            query,
            {
                "graph_name": self.graph_name,
                "level": level,
                "child_level": child_level,
                "parent_ids": parent_ids,
            },
        )

    def _resolve_source_citations(
        self, diag: GlobalSearchDiagnostics, scored: list[PartialAnswer], report_keys: dict[str, dict]
    ) -> list[Citation]:
        references: list[dict] = []
        seen_refs: set[tuple[str, str]] = set()
        errors: list[str] = []

        def _collect(raw_refs: list[dict]) -> None:
            for ref in raw_refs:
                if not isinstance(ref, dict):
                    continue
                target_type, target_id = str(ref.get("target_type", "")).strip(), str(ref.get("target_id", "")).strip()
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
        except Exception as error:
            errors.append(f"report-id resolution failed: {error}")
        diag.source_report_ids_used = len(used_report_ids)

        try:
            keys_seen: set[tuple[int, str]] = set()
            keys: list[dict] = []
            for rid in used_report_ids:
                if rid in report_keys:
                    key = report_keys[rid]
                    pair = (int(key["level"]), str(key["community_id"]))
                    if pair not in keys_seen:
                        keys_seen.add(pair)
                        keys.append({"level": pair[0], "id": pair[1]})
            reports = self._read_report_references_batch(keys)
        except Exception as error:
            errors.append(f"report reference lookup failed: {error}")
            reports = []

        for report in reports:
            try:
                if json_refs := extract_report_json_refs(report.get("report_json")):
                    _collect(json_refs)
                else:
                    _collect(extract_report_text_refs(report.get("report_text", "")))
            except Exception as error:
                errors.append(f"reference extraction failed for {report.get('id')}: {error}")

        diag.source_references_extracted = len(references)
        citations: list[Citation] = []
        try:
            citations = resolve_reference_citations(self.graph_store, self.graph_name, references)
        except Exception as error:
            errors.append(f"citation resolution failed: {error}")
        diag.source_citations_resolved = len(citations)
        diag.source_resolution_errors = errors
        return citations

    @staticmethod
    def _resolve_used_report_ids(partials: list[PartialAnswer]) -> list[str]:
        used: list[str] = []
        seen: set[str] = set()
        for partial in partials:
            batch_ids = set(partial.batch_report_ids)
            returned = [str(r) for r in (partial.report_ids or [])]
            valid = [r for r in returned if r in batch_ids] or list(partial.batch_report_ids)
            for rid in valid:
                if rid and rid not in seen:
                    seen.add(rid)
                    used.append(rid)
        return used

    def _read_report_references_batch(self, keys: list[dict]) -> list[dict]:
        if not keys:
            return []
        query = """
        UNWIND $keys AS key
        MATCH (c:Community {graph_name: $graph_name, level: key.level, id: key.id})
        RETURN c.id AS id, c.level AS level, c.report_json AS report_json, c.report_text AS report_text
        ORDER BY c.level, c.id
        """
        return self.graph_store.execute_query(query, {"graph_name": self.graph_name, "keys": keys})

    def _read_report_references(self, level: int, report_ids: list[str]) -> list[dict]:
        if not report_ids:
            return []
        return self._read_report_references_batch([{"level": level, "id": rid} for rid in report_ids])

    @staticmethod
    def _shuffle(reports: list[dict], seed: int | None) -> list[dict]:
        shuffled = list(reports)
        _random.Random(seed).shuffle(shuffled)
        return shuffled

    def _create_batches(
        self, query: str, reports: list[dict], max_batches: int | None = None, max_tokens: int | None = None
    ) -> list[MapBatch]:
        return create_map_batches(
            query=query,
            reports=reports,
            map_prompt=self.map_prompt,
            map_budget_tokens=self.map_budget_tokens,
            counter=self.token_counter,
            max_batches=max_batches,
            max_tokens=max_tokens,
            use_summary=self.use_community_summary,
        )

    async def _map_phase(self, query: str, batches: list[MapBatch]) -> list[PartialAnswer]:
        request_kwargs = (
            {"response_format": GLOBAL_POINT_RESPONSE_FORMAT}
            if getattr(self.llm, "supports_structured_output", None) is not False
            else {}
        )

        async def _process_batch(batch: MapBatch) -> PartialAnswer:
            prompt = self.map_prompt.format(query=query, batch_text=batch.text)
            try:
                with token_stage("retrieval.global_map"):
                    response = await self.llm.ainvoke(prompt, **request_kwargs)
                return build_point_partial(batch, response)
            except Exception as error:
                reason = error.reason if isinstance(error, _MapPointsError) else "provider_error"
                logger.warning("global map batch %s failed: %s", batch.batch_id, reason)
                return PartialAnswer(
                    batch_id=batch.batch_id,
                    answer="",
                    helpfulness=0,
                    report_ids=batch.report_ids,
                    batch_report_ids=batch.report_ids,
                    error=reason,
                )

        pending = iter(list(enumerate(batches)))
        partials_by_position: list[PartialAnswer | None] = [None] * len(batches)

        async def _worker() -> None:
            for position, batch in pending:
                partials_by_position[position] = await _process_batch(batch)

        workers = [asyncio.create_task(_worker()) for _ in range(max(int(self.map_concurrency), 1))]
        try:
            await asyncio.gather(*workers)
        finally:
            for task in workers:
                if not task.done():
                    task.cancel()
            await asyncio.gather(*workers, return_exceptions=True)
        return [p for p in partials_by_position if p is not None]

    async def _synthesize(
        self, query: str, partial_text: str, *, use_general_knowledge: bool = False
    ) -> str:
        reduce_prompt = (
            self.reduce_prompt + GENERAL_KNOWLEDGE_INSTRUCTION if use_general_knowledge else self.reduce_prompt
        )
        prompt = reduce_prompt.format(query=query, partial_text=partial_text)
        with token_stage("retrieval.global_reduce"):
            response = await self.llm.ainvoke(prompt)
        return response.content
