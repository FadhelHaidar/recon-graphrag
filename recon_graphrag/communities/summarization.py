"""LLM-based community report generation.

For each community, collect its entities and relationships, format as structured
text, and generate a structured report via LLM. This enables global retrieval over
high-level community insights instead of individual nodes.

Generates structured CommunityReport objects with validated findings and
references.

Supports concurrent generation within a level and fingerprint-based resume
to skip communities whose context has not changed.
"""

from __future__ import annotations

import asyncio
import contextlib
import hashlib
import json
import logging
import re
import time
from dataclasses import dataclass, field
from typing import Any, cast

from tqdm.asyncio import tqdm_asyncio

from recon_graphrag.communities.context import (
    CommunityContext,
    build_packed_reference_ids,
    build_reference_ids,
    enrich_context_with_claims,
    pack_community_context,
    parse_community_context,
    render_community_context,
)
from recon_graphrag.communities.reports import (
    COMMUNITY_REPORT_RESPONSE_FORMAT,
    ReportParser,
    ReportRubric,
    ReportValidationError,
    build_repair_prompt,
    build_report_prompt,
    validate_report_prompt_template,
)
from recon_graphrag.graphdb.base import GraphStore
from recon_graphrag.graphdb.store_base import _GENERATION_UNGUARDED
from recon_graphrag.llm.base import BaseLLM, LLMResponse
from recon_graphrag.models.artifacts import CommunityReport, report_to_text
from recon_graphrag.observability import run_scope, token_stage, usage_delta, usage_snapshot
from recon_graphrag.utils.tokens import (
    ApproximateTokenCounter,
    PackItem,
    TokenCounter,
    pack_items,
)

logger = logging.getLogger(__name__)

_REPORT_GENERATION_GUARD_METHODS = (
    "_store_community_report_guarded",
    "_mark_community_report_failed_guarded",
    "_get_community_generations",
)
_EMBEDDING_GENERATION_GUARD_METHODS = (
    "_get_unembedded_community_reports_for_embedding",
    "_upsert_community_report_vectors_guarded",
    "_mark_community_report_embedding_failed_guarded",
)


def _supports_report_generation_guards(store: object) -> bool:
    """Return True when a store exposes every guarded report operation."""
    return all(
        callable(getattr(store, name, None))
        for name in _REPORT_GENERATION_GUARD_METHODS
    )


def _supports_embedding_generation_guards(store: object) -> bool:
    """Return True when a store exposes every guarded embedding operation."""
    return all(
        callable(getattr(store, name, None))
        for name in _EMBEDDING_GENERATION_GUARD_METHODS
    )


@dataclass
class BuildStats:
    """Per-level build statistics."""

    level: int = 0
    attempted: int = 0
    skipped: int = 0
    succeeded: int = 0
    repaired: int = 0
    failed: int = 0
    elapsed_seconds: float = 0.0
    llm_calls: int = 0
    input_tokens: int = 0
    output_tokens: int = 0
    errors: list[dict[str, str]] = field(default_factory=list)


class CommunitySummarizer:
    """Generate LLM reports for each community in the knowledge graph.

    ``CommunityPipeline`` binds the detection token with
    ``_bind_community_generation``. Direct use without a bound token captures
    one generation for each ``generate_all`` invocation before it reads the
    communities. A reused summarizer captures again on its next direct call.
    If the level does not report one generation, the invocation writes no
    report. A custom store without the guarded operations keeps the public
    unguarded path and logs one warning.
    """

    def __init__(
        self,
        graph_store: GraphStore,
        llm: BaseLLM,
        graph_name: str = "entity-graph",
        report_rubric: ReportRubric | None = None,
        concurrency: int = 5,
        max_context_tokens: int | None = None,
        token_counter: TokenCounter | None = None,
        max_report_words: int | None = 2000,
        report_prompt: str | None = None,
        include_error_details: bool = False,
        report_structured_output: bool = False,
    ):
        if report_structured_output and getattr(llm, "supports_structured_output", None) is False:
            raise ValueError("This LLM adapter does not support report structured output.")
        self.report_structured_output = report_structured_output
        self.graph_store = graph_store
        self.llm = llm
        self.graph_name = graph_name
        self.report_rubric = report_rubric
        self.concurrency = concurrency
        self.max_context_tokens = max_context_tokens
        self.token_counter = token_counter
        self.max_report_words = max_report_words
        self.report_prompt = report_prompt
        self.include_error_details = include_error_details
        validate_report_prompt_template(report_prompt)
        self._report_parser = ReportParser()
        self._bound_generation: str | None | object = _GENERATION_UNGUARDED
        self._generation_binding = "auto"
        self._generation_changed = False
        self._unguarded_warning_logged = False

    async def generate_all(
        self, level: int = 0, skip_existing: bool = False
    ) -> tuple[list[dict], BuildStats]:
        """Generate reports for all communities at a hierarchy level.

        Args:
            level: Community hierarchy level to report.
            skip_existing: If True, skip communities that already have a
                report (fingerprint-based resume).

        Returns:
            Tuple of (results list, build stats). Stats include per-community
            errors with fixed messages by default. With include_error_details=True,
            original exception messages/types may expose credentials, provider
            details, or source content; keep these results private.
        """
        with run_scope():
            before = usage_snapshot(self.llm)
            # Workers use the invocation-local flag. The instance flag stays
            # for the pipeline's post-call check.
            generation_changed = False
            self._generation_changed = False

            def _mark_generation_changed() -> None:
                nonlocal generation_changed
                generation_changed = True
                self._generation_changed = True

            supports_guards = _supports_report_generation_guards(
                self.graph_store
            )
            observed_generations: list[str | None] | None = None
            generation_read_error: Exception | None = None
            capture_generation = (
                self._generation_binding == "auto" and supports_guards
            )
            if capture_generation:
                # Read the generation before the community list. A replacement
                # between the two reads then leaves the bound token older than
                # the list, so guarded writes reject the work.
                try:
                    observed_generations = await asyncio.to_thread(
                        cast(Any, self.graph_store)._get_community_generations,
                        self.graph_name,
                        level,
                    )
                except Exception as error:
                    generation_read_error = error

            communities = await asyncio.to_thread(
                self.graph_store.get_communities, self.graph_name, level=level
            )
            if not communities:
                logger.info("no communities found at level %s", level)
                return [], BuildStats(level=level)

            invocation_generation: str | None | object = _GENERATION_UNGUARDED
            if self._generation_binding == "auto":
                valid_gen, invocation_generation = self._resolve_auto_generation(
                    level,
                    supports_guards,
                    observed_generations,
                    generation_read_error,
                )
                if not valid_gen:
                    _mark_generation_changed()
                    return [], BuildStats(level=level)
            elif self._generation_binding == "bound":
                invocation_generation = self._bound_generation
                if not supports_guards:
                    self._log_unguarded_once()

            guarded = (
                supports_guards
                and invocation_generation is not _GENERATION_UNGUARDED
            )
            start = time.monotonic()
            stats = BuildStats(level=level)
            outcomes: list[dict | None] = [None] * len(communities)

            async def _process_one(comm: dict) -> dict | None:
                cid = comm["id"]
                stats.attempted += 1

                # Fingerprint-based resume
                report_context: CommunityContext | None = None
                input_fingerprint: str | None = None
                child_rows: list[dict] | None = None
                if skip_existing:
                    report_context = await asyncio.to_thread(
                        self._fetch_community_context_obj, cid, level
                    )
                    child_rows = await asyncio.to_thread(
                        self._fetch_child_report_rows, cid, level
                    )
                    input_fingerprint = self._report_input_fingerprint(
                        report_context, cid, level, child_rows=child_rows
                    )
                    if await asyncio.to_thread(
                        self._has_existing_report,
                        cid,
                        level,
                        input_fingerprint,
                    ):
                        stats.skipped += 1
                        logger.debug("skipping community %s (report unchanged)", cid)
                        return None

                logger.debug(
                    "reporting community %s (%s entities)",
                    cid, comm.get("entity_count", 0),
                )
                try:
                    if skip_existing and not self._overrides_generate_report():
                        assert report_context is not None
                        report = await self._generate_report_prepared(
                            cid,
                            level,
                            report_context,
                            input_fingerprint,
                            child_rows,
                        )
                    else:
                        report = await self.generate_report(
                            cid,
                            level,
                            context=report_context,
                            input_fingerprint=input_fingerprint,
                        )
                    report_text = report_to_text(report)
                    accepted = await self._persist_report(
                        report, guarded, invocation_generation
                    )
                    if not accepted:
                        _mark_generation_changed()
                        stats.failed += 1
                        self._record_build_error(
                            stats,
                            cid,
                            RuntimeError("stale generation"),
                            "Community report storage rejected: the community "
                            "generation changed.",
                        )
                        return None
                    stats.succeeded += 1
                    return {
                        "id": cid,
                        "level": level,
                        "report_text": report_text,
                        "report": report,
                    }
                except Exception as e:
                    stats.failed += 1
                    self._record_build_error(
                        stats, cid, e, "Community report generation or storage failed."
                    )
                    still_valid = await self._mark_report_failed_safe(
                        cid, level, e, guarded, invocation_generation
                    )
                    if not still_valid:
                        _mark_generation_changed()
                    logger.warning("error reporting community %s: %s", cid, e)
                    return None

            # Fixed workers over an iterator bound pending tasks by concurrency
            # while storing outcomes by input position for deterministic order.
            pending_communities = iter(enumerate(communities))

            async def _community_worker(bar) -> None:
                for position, comm in pending_communities:
                    if generation_changed:
                        break
                    try:
                        outcomes[position] = await _process_one(comm)
                    except Exception as error:  # noqa: BLE001 - reported, not raised
                        stats.failed += 1
                        self._record_build_error(
                            stats,
                            comm.get("id", ""),
                            error,
                            "Community report preparation failed.",
                        )
                        logger.error(
                            "unexpected error reporting community: %s", error
                        )
                    bar.update(1)
                    if generation_changed:
                        break

            with tqdm_asyncio(
                total=len(communities),
                desc=f"Reporting communities (level {level})",
                disable=None,
            ) as bar:
                workers = [
                    asyncio.create_task(_community_worker(bar))
                    for _ in range(max(int(self.concurrency), 1))
                ]
                try:
                    await asyncio.gather(*workers)
                finally:
                    for task in workers:
                        if not task.done():
                            task.cancel()
                    await asyncio.gather(*workers, return_exceptions=True)

            results = [outcome for outcome in outcomes if outcome is not None]
            self._finalize_build_stats(stats, before, start)
            self._generation_changed = generation_changed
            return results, stats

    def _resolve_auto_generation(
        self,
        level: int,
        supports_guards: bool,
        observed_generations: list[str | None] | None,
        generation_read_error: Exception | None,
    ) -> tuple[bool, str | None | object]:
        """Resolve generation binding for an auto-captured invocation."""
        if not supports_guards:
            self._log_unguarded_once()
            return True, _GENERATION_UNGUARDED
        if generation_read_error is not None:
            logger.error(
                "cannot capture a community generation for level %s: "
                "%s; no report is written",
                level,
                generation_read_error,
            )
            return False, _GENERATION_UNGUARDED
        if not observed_generations or len(observed_generations) != 1:
            logger.error(
                "cannot capture one community generation for level %s "
                "(observed %r); no report is written",
                level,
                observed_generations,
            )
            return False, _GENERATION_UNGUARDED
        return True, observed_generations[0]

    def _record_build_error(
        self, stats: BuildStats, cid: str, error: Exception, message: str
    ) -> None:
        """Append one error entry while redacting custom types and messages by default."""
        name = type(error).__name__
        known_types = {
            "Exception", "RuntimeError", "ValueError", "TypeError", "KeyError",
            "TimeoutError", "ConnectionError", "JSONDecodeError",
            "ReportValidationError",
        }
        stats.errors.append({
            "community_id": cid,
            "error_type": (
                name if self.include_error_details or name in known_types
                else "Exception"
            ),
            "message": str(error) if self.include_error_details else message,
        })

    async def _persist_report(
        self,
        report: CommunityReport,
        guarded: bool,
        invocation_generation: str | None | object,
    ) -> bool:
        """Store one generated report via guarded or public store API."""
        if guarded:
            return bool(
                await asyncio.to_thread(
                    cast(Any, self.graph_store)._store_community_report_guarded,
                    report,
                    self.graph_name,
                    expected_generation=invocation_generation,
                )
            )
        await asyncio.to_thread(
            self.graph_store.store_community_report,
            report,
            self.graph_name,
        )
        return True

    async def _mark_report_failed_safe(
        self,
        cid: str,
        level: int,
        error: Exception,
        guarded: bool,
        invocation_generation: str | None | object,
    ) -> bool:
        """Record failure status on the store and return False if guarded write is stale."""
        with contextlib.suppress(Exception):
            if guarded:
                marked = await asyncio.to_thread(
                    cast(Any, self.graph_store)._mark_community_report_failed_guarded,
                    self.graph_name,
                    cid,
                    level,
                    str(error),
                    expected_generation=invocation_generation,
                )
                return bool(marked)
            await asyncio.to_thread(
                self.graph_store.mark_community_report_failed,
                self.graph_name,
                cid,
                level,
                str(error),
            )
        return True

    def _finalize_build_stats(
        self, stats: BuildStats, before: dict | None, start: float
    ) -> None:
        """Populate timing and LLM usage delta fields on BuildStats."""
        stats.elapsed_seconds = time.monotonic() - start
        delta = usage_delta(before, usage_snapshot(self.llm))
        delta_totals = delta.get("totals", {})
        stats.llm_calls = delta_totals.get("calls", 0)
        stats.input_tokens = delta_totals.get("input_tokens", 0)
        stats.output_tokens = delta_totals.get("output_tokens", 0)

    def _bind_community_generation(self, expected_generation: str | None) -> None:
        """Bind the detection token for every report write in this summarizer."""
        if expected_generation is _GENERATION_UNGUARDED:
            raise ValueError(
                "A bound generation must be a token or None, not the "
                "unguarded sentinel."
            )
        self._bound_generation = expected_generation
        self._generation_binding = "bound"

    def _use_public_report_writes(self) -> None:
        """Keep the public report writes without capturing a generation."""
        self._generation_binding = "unguarded"

    def _log_unguarded_once(self) -> None:
        """Log one explicit notice for a store without generation guards."""
        if self._unguarded_warning_logged:
            return
        self._unguarded_warning_logged = True
        logger.warning(
            "Community report writes are not generation-guarded for %s; "
            "the public unguarded path is used.",
            type(self.graph_store).__name__,
        )

    def _overrides_generate_report(self) -> bool:
        """Return True when a subclass or instance replaced report generation."""
        return (
            "generate_report" in self.__dict__
            or type(self).generate_report is not CommunitySummarizer.generate_report
        )

    def _has_existing_report(
        self,
        community_id: str,
        level: int,
        input_fingerprint: str | None = None,
    ) -> bool:
        """Check if a community already has a current stored report."""
        try:
            rows = self.graph_store.get_community_reports_by_keys(
                graph_name=self.graph_name,
                keys=[{"id": community_id, "level": level}],
                top_k=1,
            )
            if not rows or not rows[0].get("report_text", "").strip():
                return False
            if input_fingerprint is None:
                return True
            return rows[0].get("input_fingerprint") == input_fingerprint
        except Exception:
            return False

    async def generate_report(
        self,
        community_id: str,
        level: int = 0,
        context: CommunityContext | None = None,
        input_fingerprint: str | None = None,
    ) -> CommunityReport:
        """Generate a structured community report with validated references.

        Fetches context, builds a structured prompt, parses the LLM response,
        validates references, and attempts one repair on failure.
        """
        context = (
            await asyncio.to_thread(
                self._fetch_community_context_obj, community_id, level
            )
            if context is None
            else context
        )
        child_rows: list[dict] | None = None
        if not input_fingerprint:
            # Fingerprinting needs child rows even for an empty context.
            child_rows = await asyncio.to_thread(
                self._fetch_child_report_rows, community_id, level
            )
        elif self.max_context_tokens is not None and (context.edges or context.entities):
            # Budgeted prompts need child rows; empty reports return first.
            child_rows = await asyncio.to_thread(
                self._fetch_child_report_rows, community_id, level
            )
        return await self._generate_report_prepared(
            community_id, level, context, input_fingerprint, child_rows
        )

    async def _generate_report_prepared(
        self,
        community_id: str,
        level: int,
        context: CommunityContext,
        input_fingerprint: str | None,
        child_rows: list[dict] | None,
    ) -> CommunityReport:
        """Generate one report from already prepared context and child rows."""
        if not input_fingerprint:
            input_fingerprint = self._report_input_fingerprint(
                context, community_id, level, child_rows=child_rows
            )
        if not context.edges and not context.entities:
            report = CommunityReport(
                id=f"report:{community_id}:{level}",
                community_id=community_id,
                level=level,
                title="Empty community",
                summary="No entities or relationships found.",
            )
            report.version.input_fingerprint = input_fingerprint
            return report

        # Render context text (packed if budget is set)
        context_tokens_used: int | None = None
        context_truncated = False
        if self.max_context_tokens is not None:
            assert child_rows is not None
            if child_rows:
                (
                    context_text,
                    context_tokens_used,
                    context_truncated,
                    reference_ids,
                ) = self._build_parent_context(context, child_rows, self.max_context_tokens)
            else:
                packed = pack_community_context(
                    context,
                    max_tokens=self.max_context_tokens,
                    counter=self.token_counter,
                )
                context_text = packed.text
                context_tokens_used = packed.used_tokens
                context_truncated = packed.truncated
                # Use allowlist from packed context so findings can only
                # reference items the LLM actually saw.
                reference_ids = build_packed_reference_ids(context, packed)
        else:
            context_text = render_community_context(context)
            reference_ids = build_reference_ids(context)
        valid_ids = set(reference_ids)

        # Build prompt
        prompt = build_report_prompt(
            community_id=community_id,
            level=level,
            context=context_text,
            reference_ids=reference_ids,
            rubric=self.report_rubric,
            max_report_words=self.max_report_words,
            prompt_template=self.report_prompt,
        )

        request_kwargs = (
            {"response_format": COMMUNITY_REPORT_RESPONSE_FORMAT}
            if self.report_structured_output else {}
        )
        # First attempt
        with token_stage("community.report"):
            response: LLMResponse = await self.llm.ainvoke(prompt, **request_kwargs)
        _check_report_completion(response)
        try:
            report = self._report_parser.parse(
                response.content,
                community_id=community_id,
                level=level,
                valid_ids=valid_ids,
            )
            report.version.input_fingerprint = input_fingerprint
            report.context_tokens_used = context_tokens_used
            report.context_truncated = context_truncated
            return report
        except (ReportValidationError, json.JSONDecodeError) as e:
            # One repair attempt
            logger.warning(
                "report parsing or validation failed for %s, attempting repair", community_id
            )
            if isinstance(e, ReportValidationError):
                raw_content, errors = e.raw_content, e.errors
            else:
                raw_content = response.content
                errors = [f"{e.msg}: line {e.lineno} column {e.colno}"]
            repair_prompt = build_repair_prompt(
                raw_content=raw_content,
                errors=errors,
                valid_ids=reference_ids,
                rubric=self.report_rubric,
            )
            with token_stage("community.report_repair"):
                repair_response = await self.llm.ainvoke(repair_prompt, **request_kwargs)
            _check_report_completion(repair_response)
            try:
                report = self._report_parser.parse(
                    repair_response.content,
                    community_id=community_id,
                    level=level,
                    valid_ids=valid_ids,
                )
                report.version.input_fingerprint = input_fingerprint
                report.context_tokens_used = context_tokens_used
                report.context_truncated = context_truncated
                return report
            except (ReportValidationError, json.JSONDecodeError) as e2:
                logger.error("repair failed for %s: %s", community_id, e2)
                raise e2

    def _context_fingerprint(self, context: CommunityContext) -> str:
        """Return a stable fingerprint for community report inputs."""
        entities = {
            entity.id: {
                "id": entity.id,
                "name": entity.name,
                "description": entity.description,
                "labels": sorted(entity.labels),
            }
            for entity in context.entities
        }
        for edge in context.edges:
            for entity in (edge.source, edge.target):
                entities.setdefault(
                    entity.id,
                    {
                        "id": entity.id,
                        "name": entity.name,
                        "description": entity.description,
                        "labels": sorted(entity.labels),
                    },
                )

        payload = {
            "community_id": context.community_id,
            "level": context.level,
            "entities": sorted(entities.values(), key=lambda item: item["id"]),
            "edges": sorted(
                [
                    {
                        "source": edge.source.id,
                        "target": edge.target.id,
                        "type": edge.relationship_type,
                        "description": edge.description,
                        "observation_count": edge.observation_count,
                    }
                    for edge in context.edges
                ],
                key=lambda item: (item["source"], item["target"], item["type"]),
            ),
            "claims": sorted(
                [
                    {
                        "id": claim.id,
                        "entity_id": claim.entity_id,
                        "claim_type": claim.claim_type,
                        "description": claim.description,
                        "status": claim.status,
                        "object_entity_id": claim.object_entity_id,
                        "source_text": claim.source_text,
                        "text_unit_id": claim.text_unit_id,
                        "start_date": claim.start_date,
                        "end_date": claim.end_date,
                    }
                    for claim in context.claims
                ],
                key=lambda item: item["id"],
            ),
        }
        encoded = json.dumps(payload, sort_keys=True, separators=(",", ":"))
        return hashlib.sha256(encoded.encode("utf-8")).hexdigest()

    def _build_parent_context(
        self,
        context: CommunityContext,
        child_rows: list[dict],
        max_tokens: int,
    ) -> tuple[str, int, bool, list[str]]:
        counter = self.token_counter or ApproximateTokenCounter()
        child_budget = int(max_tokens * 0.6)
        child_items = [
            PackItem(
                id=str(row["id"]),
                text=(
                    f"--- Sub-community {row['id']} "
                    f"(level {row['level']}) ---\n{row['report_text']}"
                ),
                priority=float(row.get("context_tokens_used", 0) or 0),
            )
            for row in child_rows
            if str(row.get("report_text", "")).strip()
        ]
        packed_children = pack_items(
            child_items, child_budget, counter, truncate_oversized=True
        )
        remaining = max(max_tokens - packed_children.used_tokens, 0)
        packed_direct = pack_community_context(context, max_tokens=remaining, counter=counter)
        context_text = "\n\n".join(
            part
            for part in (
                "\n\n".join(item.text for item in packed_children.included),
                packed_direct.text,
            )
            if part
        )
        reference_ids = build_packed_reference_ids(context, packed_direct)
        if packed_children.included:
            valid_parent_ids = set(build_reference_ids(context))
            seen_refs = set(reference_ids)
            for item in packed_children.included:
                for ref_id in _extract_report_text_ref_ids(item.text):
                    if ref_id in valid_parent_ids and ref_id not in seen_refs:
                        reference_ids.append(ref_id)
                        seen_refs.add(ref_id)
        return (
            context_text,
            packed_children.used_tokens + packed_direct.used_tokens,
            bool(packed_children.excluded)
            or bool(packed_children.truncated_item_ids)
            or packed_direct.truncated,
            reference_ids,
        )

    def _report_input_fingerprint(
        self,
        context: CommunityContext,
        community_id: str,
        level: int,
        child_rows: list[dict] | None = None,
    ) -> str:
        """Fingerprint direct context plus the child reports a parent consumes."""
        children = (
            self._fetch_child_report_rows(community_id, level)
            if child_rows is None
            else child_rows
        )
        if not children:
            return self._context_fingerprint(context)
        payload = {
            "context": self._context_fingerprint(context),
            "children": [
                {
                    "id": row.get("id"),
                    "input_fingerprint": row.get("input_fingerprint"),
                    "report_text": row.get("report_text", ""),
                }
                for row in children
            ],
        }
        encoded = json.dumps(payload, sort_keys=True, separators=(",", ":"))
        return hashlib.sha256(encoded.encode("utf-8")).hexdigest()

    def _fetch_child_report_rows(
        self, community_id: str, level: int
    ) -> list[dict]:
        rows = self.graph_store.get_child_community_reports(
            graph_name=self.graph_name,
            community_id=community_id,
            level=level,
            child_level=level + 1,
        )
        return sorted(
            rows or [],
            key=lambda row: (
                -int(row.get("context_tokens_used", 0) or 0),
                str(row.get("id", "")),
            ),
        )

    def _fetch_community_context_obj(
        self, community_id: str, level: int = 0
    ) -> CommunityContext:
        """Fetch context as a typed CommunityContext with claims.

        Used by report generation to get structured context for reference IDs.
        """
        rows = self.graph_store.get_community_ranked_context(
            graph_name=self.graph_name,
            community_id=community_id,
            level=level,
        )
        context = parse_community_context(community_id, level, rows)

        # Enrich with claims. Prefer unique stored entity UIDs when present so
        # shared human_readable_id values cannot pull claims from other entities.
        ordered_entities = list(context.entities)
        seen_ids = {e.id for e in ordered_entities}
        for edge in context.edges:
            if edge.source.id not in seen_ids:
                seen_ids.add(edge.source.id)
                ordered_entities.append(edge.source)
            if edge.target.id not in seen_ids:
                seen_ids.add(edge.target.id)
                ordered_entities.append(edge.target)

        uid_to_context_id = {
            e.uid: e.id for e in ordered_entities if e.uid
        }
        entity_ids = [e.uid or e.id for e in ordered_entities]

        if entity_ids:
            with contextlib.suppress(Exception):
                claim_rows = self.graph_store.get_claims_for_entities(
                    graph_name=self.graph_name,
                    entity_ids=entity_ids,
                )
                if claim_rows:
                    if uid_to_context_id:
                        normalized_rows = []
                        for row in claim_rows:
                            claim_uid = row.get("entity_uid")
                            if claim_uid is not None:
                                mapped_id = uid_to_context_id.get(str(claim_uid))
                                if mapped_id is None:
                                    continue
                            else:
                                mapped_id = row.get("entity_id")
                            obj_id = row.get("object_entity_id")
                            if obj_id is not None and str(obj_id) in uid_to_context_id:
                                obj_id = uid_to_context_id[str(obj_id)]
                            normalized_rows.append(
                                {
                                    **row,
                                    "entity_id": mapped_id,
                                    "object_entity_id": obj_id,
                                }
                            )
                        claim_rows = normalized_rows
                    if claim_rows:
                        context = enrich_context_with_claims(context, claim_rows)

        return context


_REPORT_REFS_BLOCK_RE = re.compile(r"\[refs:\s*([^\]]+)\]")


def _extract_report_text_ref_ids(text: str) -> list[str]:
    """Extract reference target IDs from rendered ``[refs: type:id, ...]`` markers."""
    ref_ids: list[str] = []
    seen: set[str] = set()
    for match in _REPORT_REFS_BLOCK_RE.finditer(text):
        for entry in match.group(1).split(","):
            item = entry.strip()
            for prefix in ("entity:", "relationship:", "claim:"):
                if item.startswith(prefix):
                    target_id = item[len(prefix):].strip()
                    if target_id and target_id not in seen:
                        ref_ids.append(target_id)
                        seen.add(target_id)
                    break
    return ref_ids


def _check_report_completion(response: LLMResponse) -> None:
    reason = getattr(response, "finish_reason", None)
    if reason in ("length", "max_tokens"):
        raise ValueError(
            "Community report output token limit reached. Increase the provider output "
            "token limit or reduce the requested report length. No further JSON repair will be attempted."
        )
    if reason in ("refusal", "content_filter"):
        raise ValueError(
            "Community report was refused or content-filtered by the provider; "
            "No further JSON repair will be attempted."
        )
