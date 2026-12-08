"""DRIFT search: Dynamic Reasoning and Inference with Flexible Traversal."""

from __future__ import annotations

import asyncio
import json
import logging
import random as _random
import time
import zlib
from typing import Any

from recon_graphrag.embeddings.base import BaseEmbedder
from recon_graphrag.graphdb.base import GraphStore
from recon_graphrag.llm.base import BaseLLM
from recon_graphrag.models.types import SearchResult
from recon_graphrag.observability import run_scope, token_stage, track_usage, usage_snapshot
from recon_graphrag.retrieval._common import (
    build_hybrid_retriever,
    build_retrieval_params,
    extract_entity_matches,
)
from recon_graphrag.retrieval._drift_helpers import (
    ACTION_PROMPT,
    FALLBACK_ANSWER_PROMPT,
    HYDE_PROMPT,
    PRIMER_PROMPT,
    PRIMER_REPORT_KEY_INSTRUCTION,
    REDUCE_PROMPT,
    REPAIR_PROMPT,
    _PrimerReportKeys,
    build_trace,
    decode_drift_json,
    extract_report_refs_from_state,
    format_history,
    normalize_question,
    validate_drift_json,
)
from recon_graphrag.retrieval._drift_primer import (
    hyde_rerank,
    primer_with_folds,
    run_fallback_search,
    run_primer_phase,
)
from recon_graphrag.retrieval.citations import _dedupe_citations, resolve_reference_citations
from recon_graphrag.retrieval.community_levels import CommunityLevelSelector, resolve_community_level
from recon_graphrag.retrieval.drift_types import DriftAction, DriftQueryState, DriftSearchConfig
from recon_graphrag.retrieval.graph_evidence import GraphEvidenceBuilder, build_evidence
from recon_graphrag.retrieval.hybrid import HybridEntityRetriever, HybridRanker
from recon_graphrag.retrieval.mixed_context import MixedContextBuilder, MixedContextResult
from recon_graphrag.utils.tokens import ApproximateTokenCounter, PackItem, TokenCounter, pack_items

logger = logging.getLogger(__name__)


class _LLMCallLimitReached(RuntimeError):
    """Internal signal used to enforce a per-search hard call budget."""


class DriftSearchRetriever:
    """Iterative graph traversal primed by community report vector search."""

    def __init__(
        self,
        graph_store: GraphStore,
        llm: BaseLLM,
        embedder: BaseEmbedder,
        retrieval_query: str | None = None,
        reduce_prompt: str | None = None,
        vector_index_name: str = "entity-embeddings",
        fulltext_index_name: str = "entity-names",
        graph_name: str = "entity-graph",
        config: DriftSearchConfig | None = None,
        token_counter: TokenCounter | None = None,
        track_token_usage: bool = True,
        top_k_relationships: int = 10,
        top_k_sources: int = 2,
    ):
        self.graph_store = graph_store
        self.llm = track_usage(llm) if track_token_usage else llm
        self.embedder = embedder
        self.retrieval_query = retrieval_query
        self.reduce_prompt = reduce_prompt or REDUCE_PROMPT
        self.vector_index_name = vector_index_name
        self.fulltext_index_name = fulltext_index_name
        self.graph_name = graph_name
        self.config = config or DriftSearchConfig()
        self.counter = token_counter or ApproximateTokenCounter()
        self.top_k_relationships = top_k_relationships
        self.top_k_sources = top_k_sources
        self._retriever = self._build_retriever()
        self._mixed_context_builder: MixedContextBuilder | None = None

    def _retrieval_params(
        self, query_params: dict | None, query_vector: list[float] | None = None
    ) -> dict[str, Any]:
        return build_retrieval_params(
            self.top_k_relationships, self.top_k_sources, query_params, query_vector
        )

    def _build_retriever(self) -> HybridEntityRetriever:
        return build_hybrid_retriever(
            self.graph_store,
            self.embedder,
            vector_index_name=self.vector_index_name,
            fulltext_index_name=self.fulltext_index_name,
            retrieval_query=self.retrieval_query,
            graph_name=self.graph_name,
            context_mode="drift",
        )

    async def _embed_cached(self, text: str, embed_cache: dict[str, list[float]] | None) -> list[float]:
        if embed_cache is not None and text in embed_cache:
            return embed_cache[text]
        vector = await self.embedder.async_embed_query(text)
        if embed_cache is not None:
            embed_cache[text] = vector
        return vector

    async def search(
        self,
        query: str,
        top_k: int = 10,
        community_level: CommunityLevelSelector = None,
        query_vector: list[float] | None = None,
        effective_search_ratio: int = 1,
        query_params: dict | None = None,
        ranker: HybridRanker | str = "naive",
        alpha: float | None = None,
        synthesize_citation_metadata: bool = False,
        synthesis_metadata_keys: list[str] | None = None,
        synthesize_response: bool = True,
        conversation_history: str = "",
        include_graph_evidence: bool = False,
    ) -> SearchResult:
        """Run iterative DRIFT search across primer, action traversal, and reduction."""
        with run_scope():
            start = time.monotonic()
            state = DriftQueryState(query=query)
            call_lock = asyncio.Lock()
            embed_cache: dict[str, list[float]] = {}
            if query_vector is not None:
                embed_cache[query] = query_vector

            config = self.config
            target_selector = community_level if community_level is not None else config.community_level
            resolved_level = await asyncio.to_thread(
                resolve_community_level, self.graph_store, self.graph_name, target_selector
            )

            phase_start = time.monotonic()
            primer_result = await self._primer_phase(
                query,
                state,
                resolved_level,
                config.primer_top_k,
                conversation_history,
                query_vector,
                config,
                call_lock,
                unrestricted=target_selector in (None, "all"),
                embed_cache=embed_cache,
            )
            state.phase_ms["primer"] = int((time.monotonic() - phase_start) * 1000)

            if primer_result.get("fallback"):
                reason = primer_result.get("fallback_reason", "missing_report_embeddings")
                logger.debug("drift phase=primer ms=%d fallback=%s", state.phase_ms["primer"], reason)
                result = await self._fallback_search(
                    query=query,
                    state=state,
                    top_k=top_k,
                    effective_search_ratio=effective_search_ratio,
                    query_params=query_params,
                    ranker=ranker,
                    alpha=alpha,
                    synthesize_response=synthesize_response,
                    reason=reason,
                    call_lock=call_lock,
                    query_vector=primer_result.get("query_vector"),
                    include_graph_evidence=include_graph_evidence,
                    embed_cache=embed_cache,
                )
                self._add_citation_warnings(result, state)
                return result

            phase_start = time.monotonic()
            await self._traversal_phase(
                query,
                state,
                config,
                top_k,
                effective_search_ratio,
                query_params,
                ranker,
                alpha,
                conversation_history,
                synthesize_citation_metadata,
                synthesis_metadata_keys,
                call_lock,
                synthesize_response,
                include_graph_evidence,
                embed_cache=embed_cache,
            )
            state.phase_ms["traversal"] = int((time.monotonic() - phase_start) * 1000)
            logger.debug(
                "drift phase=traversal ms=%d actions=%d llm_calls=%d",
                state.phase_ms["traversal"], len(state.actions), state.total_llm_calls,
            )

            phase_start = time.monotonic()
            result = await self._reduction_phase(
                query=query,
                state=state,
                synthesize_response=synthesize_response,
                conversation_history=conversation_history,
                call_lock=call_lock,
                include_graph_evidence=include_graph_evidence,
                selected_reports=primer_result.get("selected_reports"),
            )
            elapsed_ms = int((time.monotonic() - start) * 1000)
            state.phase_ms["reduce"] = int((time.monotonic() - phase_start) * 1000)
            state.phase_ms["total"] = elapsed_ms
            trace = result.metadata.setdefault("drift_trace", {})
            trace.setdefault("phase_tokens", {})["elapsed_ms"] = elapsed_ms
            trace["phase_ms"] = dict(state.phase_ms)
            logger.debug(
                "drift phase=reduce ms=%d total ms=%d actions=%d llm_calls=%d",
                state.phase_ms["reduce"], elapsed_ms, len(state.actions), state.total_llm_calls,
            )
            self._add_citation_warnings(result, state)
            return result

    @staticmethod
    def _add_citation_warnings(result: SearchResult, state: DriftQueryState) -> None:
        if warnings := [f for f in state.failures if isinstance(f, dict)]:
            result.metadata["citation_warnings"] = warnings

    async def _primer_phase(
        self,
        query: str,
        state: DriftQueryState,
        resolved_level: int | None,
        primer_top_k: int,
        conversation_history: str,
        query_vector: list[float] | None,
        config: DriftSearchConfig,
        call_lock: asyncio.Lock,
        *,
        unrestricted: bool,
        embed_cache: dict[str, list[float]] | None = None,
    ) -> dict:
        return await run_primer_phase(
            self, query, state, resolved_level, primer_top_k, conversation_history,
            query_vector, config, call_lock, unrestricted=unrestricted, embed_cache=embed_cache,
        )

    async def _hyde_rerank(
        self,
        query: str,
        reports: list[dict],
        query_vector: list[float],
        state: DriftQueryState,
        config: DriftSearchConfig,
        call_lock: asyncio.Lock,
        resolved_level: int | None,
        primer_top_k: int,
        *,
        embed_cache: dict[str, list[float]] | None = None,
    ) -> list[dict]:
        return await hyde_rerank(
            self, query, reports, query_vector, state, config, call_lock,
            resolved_level, primer_top_k, embed_cache=embed_cache,
        )

    async def _primer_with_folds(
        self,
        query: str,
        reports: list[dict],
        state: DriftQueryState,
        config: DriftSearchConfig,
        conversation_history: str,
        call_lock: asyncio.Lock,
        report_keys: _PrimerReportKeys | None,
    ) -> tuple[dict, list[dict] | None]:
        return await primer_with_folds(
            self, query, reports, state, config, conversation_history, call_lock, report_keys
        )

    @staticmethod
    def _split_into_folds(reports: list[dict], n_folds: int) -> list[list[dict]]:
        if n_folds <= 1 or len(reports) <= 1:
            return [reports]
        fold_size = max(1, len(reports) // n_folds)
        return [reports[i : i + fold_size] for i in range(0, len(reports), fold_size)]

    async def _traversal_phase(
        self,
        query: str,
        state: DriftQueryState,
        config: DriftSearchConfig,
        top_k: int,
        effective_search_ratio: int,
        query_params: dict | None,
        ranker: HybridRanker | str,
        alpha: float | None,
        conversation_history: str,
        synthesize_citation_metadata: bool,
        synthesis_metadata_keys: list[str] | None,
        call_lock: asyncio.Lock,
        synthesize_response: bool,
        include_graph_evidence: bool = False,
        *,
        embed_cache: dict[str, list[float]] | None = None,
    ) -> None:
        pending: list[DriftAction] = []
        action_counter = 0
        seen_questions = {normalize_question(query)}
        traversal_call_limit = max(config.max_llm_calls - (1 if synthesize_response else 0), 0)
        selection_rng = _random.Random(zlib.crc32(query.encode("utf-8")))

        def enqueue(follow_ups: list, parent_id: str, depth: int) -> None:
            nonlocal action_counter
            for fq in follow_ups:
                if not isinstance(fq, str):
                    continue
                normalized = normalize_question(fq)
                if not normalized or normalized in seen_questions:
                    continue
                seen_questions.add(normalized)
                action_counter += 1
                pending.append(DriftAction(id=f"action:{action_counter}", parent_id=parent_id, depth=depth, query=fq))

        if config.max_rounds == 0 or config.actions_per_round == 0:
            state.stopping_reason = "all_actions_completed"
            return

        if primer := (state.actions[0] if state.actions else None):
            if primer.follow_ups:
                enqueue(primer.follow_ups, "primer", 1)

        for _ in range(config.max_rounds):
            if not pending:
                break
            if state.total_llm_calls >= traversal_call_limit:
                state.stopping_reason = "max_llm_calls_reached"
                break

            selection_rng.shuffle(pending)
            selected = pending[: config.actions_per_round]
            del pending[: config.actions_per_round]

            offset = 0
            while offset < len(selected):
                available_calls = traversal_call_limit - state.total_llm_calls
                if available_calls <= 0:
                    state.stopping_reason = "max_llm_calls_reached"
                    break
                chunk = selected[offset : offset + min(config.action_concurrency, available_calls)]
                offset += len(chunk)

                tasks = [
                    self._process_action(
                        action,
                        query,
                        state,
                        config,
                        top_k,
                        effective_search_ratio,
                        query_params,
                        ranker,
                        alpha,
                        conversation_history,
                        synthesize_citation_metadata,
                        synthesis_metadata_keys,
                        call_lock,
                        traversal_call_limit,
                        include_graph_evidence,
                        embed_cache=embed_cache,
                    )
                    for action in chunk
                ]
                results = await asyncio.gather(*tasks, return_exceptions=True)

                for action, result in zip(chunk, results, strict=True):
                    if isinstance(result, Exception):
                        action.status = "failed"
                        state.failures.append(f"action {action.id} failed: {result}")
                    state.actions.append(action)
                    if action.status == "completed" and action.follow_ups:
                        enqueue(action.follow_ups, action.id, action.depth + 1)

            if state.stopping_reason:
                break

        if not state.stopping_reason:
            if not pending:
                state.stopping_reason = "all_actions_completed"
            elif state.total_llm_calls >= traversal_call_limit:
                state.stopping_reason = "max_llm_calls_reached"
            else:
                state.stopping_reason = "max_rounds_reached"

    async def _process_action(
        self,
        action: DriftAction,
        original_query: str,
        state: DriftQueryState,
        config: DriftSearchConfig,
        top_k: int,
        effective_search_ratio: int,
        query_params: dict | None,
        ranker: HybridRanker | str,
        alpha: float | None,
        conversation_history: str,
        synthesize_citation_metadata: bool,
        synthesis_metadata_keys: list[str] | None,
        call_lock: asyncio.Lock,
        llm_call_limit: int,
        include_graph_evidence: bool = False,
        *,
        embed_cache: dict[str, list[float]] | None = None,
    ) -> None:
        try:
            action_vector = await self._embed_cached(action.query, embed_cache)
            retriever_result = await self._retriever.search(
                query_text=action.query,
                query_vector=action_vector,
                top_k=top_k,
                effective_search_ratio=effective_search_ratio,
                query_params=self._retrieval_params(query_params, action_vector),
                ranker=ranker,
                alpha=alpha,
            )
        except Exception as error:
            action.status = "failed"
            state.failures.append(f"retrieval failed for {action.id}: {error}")
            return

        mixed = await asyncio.to_thread(
            self._build_action_mixed_context,
            retriever_result,
            synthesize_citation_metadata=synthesize_citation_metadata,
            synthesis_metadata_keys=synthesis_metadata_keys,
        )
        state.failures.extend(mixed.citation_warnings)
        action.citations = mixed.citations
        action.context = mixed.context
        if include_graph_evidence:
            action.graph = await self._action_graph_evidence(action_id=action.id, mixed=mixed)

        parent = next((a for a in state.actions if a.id == action.parent_id), None) if action.parent_id else None
        prompt = ACTION_PROMPT.format(
            query=original_query,
            action_query=action.query,
            parent_answer=parent.answer if parent else "",
            local_context=mixed.context,
            conversation_history=format_history(conversation_history),
        )
        try:
            response = await self._invoke_llm(prompt, state, llm_call_limit, call_lock, "action")
            data = await self._parse_json_strict(
                response.content, state, phase="action", max_llm_calls=llm_call_limit, call_lock=call_lock
            )
            action.answer = data.get("answer", "")
            action.score = float(data.get("score", 0))
            action.follow_ups = data.get("follow_ups", [])
            action.references = data.get("references", [])
            if action.references:
                try:
                    ref_citations = await asyncio.to_thread(
                        resolve_reference_citations, self.graph_store, self.graph_name, action.references
                    )
                    action.citations = _dedupe_citations(action.citations + ref_citations)
                except Exception:
                    state.failures.append({"code": "citation_resolution_failed", "stage": "reference"})
            action.status = "completed"
        except Exception as error:
            action.status = "failed"
            state.failures.append(f"action LLM failed for {action.id}: {error}")

    def _build_action_mixed_context(
        self,
        retriever_result: Any,
        *,
        community_level: CommunityLevelSelector = "coarsest",
        synthesize_citation_metadata: bool = False,
        synthesis_metadata_keys: list[str] | None = None,
    ) -> MixedContextResult:
        if self._mixed_context_builder is None:
            self._mixed_context_builder = MixedContextBuilder(
                graph_store=self.graph_store, embedder=self.embedder, graph_name=self.graph_name
            )
        entity_matches, entity_context_rows = extract_entity_matches(retriever_result)
        return self._mixed_context_builder.build_context(
            entity_matches=entity_matches,
            entity_context_rows=entity_context_rows,
            token_budget=self.config.action_mixed_context_tokens,
            community_level=community_level,
            synthesize_citation_metadata=synthesize_citation_metadata,
            synthesis_metadata_keys=synthesis_metadata_keys,
        )

    async def _action_graph_evidence(self, *, action_id: str, mixed: MixedContextResult) -> dict:
        return await build_evidence(
            graph_name=self.graph_name,
            mode="drift",
            graph_store=self.graph_store,
            entities=mixed.included_entities,
            relationships=mixed.included_relationships,
            reports=[{"community_id": c.community_id, "level": c.level} for c in mixed.included_community_reports],
            provenance={"action_id": action_id},
        )

    def _primer_report_selection(self, state: DriftQueryState) -> list[dict]:
        primer = next((a for a in state.actions if a.id == "primer"), None)
        selected = set(primer.report_ids if primer else [])
        chosen = [report for report in state.primer_reports if str(report.get("id")) in selected]
        return chosen or list(state.primer_reports)

    async def _reduction_graph_evidence(
        self,
        state: DriftQueryState,
        completed: list[DriftAction],
        packed_ids: set[str],
        selected_reports: list[dict] | None = None,
    ) -> dict:
        builder = GraphEvidenceBuilder(graph_name=self.graph_name, mode="drift", graph_store=self.graph_store)
        for action in completed:
            if action.id in packed_ids and action.graph:
                builder.add_payload(action.graph)
        primer_packed = "primer" in packed_ids
        reports = (
            self._primer_report_selection(state) if selected_reports is None else (selected_reports if primer_packed else [])
        )
        if primer_packed:
            await builder.expand_communities(reports, origin="primer")
        builder.set_provenance(
            retained_actions=sorted(packed_ids),
            explored_actions=sorted(a.id for a in completed if a.id not in packed_ids),
            primer_reports=[{"id": str(r.get("id")), "level": r.get("level")} for r in reports],
        )
        return builder.build()

    async def _reduction_phase(
        self,
        query: str,
        state: DriftQueryState,
        synthesize_response: bool,
        conversation_history: str,
        call_lock: asyncio.Lock,
        include_graph_evidence: bool = False,
        selected_reports: list[dict] | None = None,
    ) -> SearchResult:
        completed = sorted(
            (a for a in state.actions if a.status == "completed" and a.answer),
            key=lambda a: (-a.score, a.id),
        )
        packed = pack_items(
            [
                PackItem(id=a.id, text=f"[Score {a.score:.0f}] Q: {a.query}\nA: {a.answer}", priority=a.score)
                for a in completed
            ],
            self.config.reduce_budget_tokens,
            self.counter,
        )
        action_context = "\n\n".join(item.text for item in packed.included)
        packed_ids = {item.id for item in packed.included}

        raw_citations = [c for action in completed if action.id in packed_ids for c in action.citations]
        report_refs = extract_report_refs_from_state(state, selected_reports) if "primer" in packed_ids else []
        if report_refs:
            try:
                raw_citations.extend(
                    await asyncio.to_thread(resolve_reference_citations, self.graph_store, self.graph_name, report_refs)
                )
            except Exception:
                state.failures.append({"code": "citation_resolution_failed", "stage": "reference"})
        all_citations = _dedupe_citations(raw_citations)

        graph = (
            await self._reduction_graph_evidence(state, completed, packed_ids, selected_reports)
            if include_graph_evidence
            else {}
        )

        if not synthesize_response:
            return self._build_search_result(
                query,
                "",
                action_context,
                all_citations,
                {"synthesize_response": False, "response_synthesis_skipped": True, "drift_trace": build_trace(state)},
                graph,
            )

        if not action_context:
            return self._build_search_result(
                query, "No relevant information found.", "", all_citations, {"drift_trace": build_trace(state)}, graph
            )

        prompt = self.reduce_prompt.format(
            query=query, action_context=action_context, conversation_history=format_history(conversation_history)
        )
        try:
            answer = (
                await self._invoke_llm(prompt, state, self.config.max_llm_calls, call_lock, "reduce")
            ).content
        except _LLMCallLimitReached:
            state.stopping_reason = "max_llm_calls_reached"
            state.failures.append("reduce LLM skipped: max_llm_calls reached")
            answer = completed[0].answer if completed else "No relevant information found."
        except Exception as error:
            state.failures.append(f"reduce LLM failed: {error}")
            answer = "Failed to synthesize final answer."

        return self._build_search_result(
            query, answer, action_context, all_citations, {"drift_trace": build_trace(state)}, graph
        )

    def _build_search_result(
        self, query: str, answer: str, context: str, citations: list, metadata: dict[str, Any], graph: dict
    ) -> SearchResult:
        token_usage = usage_snapshot(self.llm)
        if token_usage is not None:
            metadata["token_usage"] = token_usage
        return SearchResult(
            query=query, mode="drift", answer=answer, context=context, citations=citations, metadata=metadata, graph=graph
        )

    async def _fallback_search(
        self,
        query: str,
        state: DriftQueryState,
        top_k: int,
        effective_search_ratio: int,
        query_params: dict | None,
        ranker: HybridRanker | str,
        alpha: float | None,
        synthesize_response: bool,
        reason: str,
        call_lock: asyncio.Lock,
        include_graph_evidence: bool = False,
        query_vector: list[float] | None = None,
        embed_cache: dict[str, list[float]] | None = None,
    ) -> SearchResult:
        return await run_fallback_search(
            self,
            query,
            state,
            top_k,
            effective_search_ratio,
            query_params,
            ranker,
            alpha,
            synthesize_response,
            reason,
            call_lock,
            include_graph_evidence=include_graph_evidence,
            query_vector=query_vector,
            embed_cache=embed_cache,
        )

    async def _parse_json_strict(
        self, content: str, state: DriftQueryState, *, phase: str, max_llm_calls: int, call_lock: asyncio.Lock
    ) -> dict:
        try:
            return validate_drift_json(decode_drift_json(content), phase, log=logger)
        except (ValueError, TypeError, json.JSONDecodeError) as error:
            repair_prompt = REPAIR_PROMPT.format(errors=str(error), raw_content=content[:2000])
            response = await self._invoke_llm(repair_prompt, state, max_llm_calls, call_lock, f"{phase}_repair")
            try:
                return validate_drift_json(decode_drift_json(response.content), phase, log=logger)
            except (ValueError, TypeError, json.JSONDecodeError) as repaired_error:
                raise ValueError(f"{phase} JSON remained invalid after one repair: {repaired_error}") from repaired_error

    async def _invoke_llm(
        self, prompt: str, state: DriftQueryState, max_llm_calls: int, call_lock: asyncio.Lock, phase: str
    ):
        async with call_lock:
            if state.total_llm_calls >= max_llm_calls:
                raise _LLMCallLimitReached("max_llm_calls reached")
            state.total_llm_calls += 1
        with token_stage(f"drift.{phase}"):
            response = await self.llm.ainvoke(prompt)
        state.phase_tokens[phase] = state.phase_tokens.get(phase, 0) + self.counter.count(prompt + response.content)
        return response


__all__ = [
    "ACTION_PROMPT",
    "FALLBACK_ANSWER_PROMPT",
    "HYDE_PROMPT",
    "PRIMER_PROMPT",
    "PRIMER_REPORT_KEY_INSTRUCTION",
    "REDUCE_PROMPT",
    "REPAIR_PROMPT",
    "DriftSearchRetriever",
]
