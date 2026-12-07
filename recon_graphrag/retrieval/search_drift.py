"""DRIFT search: Dynamic Reasoning and Inference with Flexible Traversal.

Paper-aligned iterative DRIFT that begins with semantic community-report
retrieval, generates follow-up questions, performs local subgraph searches
for each follow-up, and reduces all gathered evidence into a final answer.

Pipeline:
1. Primer: embed query → vector search community reports → LLM generates
   initial answer, score, and follow-up questions (strict JSON).
2. Traversal: bounded-round expansion from a shared pending pool of
   follow-up questions via local entity retrieval + LLM scoring, respecting
   rounds/selected-actions-per-round/LLM-call/concurrency limits.
3. Reduction: sort completed actions by score, token-pack, LLM synthesizes
   final answer.
"""

from __future__ import annotations

import asyncio
import json
import logging
import random as _random
import time
import zlib
from typing import Any, Optional

from recon_graphrag.embeddings.base import BaseEmbedder
from recon_graphrag.graphdb.base import GraphStore
from recon_graphrag.llm.base import BaseLLM
from recon_graphrag.models.types import SearchResult
from recon_graphrag.observability import (
    run_scope,
    token_stage,
    track_usage,
    usage_snapshot,
)
from recon_graphrag.retrieval._common import (
    build_hybrid_retriever,
    build_retrieval_params,
    extract_json_object,
)
from recon_graphrag.retrieval._drift_helpers import (
    _PrimerReportKeys,
    build_trace,
    decode_drift_json,
    extract_report_refs_from_state,
    format_history,
    format_primer_reports,
    normalize_primer_report_text,
    normalize_question,
    primer_report_aliases,
    primer_report_identity,
    primer_report_keys,
    replace_primer_report_aliases,
    resolve_primer_reports,
    validate_drift_json,
)
from recon_graphrag.retrieval._drift_prompts import (
    ACTION_PROMPT,
    FALLBACK_ANSWER_PROMPT,
    HYDE_PROMPT,
    PRIMER_PROMPT,
    PRIMER_REPORT_KEY_INSTRUCTION,
    REDUCE_PROMPT,
    REPAIR_PROMPT,
)
from recon_graphrag.retrieval.citations import (
    _dedupe_citations,
    resolve_chunk_citations,
    resolve_reference_citations,
)
from recon_graphrag.retrieval.community_levels import (
    CommunityLevelSelector,
    resolve_community_level,
)
from recon_graphrag.retrieval.drift_types import (
    DriftAction,
    DriftQueryState,
    DriftSearchConfig,
)
from recon_graphrag.retrieval.graph_evidence import (
    GraphEvidenceBuilder,
    build_evidence,
)
from recon_graphrag.retrieval.hybrid import HybridEntityRetriever, HybridRanker
from recon_graphrag.retrieval.mixed_context import MixedContextBuilder
from recon_graphrag.retrieval.search_local import (
    _format_entity_context,
    _source_chunk_ids_from_result,
)
from recon_graphrag.utils.tokens import (
    ApproximateTokenCounter,
    PackItem,
    TokenCounter,
    pack_items,
)

logger = logging.getLogger(__name__)


class _LLMCallLimitReached(RuntimeError):
    """Internal signal used to enforce a per-search hard call budget."""


class DriftSearchRetriever:
    """DRIFT search: iterative traversal with community report priming."""

    def __init__(
        self,
        graph_store: GraphStore,
        llm: BaseLLM,
        embedder: BaseEmbedder,
        retrieval_query: Optional[str] = None,  # noqa: UP045 - public signature compatibility
        reduce_prompt: Optional[str] = None,  # noqa: UP045 - public signature compatibility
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
    ) -> dict:
        """Set database-side relationship and source limits for each seed entity."""
        return build_retrieval_params(
            self.top_k_relationships,
            self.top_k_sources,
            query_params,
            query_vector,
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

    async def _embed_cached(
        self, text: str, embed_cache: dict[str, list[float]] | None
    ) -> list[float]:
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
        """Run iterative DRIFT search."""
        with run_scope():
            start = time.monotonic()
            state = DriftQueryState(query=query)
            call_lock = asyncio.Lock()
            embed_cache: dict[str, list[float]] = {}
            if query_vector is not None:
                embed_cache[query] = query_vector

            config = self.config
            target_selector = (
                community_level if community_level is not None else config.community_level
            )
            resolved_level = await asyncio.to_thread(
                resolve_community_level,
                self.graph_store,
                self.graph_name,
                target_selector,
            )

            # --- Phase 1: Primer ---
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
                logger.debug(
                    "drift phase=primer ms=%d fallback=%s",
                    int((time.monotonic() - phase_start) * 1000),
                    primer_result.get("fallback_reason", "missing_report_embeddings"),
                )
                result = await self._fallback_search(
                    query=query,
                    state=state,
                    top_k=top_k,
                    effective_search_ratio=effective_search_ratio,
                    query_params=query_params,
                    ranker=ranker,
                    alpha=alpha,
                    synthesize_response=synthesize_response,
                    reason=primer_result.get("fallback_reason", "missing_report_embeddings"),
                    call_lock=call_lock,
                    query_vector=primer_result.get("query_vector"),
                    include_graph_evidence=include_graph_evidence,
                    embed_cache=embed_cache,
                )
                self._add_citation_warnings(result, state)
                return result

            # --- Phase 2: Traversal ---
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
                int((time.monotonic() - phase_start) * 1000),
                len(state.actions),
                state.total_llm_calls,
            )

            # --- Phase 3: Reduction ---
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
            # Total wall time covers reduction, citations and graph evidence.
            elapsed_ms = int((time.monotonic() - start) * 1000)
            state.phase_ms["reduce"] = int((time.monotonic() - phase_start) * 1000)
            state.phase_ms["total"] = elapsed_ms
            trace = result.metadata.setdefault("drift_trace", {})
            trace.setdefault("phase_tokens", {})["elapsed_ms"] = elapsed_ms
            # The trace is built inside the reduction phase, so republish timings.
            trace["phase_ms"] = dict(state.phase_ms)
            logger.debug(
                "drift phase=reduce ms=%d total ms=%d actions=%d llm_calls=%d",
                int((time.monotonic() - phase_start) * 1000),
                elapsed_ms,
                len(state.actions),
                state.total_llm_calls,
            )
            self._add_citation_warnings(result, state)
            return result

    @staticmethod
    def _add_citation_warnings(result: SearchResult, state: DriftQueryState) -> None:
        warnings = [f for f in state.failures if isinstance(f, dict)]
        if warnings:
            result.metadata["citation_warnings"] = warnings

    # Phase 1: Primer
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
        """Embed query, search community reports, parse primer JSON."""
        if query_vector is None:
            phase_start = time.monotonic()
            try:
                query_vector = await self._embed_cached(query, embed_cache)
            except Exception as e:
                state.failures.append(f"query embedding failed: {e}")
                return {"fallback": True, "fallback_reason": "query_embedding_failed"}
            logger.debug(
                "drift phase=embed ms=%d",
                int((time.monotonic() - phase_start) * 1000),
            )

        if resolved_level is None and not unrestricted:
            return {
                "fallback": True,
                "fallback_reason": "no_community_level",
                "query_vector": query_vector,
            }

        try:
            reports = await asyncio.to_thread(
                self.graph_store.vector_search_community_reports,
                query_vector=query_vector,
                graph_name=self.graph_name,
                top_k=primer_top_k,
                level=resolved_level,
            )
        except Exception as e:
            state.failures.append(f"report vector search failed: {e}")
            return {
                "fallback": True,
                "fallback_reason": "missing_report_embeddings",
                "query_vector": query_vector,
            }

        if not reports:
            return {
                "fallback": True,
                "fallback_reason": "no_report_results",
                "query_vector": query_vector,
            }

        if config.use_hyde:
            phase_start = time.monotonic()
            reports = await self._hyde_rerank(
                query,
                reports,
                query_vector,
                state,
                config,
                call_lock,
                resolved_level,
                primer_top_k,
                embed_cache=embed_cache,
            )
            logger.debug(
                "drift phase=hyde ms=%d reports=%d",
                int((time.monotonic() - phase_start) * 1000),
                len(reports),
            )
            if not reports:
                return {
                    "fallback": True,
                    "fallback_reason": "hyde_rerank_failed",
                    "query_vector": query_vector,
                }

        state.primer_reports = reports
        report_keys = self._primer_report_keys(reports) if unrestricted else None
        selected_reports = None

        if config.primer_folds > 1:
            data, selected_reports = await self._primer_with_folds(
                query, reports, state, config, conversation_history, call_lock, report_keys
            )
        else:
            report_context = self._format_primer_reports(reports, report_keys)
            prompt = PRIMER_PROMPT.format(
                query=query,
                report_context=report_context,
                conversation_history=self._format_history(conversation_history),
            )
            try:
                response = await self._invoke_llm(
                    prompt, state, config.max_llm_calls, call_lock, "primer"
                )
                data = await self._parse_json_strict(
                    response.content,
                    state,
                    phase="primer",
                    max_llm_calls=config.max_llm_calls,
                    call_lock=call_lock,
                )
            except Exception as e:
                state.failures.append(f"primer LLM failed: {e}")
                return {
                    "fallback": True,
                    "fallback_reason": "primer_llm_failed",
                    "query_vector": query_vector,
                }
            if report_keys is not None:
                selected_reports = self._resolve_primer_reports(
                    reports, report_keys, data["report_ids"]
                )

        self._normalize_primer_report_text(data, report_keys)

        primer_action = DriftAction(
            id="primer",
            parent_id=None,
            depth=0,
            query=query,
            answer=data.get("answer", ""),
            score=float(data.get("score", 0)),
            status="completed",
            context=self._format_primer_reports(reports),
            follow_ups=data.get("follow_ups", []),
            references=data.get("references", []),
            report_ids=(
                data.get("report_ids", [])
                if selected_reports is None
                else [self._primer_report_identity(report)[0] for report in selected_reports]
            ),
        )
        state.actions.append(primer_action)

        return {
            "fallback": False,
            "query_vector": query_vector,
            "selected_reports": selected_reports,
        }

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
        """Generate hypothetical answer, re-embed, re-search reports."""
        # hash() is salted per process; crc32 keeps template choice reproducible.
        rng = _random.Random(zlib.crc32(query.encode("utf-8")))
        template = rng.choice(reports)
        template_text = template.get("report_text", "")

        hyde_prompt = HYDE_PROMPT.format(query=query, template_report=template_text)
        try:
            response = await self._invoke_llm(
                hyde_prompt, state, config.max_llm_calls, call_lock, "hyde"
            )
            hypothetical = response.content
        except Exception as e:
            state.failures.append(f"HyDE LLM failed: {e}")
            return reports

        try:
            hyde_vector = await self._embed_cached(hypothetical, embed_cache)
        except Exception as e:
            state.failures.append(f"HyDE embedding failed: {e}")
            return reports

        try:
            reranked = await asyncio.to_thread(
                self.graph_store.vector_search_community_reports,
                query_vector=hyde_vector,
                graph_name=self.graph_name,
                top_k=primer_top_k,
                level=resolved_level,
            )
        except Exception as e:
            state.failures.append(f"HyDE re-search failed: {e}")
            return reports

        return reranked if reranked else reports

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
        """Run primer folds in parallel and combine follow-ups and report selections."""
        folds = self._split_into_folds(reports, config.primer_folds)

        async def _process_fold(fold_reports: list[dict]) -> dict | None:
            report_context = self._format_primer_reports(fold_reports, report_keys)
            prompt = PRIMER_PROMPT.format(
                query=query,
                report_context=report_context,
                conversation_history=self._format_history(conversation_history),
            )
            try:
                response = await self._invoke_llm(
                    prompt, state, config.max_llm_calls, call_lock, "primer_fold"
                )
                return await self._parse_json_strict(
                    response.content,
                    state,
                    phase="primer",
                    max_llm_calls=config.max_llm_calls,
                    call_lock=call_lock,
                )
            except Exception as e:
                state.failures.append(f"primer fold LLM failed: {e}")
                return None

        results = await asyncio.gather(*[_process_fold(f) for f in folds])

        best_data = None
        best_score = -1.0
        all_follow_ups: list[str] = []
        all_report_ids: list[str] = []
        all_references: list[dict] = []
        explicit_reports: list[dict] = []
        seen_reports: list[dict] = []

        for data, fold_reports in zip(results, folds, strict=True):
            if data is None:
                continue
            score = float(data.get("score", 0))
            if score > best_score:
                best_score = score
                best_data = data
            all_follow_ups.extend(data.get("follow_ups", []))
            report_ids = data.get("report_ids", [])
            all_report_ids.extend(report_ids)
            all_references.extend(data.get("references", []))
            if report_keys is not None:
                if report_ids:
                    explicit_reports.extend(
                        self._resolve_primer_reports(fold_reports, report_keys, report_ids)
                    )
                else:
                    seen_reports.extend(fold_reports)

        selected_reports = None
        if report_keys is not None:
            # Attempted selections must not widen to rows from other folds.
            selected_reports = list(
                {
                    self._primer_report_identity(report): report
                    for report in (explicit_reports if all_report_ids else seen_reports)
                }.values()
            )

        if best_data is None:
            return {
                "answer": "No relevant information found.",
                "score": 0,
                "follow_ups": [],
                "report_ids": [],
                "references": [],
            }, selected_reports

        best_data["follow_ups"] = list(dict.fromkeys(all_follow_ups))
        best_data["report_ids"] = list(dict.fromkeys(all_report_ids))
        best_data["references"] = all_references
        return best_data, selected_reports

    @staticmethod
    def _split_into_folds(reports: list[dict], n_folds: int) -> list[list[dict]]:
        """Split reports into n roughly equal folds."""
        if n_folds <= 1 or len(reports) <= 1:
            return [reports]
        fold_size = max(1, len(reports) // n_folds)
        return [reports[i : i + fold_size] for i in range(0, len(reports), fold_size)]

    # Phase 2: Traversal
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
        """Bounded-round expansion from a shared pending-question pool."""
        pending: list[DriftAction] = []
        action_counter = 0
        seen_questions = {self._normalize_question(query)}
        traversal_call_limit = max(
            config.max_llm_calls - (1 if synthesize_response else 0), 0
        )
        selection_rng = _random.Random(zlib.crc32(query.encode("utf-8")))

        def enqueue(follow_ups: list, parent_id: str, depth: int) -> None:
            nonlocal action_counter
            for fq in follow_ups:
                if not isinstance(fq, str):
                    continue
                normalized = self._normalize_question(fq)
                if not normalized or normalized in seen_questions:
                    continue
                seen_questions.add(normalized)
                action_counter += 1
                pending.append(
                    DriftAction(
                        id=f"action:{action_counter}",
                        parent_id=parent_id,
                        depth=depth,
                        query=fq,
                    )
                )

        if config.max_rounds == 0 or config.actions_per_round == 0:
            state.stopping_reason = "all_actions_completed"
            return

        primer = state.actions[0] if state.actions else None
        if primer and primer.follow_ups:
            enqueue(primer.follow_ups, "primer", 1)

        for _ in range(config.max_rounds):
            if not pending:
                break
            if state.total_llm_calls >= traversal_call_limit:
                state.stopping_reason = "max_llm_calls_reached"
                break

            # One seeded shuffle per round; unselected questions stay available.
            selection_rng.shuffle(pending)
            selected = pending[: config.actions_per_round]
            del pending[: config.actions_per_round]

            offset = 0
            while offset < len(selected):
                available_calls = traversal_call_limit - state.total_llm_calls
                if available_calls <= 0:
                    state.stopping_reason = "max_llm_calls_reached"
                    break
                chunk = selected[
                    offset : offset + min(config.action_concurrency, available_calls)
                ]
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

                    # Every completed action contributes questions to the next round.
                    if action.status == "completed" and action.follow_ups:
                        enqueue(action.follow_ups, action.id, action.depth + 1)

            if state.stopping_reason:
                break

        if not state.stopping_reason:
            if not pending:
                state.stopping_reason = "all_actions_completed"
            elif state.total_llm_calls >= traversal_call_limit:
                # Budget, not the round limit, is what left work unfinished.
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
        """Process a single follow-up action."""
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
        except Exception as e:
            action.status = "failed"
            state.failures.append(f"retrieval failed for {action.id}: {e}")
            return

        mixed = None
        if config.action_use_mixed_context:
            mixed = await asyncio.to_thread(
                self._build_action_mixed_context,
                retriever_result,
                synthesize_citation_metadata=synthesize_citation_metadata,
                synthesis_metadata_keys=synthesis_metadata_keys,
            )
            state.failures.extend(mixed.citation_warnings)
            action.citations = mixed.citations
            local_context = mixed.context
        else:
            chunk_ids = _source_chunk_ids_from_result(retriever_result)
            if chunk_ids:
                try:
                    action.citations = await asyncio.to_thread(
                        resolve_chunk_citations,
                        self.graph_store,
                        self.graph_name,
                        chunk_ids,
                    )
                except Exception:
                    state.failures.append(
                        {"code": "citation_resolution_failed", "stage": "chunk"}
                    )
            local_context = _format_entity_context(
                retriever_result,
                citations=(action.citations if synthesize_citation_metadata else None),
                citation_metadata_keys=synthesis_metadata_keys,
                drift=True,
            )
        action.context = local_context

        if include_graph_evidence:
            action.graph = await self._action_graph_evidence(
                mixed=mixed, retriever_result=retriever_result, action_id=action.id
            )

        parent_answer = ""
        if action.parent_id:
            parent = next((a for a in state.actions if a.id == action.parent_id), None)
            if parent:
                parent_answer = parent.answer

        prompt = ACTION_PROMPT.format(
            query=original_query,
            action_query=action.query,
            parent_answer=parent_answer,
            local_context=local_context,
            conversation_history=self._format_history(conversation_history),
        )

        try:
            response = await self._invoke_llm(
                prompt, state, llm_call_limit, call_lock, "action"
            )
            data = await self._parse_json_strict(
                response.content,
                state,
                phase="action",
                max_llm_calls=llm_call_limit,
                call_lock=call_lock,
            )
            action.answer = data.get("answer", "")
            action.score = float(data.get("score", 0))
            action.follow_ups = data.get("follow_ups", [])
            action.references = data.get("references", [])
            if action.references:
                try:
                    ref_citations = await asyncio.to_thread(
                        resolve_reference_citations,
                        self.graph_store,
                        self.graph_name,
                        action.references,
                    )
                    action.citations = _dedupe_citations(
                        action.citations + ref_citations
                    )
                except Exception:
                    state.failures.append(
                        {"code": "citation_resolution_failed", "stage": "reference"}
                    )
            action.status = "completed"
        except Exception as e:
            action.status = "failed"
            state.failures.append(f"action LLM failed for {action.id}: {e}")

    def _build_action_mixed_context(
        self,
        retriever_result,
        *,
        synthesize_citation_metadata: bool = False,
        synthesis_metadata_keys: list[str] | None = None,
    ):
        """Build mixed context for a DRIFT action using MixedContextBuilder."""
        if self._mixed_context_builder is None:
            self._mixed_context_builder = MixedContextBuilder(
                graph_store=self.graph_store,
                embedder=self.embedder,
                graph_name=self.graph_name,
            )

        entity_matches = []
        entity_context_rows = []
        for item in retriever_result.items:
            content = item.content
            if not isinstance(content, dict):
                continue
            entity_context_rows.append(content)
            score = content.get("score", 0.0)
            entity_id = content.get("entity_id") or content.get("title", "")
            entity_matches.append({"id": entity_id, "score": score})

        return self._mixed_context_builder.build_context(
            entity_matches=entity_matches,
            entity_context_rows=entity_context_rows,
            token_budget=self.config.action_mixed_context_tokens,
            synthesize_citation_metadata=synthesize_citation_metadata,
            synthesis_metadata_keys=synthesis_metadata_keys,
        )

    async def _action_graph_evidence(
        self, *, action_id: str, mixed=None, retriever_result=None
    ) -> dict:
        """Structured evidence for one action's local context."""
        if mixed is not None:
            return await build_evidence(
                graph_name=self.graph_name,
                mode="drift",
                graph_store=self.graph_store,
                entities=mixed.included_entities,
                relationships=mixed.included_relationships,
                reports=[
                    {"community_id": c.community_id, "level": c.level}
                    for c in mixed.included_community_reports
                ],
                provenance={"action_id": action_id},
            )
        rows = [
            item.content
            for item in (retriever_result.items if retriever_result else [])
            if isinstance(item.content, dict)
        ]
        # DRIFT renders every relationship of an entity, so no top_k cut here.
        return await build_evidence(
            graph_name=self.graph_name,
            mode="drift",
            graph_store=self.graph_store,
            rows=rows,
            provenance={"action_id": action_id},
        )

    def _primer_report_selection(self, state: DriftQueryState) -> list[dict]:
        """Reports the primer explicitly selected, else every report it read."""
        primer = next((a for a in state.actions if a.id == "primer"), None)
        selected = set(primer.report_ids if primer else [])
        chosen = [
            report
            for report in state.primer_reports
            if str(report.get("id")) in selected
        ]
        return chosen or list(state.primer_reports)

    async def _reduction_graph_evidence(
        self,
        state: DriftQueryState,
        completed: list[DriftAction],
        packed_ids: set[str],
        selected_reports: list[dict] | None = None,
    ) -> dict:
        """Merge evidence of the actions packed into the final reduction."""
        builder = GraphEvidenceBuilder(
            graph_name=self.graph_name, mode="drift", graph_store=self.graph_store
        )
        for action in completed:
            if action.id in packed_ids and action.graph:
                builder.add_payload(action.graph)
        primer_packed = "primer" in packed_ids
        if selected_reports is None:
            reports = self._primer_report_selection(state)
        else:
            reports = selected_reports if primer_packed else []
        if primer_packed:
            await builder.expand_communities(reports, origin="primer")
        primer_reports = [
            {"id": str(report.get("id")), "level": report.get("level")}
            for report in reports
        ]
        builder.set_provenance(
            retained_actions=sorted(packed_ids),
            explored_actions=sorted(
                action.id for action in completed if action.id not in packed_ids
            ),
            primer_reports=primer_reports,
        )
        return builder.build()

    # Phase 3: Reduction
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
        """Sort actions by score, pack context, synthesize final answer."""
        completed = [a for a in state.actions if a.status == "completed" and a.answer]
        completed.sort(key=lambda a: (-a.score, a.id))

        action_items = [
            PackItem(
                id=a.id,
                text=f"[Score {a.score:.0f}] Q: {a.query}\nA: {a.answer}",
                priority=a.score,
            )
            for a in completed
        ]
        packed = pack_items(
            action_items, self.config.reduce_budget_tokens, self.counter
        )
        action_context = "\n\n".join(i.text for i in packed.included)

        all_citations = []
        seen_cite_keys: set[tuple[str, str]] = set()
        packed_ids = {i.id for i in packed.included}
        for a in completed:
            if a.id not in packed_ids:
                continue
            for cite in a.citations:
                key = (cite.document_id, cite.chunk_id)
                if key not in seen_cite_keys:
                    seen_cite_keys.add(key)
                    all_citations.append(cite)

        report_refs = (
            self._extract_report_refs_from_state(state, selected_reports)
            if "primer" in packed_ids
            else []
        )
        if report_refs:
            try:
                ref_citations = await asyncio.to_thread(
                    resolve_reference_citations,
                    self.graph_store,
                    self.graph_name,
                    report_refs,
                )
                for cite in ref_citations:
                    key = (cite.document_id, cite.chunk_id)
                    if key not in seen_cite_keys:
                        seen_cite_keys.add(key)
                        all_citations.append(cite)
            except Exception:
                state.failures.append(
                    {"code": "citation_resolution_failed", "stage": "reference"}
                )

        graph = (
            await self._reduction_graph_evidence(
                state, completed, packed_ids, selected_reports
            )
            if include_graph_evidence
            else {}
        )

        if not synthesize_response:
            metadata: dict[str, Any] = {
                "synthesize_response": False,
                "response_synthesis_skipped": True,
                "drift_trace": self._build_trace(state),
            }
            return self._build_search_result(
                query, "", action_context, all_citations, metadata, graph
            )

        if not action_context:
            return self._build_search_result(
                query,
                "No relevant information found.",
                "",
                all_citations,
                {"drift_trace": self._build_trace(state)},
                graph,
            )

        prompt = self.reduce_prompt.format(
            query=query,
            action_context=action_context,
            conversation_history=self._format_history(conversation_history),
        )
        try:
            response = await self._invoke_llm(
                prompt,
                state,
                self.config.max_llm_calls,
                call_lock,
                "reduce",
            )
            answer = response.content
        except _LLMCallLimitReached:
            state.stopping_reason = "max_llm_calls_reached"
            state.failures.append("reduce LLM skipped: max_llm_calls reached")
            answer = completed[0].answer if completed else "No relevant information found."
        except Exception as e:
            state.failures.append(f"reduce LLM failed: {e}")
            answer = "Failed to synthesize final answer."

        return self._build_search_result(
            query,
            answer,
            action_context,
            all_citations,
            {"drift_trace": self._build_trace(state)},
            graph,
        )

    def _build_search_result(
        self,
        query: str,
        answer: str,
        context: str,
        citations: list,
        metadata: dict[str, Any],
        graph: dict,
    ) -> SearchResult:
        token_usage = usage_snapshot(self.llm)
        if token_usage is not None:
            metadata["token_usage"] = token_usage
        return SearchResult(
            query=query,
            mode="drift",
            answer=answer,
            context=context,
            citations=citations,
            metadata=metadata,
            graph=graph,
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
        """Fall back to local-style retrieval when report embeddings missing."""
        logger.warning("DRIFT falling back to local-style retrieval: %s", reason)
        fallback_vector = query_vector
        if fallback_vector is None:
            fallback_vector = await self._embed_cached(query, embed_cache)
        retriever_result = await self._retriever.search(
            query_text=query,
            query_vector=fallback_vector,
            top_k=top_k,
            effective_search_ratio=effective_search_ratio,
            query_params=self._retrieval_params(query_params, fallback_vector),
            ranker=ranker,
            alpha=alpha,
        )

        entity_context = _format_entity_context(retriever_result, drift=True)
        graph = {}
        if include_graph_evidence:
            graph = await build_evidence(
                graph_name=self.graph_name,
                mode="drift",
                graph_store=self.graph_store,
                rows=[
                    item.content
                    for item in (retriever_result.items if retriever_result else [])
                    if isinstance(item.content, dict)
                ],
                provenance={"fallback_reason": reason},
            )
        chunk_ids = _source_chunk_ids_from_result(retriever_result)
        citations = []
        if chunk_ids:
            try:
                citations = await asyncio.to_thread(
                    resolve_chunk_citations,
                    self.graph_store,
                    self.graph_name,
                    chunk_ids,
                )
            except Exception:
                state.failures.append(
                    {"code": "citation_resolution_failed", "stage": "chunk"}
                )

        trace = self._build_trace(state)
        trace["fallback_reason"] = reason
        if not synthesize_response:
            metadata = {
                "synthesize_response": False,
                "response_synthesis_skipped": True,
                "drift_fallback_reason": reason,
                "drift_trace": trace,
            }
            return self._build_search_result(
                query, "", entity_context, citations, metadata, graph
            )

        prompt = FALLBACK_ANSWER_PROMPT.format(query=query, context=entity_context)
        try:
            response = await self._invoke_llm(
                prompt, state, self.config.max_llm_calls, call_lock, "fallback"
            )
            answer = response.content
        except Exception as error:
            state.failures.append(f"fallback LLM failed: {error}")
            answer = "Failed to generate answer."

        return self._build_search_result(
            query,
            answer,
            entity_context,
            citations,
            {"drift_fallback_reason": reason, "drift_trace": trace},
            graph,
        )

    async def _parse_json_strict(
        self,
        content: str,
        state: DriftQueryState,
        *,
        phase: str,
        max_llm_calls: int,
        call_lock: asyncio.Lock,
    ) -> dict:
        """Parse and validate a DRIFT response, with exactly one repair attempt."""
        try:
            return self._validate_drift_json(self._decode_json(content), phase)
        except (ValueError, TypeError, json.JSONDecodeError) as error:
            repair_prompt = REPAIR_PROMPT.format(
                errors=str(error),
                raw_content=content[:2000],
            )
            response = await self._invoke_llm(
                repair_prompt,
                state,
                max_llm_calls,
                call_lock,
                f"{phase}_repair",
            )
            try:
                repaired = self._decode_json(response.content)
                return self._validate_drift_json(repaired, phase)
            except (ValueError, TypeError, json.JSONDecodeError) as repaired_error:
                raise ValueError(
                    f"{phase} JSON remained invalid after one repair: {repaired_error}"
                ) from repaired_error

    async def _invoke_llm(
        self,
        prompt: str,
        state: DriftQueryState,
        max_llm_calls: int,
        call_lock: asyncio.Lock,
        phase: str,
    ):
        async with call_lock:
            if state.total_llm_calls >= max_llm_calls:
                raise _LLMCallLimitReached("max_llm_calls reached")
            state.total_llm_calls += 1
        with token_stage(f"drift.{phase}"):
            response = await self.llm.ainvoke(prompt)
        state.phase_tokens[phase] = state.phase_tokens.get(phase, 0) + self.counter.count(
            prompt + response.content
        )
        return response

    @staticmethod
    def _decode_json(content: str) -> dict:
        return decode_drift_json(content)

    @staticmethod
    def _validate_drift_json(data: dict, phase: str) -> dict:
        return validate_drift_json(data, phase, log=logger)

    @staticmethod
    def _extract_json_object(content: str) -> dict:
        return extract_json_object(content)

    @staticmethod
    def _normalize_question(question: str) -> str:
        return normalize_question(question)

    @staticmethod
    def _primer_report_identity(report: dict) -> tuple[str, int | None]:
        return primer_report_identity(report)

    @staticmethod
    def _primer_report_keys(reports: list[dict]) -> _PrimerReportKeys:
        return primer_report_keys(reports)

    @staticmethod
    def _resolve_primer_reports(
        reports: list[dict], keys: _PrimerReportKeys, report_ids: list[str]
    ) -> list[dict]:
        return resolve_primer_reports(reports, keys, report_ids)

    @staticmethod
    def _normalize_primer_report_text(
        data: dict, report_keys: _PrimerReportKeys | None
    ) -> None:
        normalize_primer_report_text(data, report_keys)

    @staticmethod
    def _primer_report_aliases(
        report_keys: _PrimerReportKeys, reports: list[dict] | None = None
    ) -> dict[str, tuple[str, int | None]]:
        return primer_report_aliases(report_keys, reports)

    @staticmethod
    def _replace_primer_report_aliases(
        text: str, aliases: dict[str, tuple[str, int | None]]
    ) -> str:
        return replace_primer_report_aliases(text, aliases)

    @staticmethod
    def _format_primer_reports(
        reports: list[dict], report_keys: _PrimerReportKeys | None = None
    ) -> str:
        return format_primer_reports(reports, report_keys)

    @staticmethod
    def _format_history(history: str) -> str:
        return format_history(history)

    @staticmethod
    def _extract_report_refs_from_state(
        state: DriftQueryState, selected_reports: list[dict] | None = None
    ) -> list[dict]:
        return extract_report_refs_from_state(state, selected_reports)

    @staticmethod
    def _build_trace(state: DriftQueryState) -> dict:
        return build_trace(state)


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
