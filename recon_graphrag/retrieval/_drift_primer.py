"""Primer and fallback phase implementations for DriftSearchRetriever."""

from __future__ import annotations

import asyncio
import logging
import random as _random
import time
import zlib
from typing import TYPE_CHECKING

from recon_graphrag.models.types import SearchResult
from recon_graphrag.retrieval._drift_helpers import _PrimerReportKeys
from recon_graphrag.retrieval._drift_prompts import (
    FALLBACK_ANSWER_PROMPT,
    HYDE_PROMPT,
    PRIMER_PROMPT,
)
from recon_graphrag.retrieval.citations import resolve_chunk_citations
from recon_graphrag.retrieval.drift_types import (
    DriftAction,
    DriftQueryState,
    DriftSearchConfig,
)
from recon_graphrag.retrieval.graph_evidence import build_evidence
from recon_graphrag.retrieval.hybrid import HybridRanker
from recon_graphrag.retrieval.search_local import (
    _format_entity_context,
    _source_chunk_ids_from_result,
)

if TYPE_CHECKING:
    from recon_graphrag.retrieval.search_drift import DriftSearchRetriever

logger = logging.getLogger(__name__)


async def run_primer_phase(
    retriever: DriftSearchRetriever,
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
    """Embed query, search community reports, and parse primer JSON."""
    if query_vector is None:
        phase_start = time.monotonic()
        try:
            query_vector = await retriever._embed_cached(query, embed_cache)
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
            retriever.graph_store.vector_search_community_reports,
            query_vector=query_vector,
            graph_name=retriever.graph_name,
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
        reports = await retriever._hyde_rerank(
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
    report_keys = retriever._primer_report_keys(reports) if unrestricted else None
    selected_reports = None

    if config.primer_folds > 1:
        data, selected_reports = await retriever._primer_with_folds(
            query, reports, state, config, conversation_history, call_lock, report_keys
        )
    else:
        report_context = retriever._format_primer_reports(reports, report_keys)
        prompt = PRIMER_PROMPT.format(
            query=query,
            report_context=report_context,
            conversation_history=retriever._format_history(conversation_history),
        )
        try:
            response = await retriever._invoke_llm(
                prompt, state, config.max_llm_calls, call_lock, "primer"
            )
            data = await retriever._parse_json_strict(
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
            selected_reports = retriever._resolve_primer_reports(
                reports, report_keys, data["report_ids"]
            )

    retriever._normalize_primer_report_text(data, report_keys)

    primer_action = DriftAction(
        id="primer",
        parent_id=None,
        depth=0,
        query=query,
        answer=data.get("answer", ""),
        score=float(data.get("score", 0)),
        status="completed",
        context=retriever._format_primer_reports(reports),
        follow_ups=data.get("follow_ups", []),
        references=data.get("references", []),
        report_ids=(
            data.get("report_ids", [])
            if selected_reports is None
            else [retriever._primer_report_identity(report)[0] for report in selected_reports]
        ),
    )
    state.actions.append(primer_action)

    return {
        "fallback": False,
        "query_vector": query_vector,
        "selected_reports": selected_reports,
    }


async def hyde_rerank(
    retriever: DriftSearchRetriever,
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
    """Generate a hypothetical answer, re-embed it, and re-search reports."""
    del query_vector
    # crc32 keeps template selection deterministic across processes.
    rng = _random.Random(zlib.crc32(query.encode("utf-8")))
    template = rng.choice(reports)
    template_text = template.get("report_text", "")

    hyde_prompt = HYDE_PROMPT.format(query=query, template_report=template_text)
    try:
        response = await retriever._invoke_llm(
            hyde_prompt, state, config.max_llm_calls, call_lock, "hyde"
        )
        hypothetical = response.content
    except Exception as e:
        state.failures.append(f"HyDE LLM failed: {e}")
        return reports

    try:
        hyde_vector = await retriever._embed_cached(hypothetical, embed_cache)
    except Exception as e:
        state.failures.append(f"HyDE embedding failed: {e}")
        return reports

    try:
        reranked = await asyncio.to_thread(
            retriever.graph_store.vector_search_community_reports,
            query_vector=hyde_vector,
            graph_name=retriever.graph_name,
            top_k=primer_top_k,
            level=resolved_level,
        )
    except Exception as e:
        state.failures.append(f"HyDE re-search failed: {e}")
        return reports

    return reranked if reranked else reports


async def primer_with_folds(
    retriever: DriftSearchRetriever,
    query: str,
    reports: list[dict],
    state: DriftQueryState,
    config: DriftSearchConfig,
    conversation_history: str,
    call_lock: asyncio.Lock,
    report_keys: _PrimerReportKeys | None,
) -> tuple[dict, list[dict] | None]:
    """Run primer folds in parallel and combine follow-ups and report selections."""
    folds = retriever._split_into_folds(reports, config.primer_folds)

    async def _process_fold(fold_reports: list[dict]) -> dict | None:
        report_context = retriever._format_primer_reports(fold_reports, report_keys)
        prompt = PRIMER_PROMPT.format(
            query=query,
            report_context=report_context,
            conversation_history=retriever._format_history(conversation_history),
        )
        try:
            response = await retriever._invoke_llm(
                prompt, state, config.max_llm_calls, call_lock, "primer_fold"
            )
            return await retriever._parse_json_strict(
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
                    retriever._resolve_primer_reports(
                        fold_reports, report_keys, report_ids
                    )
                )
            else:
                seen_reports.extend(fold_reports)

    selected_reports = None
    if report_keys is not None:
        # Restrict selections to rows from the originating fold.
        selected_reports = list(
            {
                retriever._primer_report_identity(report): report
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


async def run_fallback_search(
    retriever: DriftSearchRetriever,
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
    """Fall back to local entity retrieval when community reports are absent."""
    logger.warning("DRIFT falling back to local-style retrieval: %s", reason)
    fallback_vector = query_vector
    if fallback_vector is None:
        fallback_vector = await retriever._embed_cached(query, embed_cache)
    retriever_result = await retriever._retriever.search(
        query_text=query,
        query_vector=fallback_vector,
        top_k=top_k,
        effective_search_ratio=effective_search_ratio,
        query_params=retriever._retrieval_params(query_params, fallback_vector),
        ranker=ranker,
        alpha=alpha,
    )

    entity_context = _format_entity_context(retriever_result, drift=True)
    graph = {}
    if include_graph_evidence:
        graph = await build_evidence(
            graph_name=retriever.graph_name,
            mode="drift",
            graph_store=retriever.graph_store,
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
                retriever.graph_store,
                retriever.graph_name,
                chunk_ids,
            )
        except Exception:
            state.failures.append(
                {"code": "citation_resolution_failed", "stage": "chunk"}
            )

    trace = retriever._build_trace(state)
    trace["fallback_reason"] = reason
    if not synthesize_response:
        metadata = {
            "synthesize_response": False,
            "response_synthesis_skipped": True,
            "drift_fallback_reason": reason,
            "drift_trace": trace,
        }
        return retriever._build_search_result(
            query, "", entity_context, citations, metadata, graph
        )

    prompt = FALLBACK_ANSWER_PROMPT.format(query=query, context=entity_context)
    try:
        response = await retriever._invoke_llm(
            prompt, state, retriever.config.max_llm_calls, call_lock, "fallback"
        )
        answer = response.content
    except Exception as error:
        state.failures.append(f"fallback LLM failed: {error}")
        answer = "Failed to generate answer."

    return retriever._build_search_result(
        query,
        answer,
        entity_context,
        citations,
        {"drift_fallback_reason": reason, "drift_trace": trace},
        graph,
    )
