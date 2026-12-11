"""Primer and local-fallback phase implementations for DriftSearchRetriever."""

from __future__ import annotations

import asyncio
import logging
import random as _random
import time
import zlib
from typing import TYPE_CHECKING

from recon_graphrag.models.types import SearchResult
from recon_graphrag.retrieval._drift_helpers import (
    DRIFT_PRIMER_RESPONSE_FORMAT,
    FALLBACK_ANSWER_PROMPT,
    HYDE_PROMPT,
    PRIMER_PROMPT,
    _PrimerReportKeys,
    build_trace,
    format_history,
    format_primer_reports,
    normalize_primer_report_text,
    primer_report_identity,
    primer_report_keys,
    resolve_primer_reports,
)
from recon_graphrag.retrieval.drift_types import DriftAction, DriftQueryState, DriftSearchConfig
from recon_graphrag.retrieval.graph_evidence import build_evidence
from recon_graphrag.retrieval.hybrid import HybridRanker

if TYPE_CHECKING:
    from recon_graphrag.retrieval.search_drift import DriftSearchRetriever

logger = logging.getLogger(__name__)


_SAMPLE_EMBEDDED_REPORTS_QUERY = """
MATCH (c:Community {graph_name: $graph_name})
WHERE ($level IS NULL OR c.level = $level)
  AND c.report_embedding IS NOT NULL
  AND coalesce(c.report_status, 'success') <> 'failed'
  AND c.report_text <> ''
RETURN c.id AS id, c.level AS level, c.report_text AS report_text
ORDER BY c.id
LIMIT 5
"""


def _sample_embedded_reports(retriever: DriftSearchRetriever, resolved_level: int | None) -> list[dict]:
    return retriever.graph_store.execute_query(
        _SAMPLE_EMBEDDED_REPORTS_QUERY,
        {"graph_name": retriever.graph_name, "level": resolved_level},
    )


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
    """Search community reports (via single-search HyDE when enabled) and parse primer JSON."""
    if resolved_level is None and not unrestricted:
        return {"fallback": True, "fallback_reason": "no_community_level", "query_vector": query_vector}

    search_vector: list[float] | None = None
    reports: list[dict] = []

    if config.use_hyde:
        phase_start = time.monotonic()
        try:
            samples = await asyncio.to_thread(_sample_embedded_reports, retriever, resolved_level)
        except Exception as error:
            state.failures.append(f"report sample query failed: {error}")
            samples = []

        if samples:
            rng = _random.Random(zlib.crc32(query.encode("utf-8")))
            template_text = rng.choice(samples).get("report_text", "")
            hyde_prompt = HYDE_PROMPT.format(query=query, template_report=template_text)
            try:
                hypothetical = (
                    await retriever._invoke_llm(hyde_prompt, state, config.max_llm_calls, call_lock, "hyde")
                ).content
                search_vector = await retriever._embed_cached(hypothetical, embed_cache)
            except Exception as error:
                state.failures.append(f"HyDE failed: {error}")
                search_vector = None
        logger.debug("drift phase=hyde ms=%d", int((time.monotonic() - phase_start) * 1000))

    if search_vector is None:
        if query_vector is None:
            phase_start = time.monotonic()
            try:
                query_vector = await retriever._embed_cached(query, embed_cache)
            except Exception as error:
                state.failures.append(f"query embedding failed: {error}")
                return {"fallback": True, "fallback_reason": "query_embedding_failed"}
            logger.debug("drift phase=embed ms=%d", int((time.monotonic() - phase_start) * 1000))
        search_vector = query_vector

    try:
        reports = await asyncio.to_thread(
            retriever.graph_store.vector_search_community_reports,
            query_vector=search_vector,
            graph_name=retriever.graph_name,
            top_k=primer_top_k,
            level=resolved_level,
        )
    except Exception as error:
        state.failures.append(f"report vector search failed: {error}")
        return {"fallback": True, "fallback_reason": "missing_report_embeddings", "query_vector": query_vector}

    if not reports:
        return {"fallback": True, "fallback_reason": "no_report_results", "query_vector": query_vector}

    state.primer_reports = reports
    report_keys = primer_report_keys(reports) if unrestricted else None
    selected_reports = None

    if config.primer_folds > 1:
        data, selected_reports = await retriever._primer_with_folds(
            query, reports, state, config, conversation_history, call_lock, report_keys
        )
    else:
        prompt = PRIMER_PROMPT.format(
            query=query,
            report_context=format_primer_reports(reports, report_keys),
            conversation_history=format_history(conversation_history),
        )
        try:
            response = await retriever._invoke_llm(
                prompt,
                state,
                config.max_llm_calls,
                call_lock,
                "primer",
                response_format=DRIFT_PRIMER_RESPONSE_FORMAT,
            )
            data = await retriever._parse_json_strict(
                response.content,
                state,
                phase="primer",
                max_llm_calls=config.max_llm_calls,
                call_lock=call_lock,
                response_format=DRIFT_PRIMER_RESPONSE_FORMAT,
            )
        except Exception as error:
            state.failures.append(f"primer LLM failed: {error}")
            return {"fallback": True, "fallback_reason": "primer_llm_failed", "query_vector": query_vector}
        if report_keys is not None:
            selected_reports = resolve_primer_reports(reports, report_keys, data["report_ids"])

    normalize_primer_report_text(data, report_keys)
    state.actions.append(
        DriftAction(
            id="primer",
            parent_id=None,
            depth=0,
            query=query,
            answer=data.get("answer", ""),
            score=float(data.get("score", 0)),
            status="completed",
            context=format_primer_reports(reports),
            follow_ups=data.get("follow_ups", []),
            references=data.get("references", []),
            report_ids=(
                data.get("report_ids", [])
                if selected_reports is None
                else [primer_report_identity(report)[0] for report in selected_reports]
            ),
        )
    )
    return {"fallback": False, "query_vector": query_vector, "selected_reports": selected_reports}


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
    """Generate a hypothetical report, re-embed it, and re-search community reports."""
    del query_vector
    rng = _random.Random(zlib.crc32(query.encode("utf-8")))
    template_text = rng.choice(reports).get("report_text", "")
    hyde_prompt = HYDE_PROMPT.format(query=query, template_report=template_text)
    try:
        hypothetical = (await retriever._invoke_llm(hyde_prompt, state, config.max_llm_calls, call_lock, "hyde")).content
    except Exception as error:
        state.failures.append(f"HyDE LLM failed: {error}")
        return reports

    try:
        hyde_vector = await retriever._embed_cached(hypothetical, embed_cache)
    except Exception as error:
        state.failures.append(f"HyDE embedding failed: {error}")
        return reports

    try:
        reranked = await asyncio.to_thread(
            retriever.graph_store.vector_search_community_reports,
            query_vector=hyde_vector,
            graph_name=retriever.graph_name,
            top_k=primer_top_k,
            level=resolved_level,
        )
    except Exception as error:
        state.failures.append(f"HyDE re-search failed: {error}")
        return reports
    return reranked or reports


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
    """Run primer folds concurrently and combine answers, follow-ups, and selected reports."""
    folds = retriever._split_into_folds(reports, config.primer_folds)

    async def _process_fold(fold_reports: list[dict]) -> dict | None:
        prompt = PRIMER_PROMPT.format(
            query=query,
            report_context=format_primer_reports(fold_reports, report_keys),
            conversation_history=format_history(conversation_history),
        )
        try:
            response = await retriever._invoke_llm(
                prompt,
                state,
                config.max_llm_calls,
                call_lock,
                "primer_fold",
                response_format=DRIFT_PRIMER_RESPONSE_FORMAT,
            )
            return await retriever._parse_json_strict(
                response.content,
                state,
                phase="primer",
                max_llm_calls=config.max_llm_calls,
                call_lock=call_lock,
                response_format=DRIFT_PRIMER_RESPONSE_FORMAT,
            )
        except Exception as error:
            state.failures.append(f"primer fold LLM failed: {error}")
            return None

    results = await asyncio.gather(*[_process_fold(f) for f in folds])
    valid_folds: list[dict] = []
    all_follow_ups: list[str] = []
    all_report_ids: list[str] = []
    all_references: list[dict] = []
    explicit_reports: list[dict] = []
    seen_reports: list[dict] = []

    for data, fold_reports in zip(results, folds, strict=True):
        if data is None:
            continue
        valid_folds.append(data)
        all_follow_ups.extend(data.get("follow_ups", []))
        report_ids = data.get("report_ids", [])
        all_report_ids.extend(report_ids)
        all_references.extend(data.get("references", []))
        if report_keys is not None:
            if report_ids:
                explicit_reports.extend(resolve_primer_reports(fold_reports, report_keys, report_ids))
            else:
                seen_reports.extend(fold_reports)

    selected_reports = None
    if report_keys is not None:
        selected_reports = list({
            primer_report_identity(report): report
            for report in (explicit_reports if all_report_ids else seen_reports)
        }.values())

    if not valid_folds:
        return {
            "answer": "No relevant information found.",
            "score": 0,
            "follow_ups": [],
            "report_ids": [],
            "references": [],
        }, selected_reports

    best_score = max(float(item.get("score", 0)) for item in valid_folds)
    positive_answers = [
        item["answer"].strip()
        for item in sorted(valid_folds, key=lambda d: -float(d.get("score", 0)))
        if float(item.get("score", 0)) > 0 and isinstance(item.get("answer"), str) and item["answer"].strip()
    ]
    if not positive_answers:
        positive_answers = [
            item["answer"].strip()
            for item in sorted(valid_folds, key=lambda d: -float(d.get("score", 0)))
            if isinstance(item.get("answer"), str) and item["answer"].strip()
        ]
    combined_answer = "\n\n".join(dict.fromkeys(positive_answers)) or "No relevant information found."
    return {
        "answer": combined_answer,
        "score": best_score,
        "follow_ups": list(dict.fromkeys(all_follow_ups)),
        "report_ids": list(dict.fromkeys(all_report_ids)),
        "references": all_references,
    }, selected_reports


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
    """Fall back to local entity retrieval and mixed context when community reports are missing."""
    logger.warning("DRIFT falling back to local-style retrieval: %s", reason)
    fallback_vector = query_vector if query_vector is not None else await retriever._embed_cached(query, embed_cache)
    retriever_result = await retriever._retriever.search(
        query_text=query,
        query_vector=fallback_vector,
        top_k=top_k,
        effective_search_ratio=effective_search_ratio,
        query_params=retriever._retrieval_params(query_params, fallback_vector),
        ranker=ranker,
        alpha=alpha,
    )

    mixed = await asyncio.to_thread(
        retriever._build_action_mixed_context, retriever_result, community_level=None
    )
    state.failures.extend(mixed.citation_warnings)
    entity_context = mixed.context
    citations = mixed.citations
    graph = (
        await build_evidence(
            graph_name=retriever.graph_name,
            mode="drift",
            graph_store=retriever.graph_store,
            entities=mixed.included_entities,
            relationships=mixed.included_relationships,
            provenance={"fallback_reason": reason},
        )
        if include_graph_evidence
        else {}
    )

    trace = build_trace(state)
    trace["fallback_reason"] = reason
    if not synthesize_response:
        return retriever._build_search_result(
            query,
            "",
            entity_context,
            citations,
            {
                "synthesize_response": False,
                "response_synthesis_skipped": True,
                "drift_fallback_reason": reason,
                "drift_trace": trace,
            },
            graph,
        )

    prompt = FALLBACK_ANSWER_PROMPT.format(query=query, context=entity_context)
    try:
        answer = (await retriever._invoke_llm(prompt, state, retriever.config.max_llm_calls, call_lock, "fallback")).content
    except Exception as error:
        state.failures.append(f"fallback LLM failed: {error}")
        answer = "Failed to generate answer."

    return retriever._build_search_result(
        query, answer, entity_context, citations, {"drift_fallback_reason": reason, "drift_trace": trace}, graph
    )
