"""Shared internal helpers across Local, Global, DRIFT, and mixed-context retrieval."""

from __future__ import annotations

import json
import re
from typing import Any

from recon_graphrag.embeddings.base import BaseEmbedder
from recon_graphrag.graphdb.base import GraphStore
from recon_graphrag.retrieval.hybrid import HybridEntityRetriever
from recon_graphrag.utils.tokens import TokenCounter

ALLOWED_REFERENCE_TYPES = frozenset({"entity", "relationship", "claim"})


def build_retrieval_params(
    top_k_relationships: int,
    top_k_sources: int,
    query_params: dict | None,
    query_vector: list[float] | None = None,
) -> dict[str, Any]:
    """Build Cypher expansion parameters with caller overrides."""
    params: dict[str, Any] = {"rel_limit": top_k_relationships, "source_limit": top_k_sources}
    if query_vector:
        params["query_vector"] = query_vector
    params.update(query_params or {})
    return params


def build_hybrid_retriever(
    graph_store: GraphStore,
    embedder: BaseEmbedder,
    *,
    vector_index_name: str,
    fulltext_index_name: str,
    retrieval_query: str | None,
    graph_name: str,
    context_mode: str,
) -> HybridEntityRetriever:
    """Create a configured HybridEntityRetriever for local or DRIFT context."""
    return HybridEntityRetriever(
        graph_store=graph_store,
        embedder=embedder,
        vector_index_name=vector_index_name,
        fulltext_index_name=fulltext_index_name,
        retrieval_query=retrieval_query,
        graph_name=graph_name,
        context_mode=context_mode,
    )


def extract_entity_matches(retriever_result: Any) -> tuple[list[dict], list[dict]]:
    """Extract ranked entity matches and raw context rows from a retrieval result."""
    entity_matches: list[dict] = []
    entity_context_rows: list[dict] = []
    for item in retriever_result.items if retriever_result else ():
        content = item.content
        if not isinstance(content, dict):
            continue
        entity_context_rows.append(content)
        entity_id = content.get("entity_id") or content.get("title", "")
        entity_matches.append({"id": entity_id, "score": content.get("score", 0.0)})
    return entity_matches, entity_context_rows


def extract_json_object(content: str, *, raise_on_missing: bool = False) -> dict:
    """Extract the first JSON object from a response containing surrounding prose."""
    decoder = json.JSONDecoder()
    for match in re.finditer(r"\{", content):
        try:
            data, _ = decoder.raw_decode(content[match.start() :])
        except json.JSONDecodeError:
            continue
        if isinstance(data, dict):
            return data
    if raise_on_missing:
        raise ValueError("Map response did not contain a JSON object")
    return {}


def filter_typed_references(raw_refs: Any) -> list[dict]:
    """Keep reference dicts with non-empty target IDs and allowed target types."""
    if not isinstance(raw_refs, list):
        return []
    refs: list[dict] = []
    for ref in raw_refs:
        if not isinstance(ref, dict):
            continue
        target_id = str(ref.get("target_id", "")).strip()
        target_type = str(ref.get("target_type", "")).strip()
        if target_id and target_type in ALLOWED_REFERENCE_TYPES:
            refs.append({"target_id": target_id, "target_type": target_type})
    return refs


def extract_report_json_refs(report_json: str | None) -> list[dict]:
    """Extract typed references from structured report JSON."""
    if not report_json:
        return []
    try:
        data = json.loads(report_json)
    except json.JSONDecodeError as exc:
        raise ValueError(f"report JSON is not valid: {exc}") from exc
    if not isinstance(data, dict):
        raise ValueError("report JSON is not an object")
    findings = data.get("findings", [])
    if not isinstance(findings, list):
        return []
    refs: list[dict] = []
    for finding in findings:
        if isinstance(finding, dict):
            refs.extend(filter_typed_references(finding.get("references", [])))
    return refs


def extract_report_text_refs(report_text: str) -> list[dict]:
    """Parse typed references from ``[refs: ...]`` blocks in rendered report text."""
    refs: list[dict] = []
    if not report_text:
        return refs
    for match in re.finditer(r"\[refs:\s*([^\]]+)\]", report_text):
        for entry in match.group(1).split(","):
            entry = entry.strip()
            if ":" not in entry:
                continue
            target_type, target_id = entry.split(":", 1)
            target_type, target_id = target_type.strip(), target_id.strip()
            if target_id and target_type in ALLOWED_REFERENCE_TYPES:
                refs.append({"target_id": target_id, "target_type": target_type})
    return refs


class _CachedTokenCounter:
    """Memoize token counts within one context-building pass."""

    def __init__(self, counter: TokenCounter) -> None:
        self._counter = counter
        self._counts: dict[str, int] = {}

    def count(self, text: str) -> int:
        cached = self._counts.get(text)
        if cached is not None:
            return cached
        value = self._counter.count(text)
        self._counts[text] = value
        return value

    def truncate(self, text: str, max_tokens: int) -> str:
        return self._counter.truncate(text, max_tokens)
