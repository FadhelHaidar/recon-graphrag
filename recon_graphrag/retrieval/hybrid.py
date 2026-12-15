"""Internal hybrid vector + fulltext entity retrieval for local and DRIFT search."""

from __future__ import annotations

import asyncio
from dataclasses import dataclass
from typing import Literal

from recon_graphrag.embeddings.base import BaseEmbedder
from recon_graphrag.graphdb.base import GraphStore

HybridRanker = Literal["naive", "linear"]


@dataclass
class RetrievalItem:
    """One retrieved context payload."""

    content: dict


@dataclass
class RetrievalResult:
    """Typed result returned by hybrid entity retrieval."""

    items: list[RetrievalItem]
    metadata: dict | None = None


class HybridEntityRetriever:
    """Hybrid vector + fulltext entity search with neo4j-graphrag-compatible ranking."""

    def __init__(
        self,
        graph_store: GraphStore,
        embedder: BaseEmbedder,
        retrieval_query: str | None,
        vector_index_name: str,
        fulltext_index_name: str,
        graph_name: str = "entity-graph",
        context_mode: str = "local",
    ):
        self.graph_store = graph_store
        self.embedder = embedder
        self.retrieval_query = retrieval_query
        self.vector_index_name = vector_index_name
        self.fulltext_index_name = fulltext_index_name
        self.graph_name = graph_name
        self.context_mode = context_mode

    async def search(
        self,
        query_text: str,
        query_vector: list[float] | None = None,
        top_k: int = 10,
        effective_search_ratio: int = 1,
        query_params: dict | None = None,
        ranker: HybridRanker | str = "naive",
        alpha: float | None = None,
    ) -> RetrievalResult:
        ranker = validate_hybrid_ranker(ranker, alpha)
        validate_positive_int("top_k", top_k)
        validate_positive_int("effective_search_ratio", effective_search_ratio)

        if query_vector is None:
            query_vector = await self.embedder.async_embed_query(query_text)

        candidate_k = top_k * effective_search_ratio
        filters = {"graph_name": self.graph_name}
        vector_rows, keyword_rows = await asyncio.gather(
            asyncio.to_thread(
                self.graph_store.vector_search,
                self.vector_index_name, query_vector, candidate_k, label="__Entity__", filters=filters,
            ),
            asyncio.to_thread(
                self.graph_store.keyword_search,
                self.fulltext_index_name, query_text, candidate_k, label="__Entity__", filters=filters,
            ),
        )
        matches = merge_hybrid_scores(vector_rows, keyword_rows, top_k, ranker=ranker, alpha=alpha)
        if not matches:
            return RetrievalResult(items=[], metadata={"query_vector": query_vector})

        context_rows = await asyncio.to_thread(self._fetch_context, matches, query_params=query_params)
        return RetrievalResult(
            items=[RetrievalItem(content=row) for row in context_rows],
            metadata={"query_vector": query_vector},
        )

    def _fetch_context(self, matches: list[dict], query_params: dict | None = None) -> list[dict]:
        return self.graph_store.fetch_entity_context(
            matches=matches,
            retrieval_query=self.retrieval_query,
            query_params=query_params,
            mode=self.context_mode,
            graph_name=self.graph_name,
        )


def merge_hybrid_scores(
    vector_rows: list[dict],
    keyword_rows: list[dict],
    top_k: int,
    ranker: HybridRanker | str = "naive",
    alpha: float | None = None,
) -> list[dict]:
    """Merge normalized vector and keyword scores with ``naive`` or ``linear`` ranking."""
    ranker = validate_hybrid_ranker(ranker, alpha)
    validate_positive_int("top_k", top_k)

    vector_scores = _normalized_scores(vector_rows)
    keyword_scores = _normalized_scores(keyword_rows)
    scores: dict[str, float] = {}
    for entity_id in set(vector_scores) | set(keyword_scores):
        vs, ks = vector_scores.get(entity_id, 0.0), keyword_scores.get(entity_id, 0.0)
        scores[entity_id] = ((alpha or 0.0) * vs + (1 - (alpha or 0.0)) * ks) if ranker == "linear" else max(vs, ks)

    ranked = sorted(scores.items(), key=lambda item: (-item[1], item[0]))
    return [{"id": entity_id, "score": score} for entity_id, score in ranked[:top_k]]


def _normalized_scores(rows: list[dict]) -> dict[str, float]:
    values: dict[str, float] = {}
    for row in rows:
        if (entity_id := row.get("id")) is not None:
            eid = str(entity_id)
            values[eid] = max(values.get(eid, 0.0), float(row.get("score", 0.0)))
    max_score = max(values.values(), default=0.0)
    return {eid: (score / max_score if max_score > 0.0 else 0.0) for eid, score in values.items()}


def validate_hybrid_ranker(ranker: HybridRanker | str, alpha: float | None) -> HybridRanker:
    normalized = str(ranker).lower()
    if normalized not in {"naive", "linear"}:
        raise ValueError("Invalid ranker value. Allowed values are: naive, linear.")
    if normalized == "linear":
        if alpha is None:
            raise ValueError("alpha must be provided when using the linear ranker")
        if not 0.0 <= alpha <= 1.0:
            raise ValueError("alpha must be between 0 and 1")
    return normalized  # type: ignore[return-value]


def validate_positive_int(name: str, value: int) -> None:
    if not isinstance(value, int) or value < 1:
        raise ValueError(f"{name} must be a positive integer")
