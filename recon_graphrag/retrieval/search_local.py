"""Local search: entity-centric subgraph retrieval with mixed-context packing."""

from __future__ import annotations

import asyncio
import logging
import time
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
from recon_graphrag.retrieval.community_levels import CommunityLevelSelector
from recon_graphrag.retrieval.graph_evidence import build_evidence
from recon_graphrag.retrieval.hybrid import HybridEntityRetriever, HybridRanker
from recon_graphrag.retrieval.mixed_context import MixedContextBuilder, MixedContextResult

logger = logging.getLogger(__name__)

DEFAULT_ANSWER_PROMPT = """Based on the findings below, answer the query.

Query: {query}

Findings and connections:
{context}

Provide a detailed, specific answer based on the findings above.
If the context doesn't contain enough information, say so.
Cite specific entities and findings when possible.

Answer:"""


class LocalSearchRetriever:
    """Find matching entities, pack mixed subgraph context, and generate an answer."""

    def __init__(
        self,
        graph_store: GraphStore,
        llm: BaseLLM,
        embedder: BaseEmbedder,
        retrieval_query: str | None = None,
        answer_prompt: str | None = None,
        vector_index_name: str = "entity-embeddings",
        fulltext_index_name: str = "entity-names",
        graph_name: str = "entity-graph",
        top_k_relationships: int = 10,
        top_k_sources: int = 3,
        track_token_usage: bool = True,
    ):
        self.graph_store = graph_store
        self.llm = track_usage(llm) if track_token_usage else llm
        self.embedder = embedder
        self.retrieval_query = retrieval_query
        self.answer_prompt = answer_prompt or DEFAULT_ANSWER_PROMPT
        self.vector_index_name = vector_index_name
        self.fulltext_index_name = fulltext_index_name
        self.graph_name = graph_name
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
            context_mode="local",
        )

    async def search(
        self,
        query: str,
        top_k: int = 10,
        query_vector: list[float] | None = None,
        effective_search_ratio: int = 1,
        query_params: dict | None = None,
        ranker: HybridRanker | str = "naive",
        alpha: float | None = None,
        synthesize_citation_metadata: bool = False,
        synthesis_metadata_keys: list[str] | None = None,
        synthesize_response: bool = True,
        community_level: CommunityLevelSelector = "coarsest",
        token_budget: int = 12000,
        include_graph_evidence: bool = False,
    ) -> SearchResult:
        """Run local search: embed query, hybrid entity search, mixed context, optional LLM answer."""
        with run_scope():
            start = time.monotonic()
            if query_vector is None:
                phase_start = time.monotonic()
                query_vector = await self.embedder.async_embed_query(query)
                logger.debug("local phase=embed ms=%d", int((time.monotonic() - phase_start) * 1000))

            phase_start = time.monotonic()
            retriever_result = await self._retriever.search(
                query_text=query,
                query_vector=query_vector,
                top_k=top_k,
                effective_search_ratio=effective_search_ratio,
                query_params=self._retrieval_params(query_params, query_vector),
                ranker=ranker,
                alpha=alpha,
            )
            logger.debug(
                "local phase=retrieve ms=%d items=%d",
                int((time.monotonic() - phase_start) * 1000),
                len(retriever_result.items) if retriever_result else 0,
            )

            if self._mixed_context_builder is None:
                self._mixed_context_builder = MixedContextBuilder(
                    graph_store=self.graph_store, embedder=self.embedder, graph_name=self.graph_name
                )
            entity_matches, entity_context_rows = extract_entity_matches(retriever_result)

            phase_start = time.monotonic()
            mixed = await asyncio.to_thread(
                self._mixed_context_builder.build_context,
                entity_matches=entity_matches,
                entity_context_rows=entity_context_rows,
                token_budget=token_budget,
                community_level=community_level,
                synthesize_citation_metadata=synthesize_citation_metadata,
                synthesis_metadata_keys=synthesis_metadata_keys,
            )
            logger.debug(
                "local phase=mixed_context ms=%d citations=%d tokens=%d total_ms=%d",
                int((time.monotonic() - phase_start) * 1000),
                len(mixed.citations),
                mixed.used_tokens,
                int((time.monotonic() - start) * 1000),
            )

            graph = await self._graph_evidence(mixed) if include_graph_evidence else {}

            answer = ""
            if synthesize_response:
                phase_start = time.monotonic()
                answer = await self._generate_answer(query, mixed.context)
                logger.debug("local phase=answer ms=%d", int((time.monotonic() - phase_start) * 1000))

            metadata: dict[str, Any] = {
                "mixed_context": True,
                "used_tokens": mixed.used_tokens,
                "max_tokens": mixed.max_tokens,
            }
            if not synthesize_response:
                metadata["synthesize_response"] = False
                metadata["response_synthesis_skipped"] = True
            if mixed.citation_warnings:
                metadata["citation_warnings"] = mixed.citation_warnings
            token_usage = usage_snapshot(self.llm)
            if token_usage is not None:
                metadata["token_usage"] = token_usage

            return SearchResult(
                query=query,
                mode="local",
                answer=answer,
                context=mixed.context,
                citations=mixed.citations,
                metadata=metadata,
                graph=graph,
            )

    async def _graph_evidence(self, mixed: MixedContextResult) -> dict:
        return await build_evidence(
            graph_name=self.graph_name,
            mode="local",
            graph_store=self.graph_store,
            entities=mixed.included_entities,
            relationships=mixed.included_relationships,
            reports=[{"community_id": c.community_id, "level": c.level} for c in mixed.included_community_reports],
        )

    async def _generate_answer(self, query: str, context: str) -> str:
        prompt = self.answer_prompt.format(query=query, context=context)
        with token_stage("retrieval.local"):
            response = await self.llm.ainvoke(prompt)
        return response.content
