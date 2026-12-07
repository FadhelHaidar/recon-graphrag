"""Vector embedding generation for source chunks.

Chunk vectors let local/DRIFT retrieval rank candidate source chunks by
similarity to the query instead of falling back to chunk-id order. Vectors are
stored L2-normalized, so ranking is a plain dot product and works identically on
Neo4j and Memgraph without a vector index or backend-specific function.
"""

from __future__ import annotations

import logging
import math

from recon_graphrag.embeddings._runner import run_node_embedding_loop
from recon_graphrag.embeddings.base import _DEFAULT_CONCURRENCY, BaseEmbedder
from recon_graphrag.entity_text import embedder_fingerprint
from recon_graphrag.graphdb.base import GraphStore

logger = logging.getLogger(__name__)


def _normalize(vector: list[float]) -> list[float]:
    """Scale to unit length so a dot product equals cosine similarity."""
    norm = math.sqrt(sum(float(value) * float(value) for value in vector))
    if norm == 0.0:
        return [0.0] * len(vector)
    return [float(value) / norm for value in vector]


class ChunkEmbedder:
    """Generate and store vector embeddings for source chunks."""

    def __init__(
        self,
        graph_store: GraphStore,
        embedder: BaseEmbedder,
        graph_name: str = "entity-graph",
        concurrency: int = _DEFAULT_CONCURRENCY,
    ):
        self.graph_store = graph_store
        self.embedder = embedder
        self.graph_name = graph_name
        self.concurrency = concurrency
        self.model_fingerprint = embedder_fingerprint(embedder)

    async def embed_chunks(self, batch_size: int = 500):
        """Generate embeddings for chunks whose stored vector is missing or stale.

        Chunk text can change: a replacement document keeps the chunk ID and
        writes new text. The writer clears the vector and records the expected
        text fingerprint, so a changed text becomes eligible again. The embedder
        also records the fingerprint of the text it embedded, and the store only
        accepts a vector whose fingerprint still matches the stored text.
        Embeds concurrently up to ``self.concurrency`` at a time, then
        batch-upserts all vectors at once.
        """
        fetch_excluding = getattr(
            self.graph_store, "_get_unembedded_chunks_excluding", None
        )

        def _fetch(limit: int, attempted: set[str | int]) -> list[dict]:
            if callable(fetch_excluding):
                return fetch_excluding(
                    graph_name=self.graph_name,
                    limit=limit,
                    model_fingerprint=self.model_fingerprint,
                    exclude_ids=list(attempted),
                )
            return self.graph_store.get_unembedded_chunks(
                graph_name=self.graph_name,
                limit=limit,
                model_fingerprint=self.model_fingerprint,
            )

        def _log_failure(chunk: dict, error: Exception) -> None:
            logger.warning(
                "error embedding chunk id=%s type=%s",
                chunk.get("chunk_id", chunk["id"]),
                type(error).__name__,
            )
            logger.debug(
                "error embedding chunk id=%s: %s",
                chunk.get("chunk_id", chunk["id"]),
                error,
            )

        await run_node_embedding_loop(
            graph_store=self.graph_store,
            embedder=self.embedder,
            model_fingerprint=self.model_fingerprint,
            concurrency=self.concurrency,
            batch_size=batch_size,
            desc="Embedding chunks",
            item_label="chunks",
            logger=logger,
            fetch_batch=_fetch,
            build_text=lambda chunk: chunk["text"],
            log_failure=_log_failure,
            transform_vector=_normalize,
            summary_mode="total",
        )
