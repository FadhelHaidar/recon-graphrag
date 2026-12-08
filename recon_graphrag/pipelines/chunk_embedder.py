"""Vector embedding generation for source chunks."""

from __future__ import annotations

import logging
import math

from recon_graphrag.embeddings.base import _DEFAULT_CONCURRENCY, BaseEmbedder
from recon_graphrag.graphdb.base import VectorStore
from recon_graphrag.models.text import embedder_fingerprint
from recon_graphrag.pipelines._embedding_runner import run_node_embedding_loop

logger = logging.getLogger(__name__)


def _normalize(vector: list[float]) -> list[float]:
    """Scale to unit length so dot product equals cosine similarity."""
    norm = math.sqrt(sum(float(v) * float(v) for v in vector))
    return [0.0] * len(vector) if norm == 0.0 else [float(v) / norm for v in vector]


class ChunkEmbedder:
    """Generate and store L2-normalized vector embeddings for source chunks."""

    def __init__(
        self,
        graph_store: VectorStore,
        embedder: BaseEmbedder,
        graph_name: str = "entity-graph",
        concurrency: int = _DEFAULT_CONCURRENCY,
    ):
        self.graph_store = graph_store
        self.embedder = embedder
        self.graph_name = graph_name
        self.concurrency = concurrency
        self.model_fingerprint = embedder_fingerprint(embedder)

    async def embed_chunks(self, batch_size: int = 500) -> None:
        """Generate embeddings for chunks whose stored vector is missing or stale."""

        def _fetch(limit: int, attempted: set[str | int]) -> list[dict]:
            return self.graph_store.get_unembedded_chunks(
                graph_name=self.graph_name, limit=limit,
                model_fingerprint=self.model_fingerprint, exclude_ids=list(attempted),
            )

        def _log_failure(chunk: dict, error: Exception) -> None:
            chunk_ref = chunk.get("chunk_id", chunk["id"])
            logger.warning("error embedding chunk id=%s type=%s", chunk_ref, type(error).__name__)
            logger.debug("error embedding chunk id=%s: %s", chunk_ref, error)

        await run_node_embedding_loop(
            graph_store=self.graph_store, embedder=self.embedder, model_fingerprint=self.model_fingerprint,
            concurrency=self.concurrency, batch_size=batch_size, desc="Embedding chunks",
            item_label="chunks", logger=logger, fetch_batch=_fetch,
            build_text=lambda chunk: chunk["text"], log_failure=_log_failure,
            transform_vector=_normalize, summary_mode="total",
        )
