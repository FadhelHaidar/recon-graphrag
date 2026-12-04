"""Vector embedding generation for source chunks.

Chunk vectors let local/DRIFT retrieval rank candidate source chunks by
similarity to the query instead of falling back to chunk-id order. Vectors are
stored L2-normalized, so ranking is a plain dot product and works identically on
Neo4j and Memgraph without a vector index or backend-specific function.
"""

from __future__ import annotations

import asyncio
import logging
import math

from tqdm.asyncio import tqdm_asyncio

from recon_graphrag.embeddings.base import BaseEmbedder
from recon_graphrag.entity_text import embedder_fingerprint, text_fingerprint
from recon_graphrag.graphdb.base import GraphStore

logger = logging.getLogger(__name__)

_DEFAULT_CONCURRENCY = 10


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
        total = 0
        semaphore = asyncio.Semaphore(self.concurrency)
        attempted_ids: set[str | int] = set()
        model_fingerprint = self.model_fingerprint
        fetch_excluding = getattr(
            self.graph_store, "_get_unembedded_chunks_excluding", None
        )

        while True:
            if callable(fetch_excluding):
                chunks = await asyncio.to_thread(
                    fetch_excluding,
                    graph_name=self.graph_name,
                    limit=batch_size,
                    model_fingerprint=model_fingerprint,
                    exclude_ids=list(attempted_ids),
                )
            else:
                chunks = await asyncio.to_thread(
                    self.graph_store.get_unembedded_chunks,
                    graph_name=self.graph_name,
                    limit=batch_size,
                    model_fingerprint=model_fingerprint,
                )
            if not chunks:
                break

            # Keep termination protection even if an adapter ignores exclusions.
            chunks = [chunk for chunk in chunks if chunk["id"] not in attempted_ids]
            if not chunks:
                logger.warning(
                    "stopping: %s chunks could not be embedded (no progress); "
                    "leaving them unembedded",
                    len(attempted_ids),
                )
                break
            attempted_ids.update(chunk["id"] for chunk in chunks)

            async def _embed(chunk: dict):
                async with semaphore:
                    try:
                        embedding = await self.embedder.async_embed_query(chunk["text"])
                        return chunk["id"], _normalize(embedding)
                    except Exception as embed_error:
                        return embed_error

            results = await tqdm_asyncio.gather(
                *[_embed(chunk) for chunk in chunks],
                desc="Embedding chunks",
                disable=None,
            )

            ids, embeddings, fingerprints = [], [], []
            for chunk, result in zip(chunks, results, strict=True):
                if isinstance(result, Exception):
                    logger.warning(
                        "error embedding chunk id=%s type=%s",
                        chunk.get("chunk_id", chunk["id"]),
                        type(result).__name__,
                    )
                    logger.debug(
                        "error embedding chunk id=%s: %s",
                        chunk.get("chunk_id", chunk["id"]),
                        result,
                    )
                elif result is not None:
                    ids.append(result[0])
                    embeddings.append(result[1])
                    # Fingerprint the exact text sent to the embedder; a
                    # replaced chunk text must not accept this vector.
                    fingerprints.append(text_fingerprint(chunk["text"]))

            if ids:
                await asyncio.to_thread(
                    self.graph_store.upsert_vectors,
                    ids,
                    "embedding",
                    embeddings,
                    content_fingerprints=fingerprints,
                    model_fingerprint=model_fingerprint,
                )
                total += len(ids)

        if total == 0:
            logger.info("all chunks already have embeddings")
        else:
            logger.info("embedded %s chunks", total)
