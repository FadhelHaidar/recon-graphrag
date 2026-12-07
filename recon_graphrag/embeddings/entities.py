"""Vector embedding generation for entities.

Generates embeddings for entity descriptions, then upserts them into
the graph for semantic retrieval.
"""

from __future__ import annotations

import logging

from recon_graphrag.embeddings._runner import run_node_embedding_loop
from recon_graphrag.embeddings.base import _DEFAULT_CONCURRENCY, BaseEmbedder
from recon_graphrag.entity_text import (
    embedder_fingerprint,
    entity_embedding_text,
    value_to_text,
)
from recon_graphrag.graphdb.base import GraphStore

logger = logging.getLogger(__name__)


class EntityEmbedder:
    """Generate and store vector embeddings for entities."""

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

    async def embed_entities(self, batch_size: int = 500):
        """Generate missing entity embeddings and refresh stale embeddings.

        Attempt each pending entity at most once per pass.
        Exclude attempted IDs so failures cannot block later batches.
        Keep failed entities pending for the next pass.
        Embed up to ``self.concurrency`` entities concurrently.
        Write each batch of successful vectors together.
        """

        def _fetch(limit: int, attempted: set[str | int]) -> list[dict]:
            return self.graph_store.get_unembedded_entities(
                graph_name=self.graph_name,
                limit=limit,
                model_fingerprint=self.model_fingerprint,
                exclude_ids=list(attempted),
            )

        def _build_text(entity: dict) -> str:
            return entity_embedding_text(
                labels=entity.get("labels"),
                name=entity.get("name", ""),
                description=entity.get("description", ""),
                entity_type=entity.get("type"),
            )

        def _log_failure(entity: dict, error: Exception) -> None:
            # Entity ids are uuid5 URNs, so the warning stays traceable
            # without putting names or provider payloads in logs.
            logger.warning(
                "error embedding entity id=%s type=%s",
                entity["id"],
                type(error).__name__,
            )
            logger.debug(
                "error embedding entity id=%s name=%s: %s",
                entity["id"],
                value_to_text(entity.get("name", entity.get("description", ""))),
                error,
            )

        await run_node_embedding_loop(
            graph_store=self.graph_store,
            embedder=self.embedder,
            model_fingerprint=self.model_fingerprint,
            concurrency=self.concurrency,
            batch_size=batch_size,
            desc="Embedding entities",
            item_label="entities",
            logger=logger,
            fetch_batch=_fetch,
            build_text=_build_text,
            log_failure=_log_failure,
            summary_mode="attempted",
        )
