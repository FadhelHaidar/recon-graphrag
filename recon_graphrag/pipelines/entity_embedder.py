"""Vector embedding generation for entity nodes."""

from __future__ import annotations

import logging

from recon_graphrag.embeddings.base import _DEFAULT_CONCURRENCY, BaseEmbedder
from recon_graphrag.graphdb.base import VectorStore
from recon_graphrag.models.text import embedder_fingerprint, entity_embedding_text, value_to_text
from recon_graphrag.pipelines._embedding_runner import run_node_embedding_loop

logger = logging.getLogger(__name__)


class EntityEmbedder:
    """Generate and store vector embeddings for graph entities."""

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

    async def embed_entities(self, batch_size: int = 500) -> None:
        """Generate missing entity embeddings and refresh stale vectors."""

        def _fetch(limit: int, attempted: set[str | int]) -> list[dict]:
            return self.graph_store.get_unembedded_entities(
                graph_name=self.graph_name, limit=limit,
                model_fingerprint=self.model_fingerprint, exclude_ids=list(attempted),
            )

        def _build_text(entity: dict) -> str:
            return entity_embedding_text(
                labels=entity.get("labels"), name=entity.get("name", ""),
                description=entity.get("description", ""), entity_type=entity.get("type"),
            )

        def _log_failure(entity: dict, error: Exception) -> None:
            logger.warning("error embedding entity id=%s type=%s", entity["id"], type(error).__name__)
            logger.debug(
                "error embedding entity id=%s name=%s: %s",
                entity["id"], value_to_text(entity.get("name", entity.get("description", ""))), error,
            )

        await run_node_embedding_loop(
            graph_store=self.graph_store, embedder=self.embedder, model_fingerprint=self.model_fingerprint,
            concurrency=self.concurrency, batch_size=batch_size, desc="Embedding entities",
            item_label="entities", logger=logger, fetch_batch=_fetch, build_text=_build_text,
            log_failure=_log_failure, summary_mode="attempted",
        )
