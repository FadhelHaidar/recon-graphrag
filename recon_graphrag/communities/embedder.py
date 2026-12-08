"""Generation-certified vector embedding pipeline for community reports."""

from __future__ import annotations

import asyncio
import logging
from dataclasses import dataclass

from recon_graphrag.embeddings._batch import embed_texts_concurrently
from recon_graphrag.embeddings.base import BaseEmbedder
from recon_graphrag.graphdb.base import VectorStore
from recon_graphrag.models.text import (
    embedder_fingerprint,
    report_embedding_fingerprint,
    report_embedding_text,
)

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class _ReportSnapshot:
    """Immutable report snapshot read before calling the embedding provider."""

    id: str
    level: int
    title: str
    report_text: str
    generation: str | None
    embedding_revision: int | None
    content_fingerprint: str
    text: str

    @classmethod
    def from_row(cls, row: dict) -> _ReportSnapshot:
        title = row.get("title") or ""
        report_text = row.get("report_text") or ""
        revision = row.get("embedding_revision")
        return cls(
            id=row["id"],
            level=int(row["level"]),
            title=title,
            report_text=report_text,
            generation=row.get("generation"),
            embedding_revision=None if revision is None else int(revision),
            content_fingerprint=report_embedding_fingerprint(title, report_text),
            text=report_embedding_text(title, report_text),
        )

    @property
    def key(self) -> tuple[str, int]:
        return (self.id, self.level)

    def failure_pair(self) -> dict:
        return {
            "id": self.id,
            "level": self.level,
            "title": self.title,
            "report_text": self.report_text,
            "generation": self.generation,
            "embedding_revision": self.embedding_revision,
            "content_fingerprint": self.content_fingerprint,
        }

    def success_pair(self, vector: list[float]) -> dict:
        return {
            **self.failure_pair(),
            "vector": vector,
            "new_embedding_revision": (self.embedding_revision or 0) + 1,
        }


class CommunityReportEmbedder:
    """Generate and certify vector embeddings for community reports."""

    def __init__(
        self,
        graph_store: VectorStore,
        embedder: BaseEmbedder,
        graph_name: str = "entity-graph",
        concurrency: int = 5,
    ):
        self.graph_store = graph_store
        self.embedder = embedder
        self.graph_name = graph_name
        self.concurrency = concurrency
        # Capture model fingerprint once so late provider responses match the same model.
        self.model_fingerprint = embedder_fingerprint(embedder)

    async def embed_reports(
        self, batch_size: int = 500, *, expected_generation: str | None = None
    ) -> int:
        """Embed pending or stale community reports and return confirmed write count."""
        total = 0
        attempted: set[tuple[str, int]] = set()
        last_batch_keys: frozenset[tuple[str, int]] | None = None

        while True:
            reports = await asyncio.to_thread(
                self.graph_store.get_unembedded_community_reports,
                self.graph_name,
                limit=batch_size,
                model_fingerprint=self.model_fingerprint,
                exclude_keys=[{"id": rid, "level": lvl} for rid, lvl in sorted(attempted)],
                expected_generation=expected_generation,
            )
            batch: list[_ReportSnapshot] = []
            batch_keys: set[tuple[str, int]] = set()
            for row in reports:
                snap = _ReportSnapshot.from_row(row)
                if snap.key not in attempted and snap.key not in batch_keys:
                    batch.append(snap)
                    batch_keys.add(snap.key)

            if not batch:
                if reports:
                    logger.warning("stopping: %s community reports could not be embedded (no progress); leaving them unembedded", len(reports))
                break
            batch_key_set = frozenset(batch_keys)
            if batch_key_set == last_batch_keys:
                logger.warning("stopping: %s community reports could not be embedded (no progress); leaving them unembedded", len(batch))
                break
            last_batch_keys = batch_key_set
            attempted.update(batch_keys)

            embeddable: list[_ReportSnapshot] = []
            failed: list[tuple[_ReportSnapshot, Exception]] = []
            for snap in batch:
                if not snap.text:
                    failed.append((snap, ValueError("community report has no embeddable text")))
                else:
                    embeddable.append(snap)

            outcomes = await embed_texts_concurrently(
                self.embedder, [snap.text for snap in embeddable],
                concurrency=self.concurrency, desc="Embedding reports",
            )
            embedded: list[dict] = []
            for snap, outcome in zip(embeddable, outcomes, strict=True):
                if isinstance(outcome, Exception):
                    failed.append((snap, outcome))
                elif not outcome:
                    failed.append((snap, ValueError("embedder returned an empty vector")))
                else:
                    embedded.append(snap.success_pair(list(outcome)))

            # Persist confirmed vectors before recording failure diagnostics.
            if embedded:
                confirmed = int(
                    await asyncio.to_thread(
                        self.graph_store.upsert_community_report_vectors,
                        self.graph_name, embedded, model_fingerprint=self.model_fingerprint,
                    )
                )
                if confirmed < len(embedded):
                    logger.debug("stored %s of %s community report vectors; stale snapshots skipped", confirmed, len(embedded))
                total += confirmed

            if failed:
                for snap, error in failed:
                    logger.warning("error embedding community report '%s': %s", snap.id, error)
                fail_pairs = [{**snap.failure_pair(), "error": str(error)[:1000]} for snap, error in failed]
                try:
                    accepted = int(
                        await asyncio.to_thread(
                            self.graph_store.mark_community_report_embeddings_failed,
                            self.graph_name, fail_pairs,
                        )
                    )
                    if accepted < len(fail_pairs):
                        logger.debug("stored %s of %s embedding failure markers; stale markers rejected", accepted, len(fail_pairs))
                except Exception as mark_error:
                    logger.warning("error recording community report embedding failures: %s", mark_error)

        if total == 0:
            logger.info("all community reports already have embeddings")
        else:
            logger.info("embedded %s community reports", total)
        return total

    @staticmethod
    def _report_to_text(report: dict) -> str:
        return report_embedding_text(report.get("title"), report.get("report_text"))
