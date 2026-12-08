"""Shared batch-embedding loop for entity and source-chunk pipeline jobs."""

from __future__ import annotations

import asyncio
import logging
from collections.abc import Callable
from typing import Any

from recon_graphrag.embeddings._batch import embed_texts_concurrently
from recon_graphrag.models.text import text_fingerprint


async def run_node_embedding_loop(
    *,
    graph_store: Any,
    embedder: Any,
    model_fingerprint: str,
    concurrency: int,
    batch_size: int,
    desc: str,
    item_label: str,
    logger: logging.Logger,
    fetch_batch: Callable[[int, set[str | int]], list[dict]],
    build_text: Callable[[dict], str],
    log_failure: Callable[[dict, Exception], None],
    transform_vector: Callable[[list[float]], list[float]] | None = None,
    summary_mode: str = "total",
) -> None:
    """Page pending nodes, embed their texts concurrently, and upsert vectors."""
    total = 0
    attempted_ids: set[str | int] = set()

    while True:
        rows = await asyncio.to_thread(fetch_batch, batch_size, attempted_ids)
        if not rows:
            break

        # Keep termination protection even when a custom store ignores exclusions.
        rows = [row for row in rows if row["id"] not in attempted_ids]
        if not rows:
            logger.warning("stopping: %s %s could not be embedded (no progress); leaving them unembedded", len(attempted_ids), item_label)
            break
        attempted_ids.update(row["id"] for row in rows)

        texts = [build_text(row) for row in rows]
        results = await embed_texts_concurrently(embedder, texts, concurrency=concurrency, desc=desc)

        ids: list[str] = []
        embeddings: list[list[float]] = []
        fingerprints: list[str] = []
        succeeded_rows: list[dict] = []
        for row, text, result in zip(rows, texts, results, strict=True):
            if isinstance(result, Exception):
                log_failure(row, result)
            elif result is not None:
                ids.append(row["id"])
                embeddings.append(transform_vector(result) if transform_vector else result)
                # Fingerprint the exact embedded text; the node row can change while awaiting the provider.
                fingerprints.append(text_fingerprint(text))
                succeeded_rows.append(row)

        if ids:
            upsert_internal = getattr(graph_store, "_upsert_vectors_internal", None)
            all_have_input_fp = all(bool(row.get("has_input_fingerprint")) for row in succeeded_rows)
            if callable(upsert_internal):
                await asyncio.to_thread(
                    upsert_internal,
                    ids,
                    "embedding",
                    embeddings,
                    content_fingerprints=fingerprints,
                    model_fingerprint=model_fingerprint,
                    check_legacy=not all_have_input_fp,
                )
            else:
                await asyncio.to_thread(
                    graph_store.upsert_vectors,
                    ids,
                    "embedding",
                    embeddings,
                    content_fingerprints=fingerprints,
                    model_fingerprint=model_fingerprint,
                )
            total += len(ids)

    if summary_mode == "attempted":
        if not attempted_ids:
            logger.info("all %s already have embeddings", item_label)
        else:
            logger.info("embedded %s of %s attempted %s; failed items remain pending", total, len(attempted_ids), item_label)
    elif total == 0:
        logger.info("all %s already have embeddings", item_label)
    else:
        logger.info("embedded %s %s", total, item_label)
