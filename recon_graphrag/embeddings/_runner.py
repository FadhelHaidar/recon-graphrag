"""Shared batch-embedding runner for entity, chunk, and report embedders."""

from __future__ import annotations

import asyncio
import logging
from collections.abc import Callable
from typing import Any

from tqdm.asyncio import tqdm_asyncio

from recon_graphrag.embeddings.base import _can_batch_embed
from recon_graphrag.models.text import text_fingerprint

_EMBED_API_BATCH_SIZE = 64


async def embed_texts_concurrently(
    embedder: Any,
    texts: list[str],
    *,
    concurrency: int,
    desc: str,
    batch_size: int = _EMBED_API_BATCH_SIZE,
) -> list[list[float] | Exception]:
    """Embed texts using provider batching when supported, with per-item fallback."""
    if not texts:
        return []

    semaphore = asyncio.Semaphore(max(int(concurrency), 1))
    if not _can_batch_embed(embedder):

        async def _embed_one(text: str) -> list[float] | Exception:
            async with semaphore:
                try:
                    return await embedder.async_embed_query(text)
                except Exception as exc:
                    return exc

        return list(
            await tqdm_asyncio.gather(
                *[_embed_one(text) for text in texts],
                desc=desc,
                disable=None,
            )
        )

    indexed = list(enumerate(texts))
    sub_batches = [
        indexed[start : start + batch_size]
        for start in range(0, len(indexed), batch_size)
    ]

    async def _embed_sub_batch(
        chunk: list[tuple[int, str]],
    ) -> list[tuple[int, list[float] | Exception]]:
        sub_texts = [text for _, text in chunk]
        async with semaphore:
            try:
                vectors = await embedder._async_embed_batch(sub_texts)
                if len(vectors) != len(chunk):
                    raise ValueError(
                        f"Batch embed returned {len(vectors)} vectors for {len(chunk)} inputs"
                    )
                return [
                    (idx, list(vec))
                    for (idx, _), vec in zip(chunk, vectors, strict=True)
                ]
            except Exception:
                # Fall back per item so one bad input cannot reject its batch siblings.
                fallback: list[tuple[int, list[float] | Exception]] = []
                for idx, text in chunk:
                    try:
                        vec = await embedder.async_embed_query(text)
                        fallback.append((idx, vec))
                    except Exception as item_exc:
                        fallback.append((idx, item_exc))
                return fallback

    nested = await tqdm_asyncio.gather(
        *[_embed_sub_batch(chunk) for chunk in sub_batches],
        desc=desc,
        disable=None,
    )
    ordered: list[list[float] | Exception | None] = [None] * len(texts)
    for chunk_results in nested:
        for idx, value in chunk_results:
            ordered[idx] = value
    return [
        RuntimeError("missing embedding result") if item is None else item
        for item in ordered
    ]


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

        # Keep termination protection even if an adapter ignores exclusions.
        rows = [row for row in rows if row["id"] not in attempted_ids]
        if not rows:
            logger.warning(
                "stopping: %s %s could not be embedded (no progress); "
                "leaving them unembedded",
                len(attempted_ids),
                item_label,
            )
            break
        attempted_ids.update(row["id"] for row in rows)

        texts = [build_text(row) for row in rows]
        results = await embed_texts_concurrently(
            embedder,
            texts,
            concurrency=concurrency,
            desc=desc,
        )

        ids: list[str] = []
        embeddings: list[list[float]] = []
        fingerprints: list[str] = []
        succeeded_rows: list[dict] = []
        for row, text, result in zip(rows, texts, results, strict=True):
            if isinstance(result, Exception):
                log_failure(row, result)
            elif result is not None:
                vector = transform_vector(result) if transform_vector else result
                ids.append(row["id"])
                embeddings.append(vector)
                # Fingerprint the exact text sent to the provider; the node
                # row can change while the await is pending.
                fingerprints.append(text_fingerprint(text))
                succeeded_rows.append(row)

        if ids:
            upsert_internal = getattr(graph_store, "_upsert_vectors_internal", None)
            all_have_input_fp = all(
                bool(row.get("has_input_fingerprint")) for row in succeeded_rows
            )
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
            logger.info(
                "embedded %s of %s attempted %s; failed items remain pending",
                total,
                len(attempted_ids),
                item_label,
            )
    elif total == 0:
        logger.info("all %s already have embeddings", item_label)
    else:
        logger.info("embedded %s %s", total, item_label)
