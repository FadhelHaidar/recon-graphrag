"""Pure asynchronous batch execution helper for embedding providers."""

from __future__ import annotations

import asyncio
from typing import Any

from tqdm.asyncio import tqdm_asyncio

from recon_graphrag.embeddings.base import _can_batch_embed

_EMBED_API_BATCH_SIZE = 64


async def embed_texts_concurrently(
    embedder: Any,
    texts: list[str],
    *,
    concurrency: int,
    desc: str,
    batch_size: int = _EMBED_API_BATCH_SIZE,
    show_progress: bool = True,
) -> list[list[float] | Exception]:
    """Embed texts using provider batching when supported, with per-item fallback."""
    if not texts:
        return []

    disable_progress = None if show_progress else True
    semaphore = asyncio.Semaphore(max(int(concurrency), 1))
    if not _can_batch_embed(embedder):

        async def _embed_one(text: str) -> list[float] | Exception:
            async with semaphore:
                try:
                    return await embedder.async_embed_query(text)
                except Exception as exc:
                    return exc

        return list(await tqdm_asyncio.gather(*[_embed_one(text) for text in texts], desc=desc, disable=disable_progress))

    indexed = list(enumerate(texts))
    sub_batches = [indexed[start : start + batch_size] for start in range(0, len(indexed), batch_size)]

    async def _embed_sub_batch(chunk: list[tuple[int, str]]) -> list[tuple[int, list[float] | Exception]]:
        sub_texts = [text for _, text in chunk]
        async with semaphore:
            try:
                vectors = await embedder._async_embed_batch(sub_texts)
                if len(vectors) != len(chunk):
                    raise ValueError(f"Batch embed returned {len(vectors)} vectors for {len(chunk)} inputs")
                return [(idx, list(vec)) for (idx, _), vec in zip(chunk, vectors, strict=True)]
            except Exception:
                # Fall back per item so one bad input cannot reject its batch siblings.
                fallback: list[tuple[int, list[float] | Exception]] = []
                for idx, text in chunk:
                    try:
                        fallback.append((idx, await embedder.async_embed_query(text)))
                    except Exception as item_exc:
                        fallback.append((idx, item_exc))
                return fallback

    nested = await tqdm_asyncio.gather(*[_embed_sub_batch(chunk) for chunk in sub_batches], desc=desc, disable=disable_progress)
    ordered: list[list[float] | Exception | None] = [None] * len(texts)
    for chunk_results in nested:
        for idx, value in chunk_results:
            ordered[idx] = value
    return [RuntimeError("missing embedding result") if item is None else item for item in ordered]
