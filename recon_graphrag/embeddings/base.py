"""Embedding interface protocol, parameter/truncation wrappers, and dimension detection."""

from __future__ import annotations

import asyncio
import concurrent.futures
import contextlib
import math
from collections.abc import Awaitable, Callable
from typing import Any, Optional, Protocol, cast, runtime_checkable

_DEFAULT_CONCURRENCY = 10


@runtime_checkable
class BaseEmbedder(Protocol):
    """Protocol for embedding providers accepted by Recon-GraphRAG."""

    def embed_query(self, text: str, **kwargs: Any) -> list[float]:
        """Synchronously embed query text."""
        ...

    async def async_embed_query(self, text: str, **kwargs: Any) -> list[float]:
        """Asynchronously embed query text."""
        ...


def _can_batch_embed(embedder: Any) -> bool:
    """Return True when the embedder supports native batch requests."""
    return getattr(embedder, "_supports_batch_embed", False) is True and callable(getattr(embedder, "_async_embed_batch", None))


class ModelParamsEmbedder:
    """Wrap an embedder and inject fixed model parameters into every request."""

    def __init__(self, embedder: BaseEmbedder, model_params: dict[str, Any]):
        self._embedder = embedder
        self._model_params = model_params

    @property
    def _supports_batch_embed(self) -> bool:
        return _can_batch_embed(self._embedder)

    def embed_query(self, text: str, **kwargs: Any) -> list[float]:
        return self._embedder.embed_query(text, **{**self._model_params, **kwargs})

    async def async_embed_query(self, text: str, **kwargs: Any) -> list[float]:
        merged = {**self._model_params, **kwargs}
        if callable(async_embed := getattr(self._embedder, "async_embed_query", None)):
            return await cast(Callable[..., Awaitable[list[float]]], async_embed)(text, **merged)
        return await asyncio.to_thread(self._embedder.embed_query, text, **merged)

    async def _async_embed_batch(self, texts: list[str], **kwargs: Any) -> list[list[float]]:
        return await cast(Any, self._embedder)._async_embed_batch(texts, **{**self._model_params, **kwargs})

    def __getattr__(self, name: str) -> Any:
        return getattr(self._embedder, name)


class TruncatingEmbedder:
    """Truncate embedding vectors to target_dim and normalize to unit length."""

    def __init__(self, embedder: BaseEmbedder, target_dim: int):
        if target_dim <= 0:
            raise ValueError(f"target_dim must be a positive integer, got {target_dim}")
        self._embedder = embedder
        self.target_embedding_dim = target_dim

    @property
    def _supports_batch_embed(self) -> bool:
        return _can_batch_embed(self._embedder)

    def _truncate(self, vector: list[float]) -> list[float]:
        if len(vector) < self.target_embedding_dim:
            raise ValueError(f"Embedder produced {len(vector)} dims; cannot truncate to {self.target_embedding_dim}")
        cut = list(vector[: self.target_embedding_dim])
        norm = math.sqrt(math.fsum(x * x for x in cut))
        return [x / norm for x in cut] if norm else cut

    def embed_query(self, text: str, **kwargs: Any) -> list[float]:
        return self._truncate(self._embedder.embed_query(text, **kwargs))

    async def async_embed_query(self, text: str, **kwargs: Any) -> list[float]:
        return self._truncate(await self._embedder.async_embed_query(text, **kwargs))

    async def _async_embed_batch(self, texts: list[str], **kwargs: Any) -> list[list[float]]:
        vectors = await cast(Any, self._embedder)._async_embed_batch(texts, **kwargs)
        return [self._truncate(vector) for vector in vectors]

    def __getattr__(self, name: str) -> Any:
        return getattr(self._embedder, name)


def detect_embedding_dim(embedder: BaseEmbedder) -> Optional[int]:
    """Return the embedder output dimension, or None if detection fails."""
    dim = getattr(embedder, "target_embedding_dim", None)
    if isinstance(dim, int) and dim > 0:
        return dim

    inner = getattr(embedder, "_embedder", embedder)
    if (cached := getattr(inner, "_recon_native_dim", None)) is not None:
        return cast(int | None, cached) or None

    model = getattr(inner, "model", None)
    if model is not None and callable(get_dim := getattr(model, "get_sentence_embedding_dimension", None)):
        if dim := cast(Callable[[], int | None], get_dim)():
            return dim

    async_embed = getattr(embedder, "async_embed_query", None)
    if not callable(async_embed):
        return None
    probe_call = cast(Callable[[str], Awaitable[list[float]]], async_embed)

    try:
        with concurrent.futures.ThreadPoolExecutor(max_workers=1) as executor:
            dim = executor.submit(lambda: len(asyncio.run(probe_call("dimension probe")))).result(timeout=60)
    except Exception:
        dim = None
    with contextlib.suppress(Exception):
        cast(Any, inner)._recon_native_dim = dim
    return dim


__all__ = ["BaseEmbedder", "ModelParamsEmbedder", "TruncatingEmbedder", "detect_embedding_dim"]
