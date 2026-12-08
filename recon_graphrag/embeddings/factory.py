"""Embedding provider adapters and factory functions."""

from __future__ import annotations

import asyncio
import os
import warnings
from typing import Any, cast

from recon_graphrag.embeddings.base import (
    BaseEmbedder, ModelParamsEmbedder, TruncatingEmbedder, detect_embedding_dim,
)
from recon_graphrag.providers._compat import (
    OpenAICompatibleProviderError, _ollama_clients, _openai_clients,
    _response_error, _safe_response_summary, _with_azure_deployment,
    _with_openrouter_default,
)


def create_embedder(provider: str, *, model_params: dict[str, Any] | None = None, **kwargs: Any) -> BaseEmbedder:
    """Create an embedder instance for a supported provider."""
    providers = {
        "openai": OpenAIEmbeddings,
        "azure_openai": _create_azure_openai_embedder,
        "ollama": OllamaEmbeddings,
        "sentence-transformer": SentenceTransformerEmbeddings,
        "openrouter": _create_openrouter_embedder,
    }
    if provider not in providers:
        raise ValueError(f"Unknown embedder provider: '{provider}'. Supported: {', '.join(providers)}")
    embedder = providers[provider](**kwargs)
    if model_params:
        embedder = ModelParamsEmbedder(embedder, model_params)
    if wanted := (int(os.getenv("EMBEDDING_DIM", "0")) or None):
        embedder = scale_down_embeddings(embedder, wanted)
    return embedder


def scale_down_embeddings(embedder: BaseEmbedder, target_dim: int) -> BaseEmbedder:
    """Truncate vectors to target_dim when smaller than the model's native dimension."""
    native = detect_embedding_dim(embedder)
    if native is not None and target_dim > native:
        warnings.warn(
            f"EMBEDDING_DIM={target_dim} exceeds the model's native {native} dims; "
            f"keeping the native {native} (cannot manufacture dimensions).",
            stacklevel=2,
        )
        return embedder
    if native is not None and target_dim == native:
        return embedder
    return TruncatingEmbedder(embedder, target_dim)


class OpenAIEmbeddings:
    """OpenAI-compatible embeddings adapter."""

    _supports_batch_embed = True

    def __init__(self, model: str = "text-embedding-ada-002", azure: bool = False, **kwargs: Any):
        self.model = model
        _, self.client, self.async_client = _openai_clients(azure, kwargs)

    def embed_query(self, text: str, **kwargs: Any) -> list[float]:
        return _openai_embedding(self.client.embeddings.create(input=text, model=self.model, **kwargs))

    async def async_embed_query(self, text: str, **kwargs: Any) -> list[float]:
        return _openai_embedding(await self.async_client.embeddings.create(input=text, model=self.model, **kwargs))

    async def _async_embed_batch(self, texts: list[str], **kwargs: Any) -> list[list[float]]:
        if not texts:
            return []
        resp = await self.async_client.embeddings.create(input=texts, model=self.model, **kwargs)
        return _openai_embeddings_batch(resp, len(texts))


class OllamaEmbeddings:
    """Ollama embeddings adapter."""

    _supports_batch_embed = True

    def __init__(self, model: str, **kwargs: Any):
        self.model = model
        self.client, self.async_client = _ollama_clients(kwargs)

    def embed_query(self, text: str, **kwargs: Any) -> list[float]:
        return _ollama_embeddings_batch(self.client.embed(model=self.model, input=text, **kwargs))[0]

    async def async_embed_query(self, text: str, **kwargs: Any) -> list[float]:
        return _ollama_embeddings_batch(await self.async_client.embed(model=self.model, input=text, **kwargs))[0]

    async def _async_embed_batch(self, texts: list[str], **kwargs: Any) -> list[list[float]]:
        if not texts:
            return []
        return _ollama_embeddings_batch(
            await self.async_client.embed(model=self.model, input=texts, **kwargs), len(texts),
        )


class SentenceTransformerEmbeddings:
    """SentenceTransformers embeddings adapter."""

    _supports_batch_embed = True

    def __init__(self, model: str = "all-MiniLM-L6-v2", *args: Any, **kwargs: Any):
        try:
            import numpy as np
            import sentence_transformers
            import torch
        except ImportError as exc:
            raise ImportError(
                "Could not import the local embedding dependencies. Reinstall Recon-GraphRAG with the "
                "[local-embeddings] extra (see docs/01-installation.md#troubleshooting)."
            ) from exc
        self.np = np
        self.torch = torch
        self.model = sentence_transformers.SentenceTransformer(model, *args, **kwargs)

    def embed_query(self, text: str, **kwargs: Any) -> list[float]:
        result = self.model.encode([text], **kwargs)
        if isinstance(result, (self.torch.Tensor, self.np.ndarray)):
            return result.flatten().tolist()
        if isinstance(result, list):
            values = []
            for item in result:
                if isinstance(item, (self.torch.Tensor, self.np.ndarray)):
                    values.extend(item.flatten().tolist())
                elif isinstance(item, list):
                    values.extend(item)
            if values:
                return values
        raise ValueError("Unexpected return type from SentenceTransformer.encode")

    async def async_embed_query(self, text: str, **kwargs: Any) -> list[float]:
        return await asyncio.to_thread(self.embed_query, text, **kwargs)

    def _embed_batch_sync(self, texts: list[str], **kwargs: Any) -> list[list[float]]:
        if not texts:
            return []
        result = self.model.encode(texts, **kwargs)
        if isinstance(result, (self.torch.Tensor, self.np.ndarray)):
            rows = result.tolist()
        elif isinstance(result, list):
            rows = [item.tolist() if isinstance(item, (self.torch.Tensor, self.np.ndarray)) else list(item) for item in result]
        else:
            raise ValueError("Unexpected return type from SentenceTransformer.encode")
        if len(rows) != len(texts):
            raise ValueError(f"Expected {len(texts)} embeddings from SentenceTransformer.encode, got {len(rows)}")
        return [[float(v) for v in row] for row in rows]

    async def _async_embed_batch(self, texts: list[str], **kwargs: Any) -> list[list[float]]:
        return await asyncio.to_thread(self._embed_batch_sync, texts, **kwargs)


def _create_azure_openai_embedder(**kwargs: Any) -> BaseEmbedder:
    return OpenAIEmbeddings(azure=True, **_with_azure_deployment(kwargs, "model"))


def _create_openrouter_embedder(**kwargs: Any) -> BaseEmbedder:
    return OpenAIEmbeddings(**_with_openrouter_default(kwargs))


def _ollama_embeddings_batch(response: Any, expected_count: int | None = None) -> list[list[float]]:
    embeddings = response.get("embeddings") if isinstance(response, dict) else getattr(response, "embeddings", None)
    if not embeddings or (expected_count is not None and len(embeddings) != expected_count):
        raise ValueError("Failed to retrieve embeddings.")
    return [emb if isinstance(emb, list) else list(emb) for emb in embeddings]


def _extract_openai_data(response: Any) -> Any:
    if (error := _response_error(response)) is not None:
        raise OpenAICompatibleProviderError.from_error("embedding", error, response)
    data = getattr(response, "data", None)
    if not data:
        raise ValueError(f"OpenAI-compatible embedding response did not include data. Response: {_safe_response_summary(response)}")
    return data


def _extract_openai_vector(item: Any, response: Any) -> list[float]:
    if (embedding := getattr(item, "embedding", None)) is None:
        raise ValueError(f"OpenAI-compatible embedding response item did not include an embedding. Response: {_safe_response_summary(response)}")
    return list(embedding)


def _openai_embedding(response: Any) -> list[float]:
    return _extract_openai_vector(_extract_openai_data(response)[0], response)


def _openai_embeddings_batch(response: Any, expected_count: int) -> list[list[float]]:
    data = _extract_openai_data(response)
    if len(data) != expected_count:
        raise ValueError(f"OpenAI-compatible embedding batch response count mismatch. Response: {_safe_response_summary(response)}")
    ordered: list[list[float] | None] = [None] * expected_count
    for pos, item in enumerate(data):
        idx = getattr(item, "index", pos)
        if not isinstance(idx, int) or idx < 0 or idx >= expected_count:
            raise ValueError("Invalid embedding item index in batch response")
        ordered[idx] = _extract_openai_vector(item, response)
    if any(vec is None for vec in ordered):
        raise ValueError("Missing embedding vector in batch response")
    return [cast(list[float], vec) for vec in ordered]
