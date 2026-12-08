"""Pure embedding provider adapters and factory utilities."""

from recon_graphrag.embeddings.base import (
    BaseEmbedder, ModelParamsEmbedder, TruncatingEmbedder, detect_embedding_dim,
)
from recon_graphrag.embeddings.factory import (
    OllamaEmbeddings, OpenAIEmbeddings, SentenceTransformerEmbeddings,
    create_embedder, scale_down_embeddings,
)

__all__ = [
    "BaseEmbedder", "ModelParamsEmbedder", "OllamaEmbeddings",
    "OpenAIEmbeddings", "SentenceTransformerEmbeddings", "TruncatingEmbedder",
    "create_embedder", "detect_embedding_dim", "scale_down_embeddings",
]
