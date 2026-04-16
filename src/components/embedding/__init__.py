"""Embedding area barrel: re-exports :class:`EmbeddingClient` and helpers.

For an explicit path use ``src.components.embedding.embedding_client``."""

from .embedding_client import (
    AzureCohereEmbedding,
    EmbeddingClient,
    LocalGemmaEmbedding,
    LocalEmbeddingClient,
    get_embedder,
)

__all__ = [
    "AzureCohereEmbedding",
    "EmbeddingClient",
    "LocalGemmaEmbedding",
    "LocalEmbeddingClient",
    "get_embedder",
]
