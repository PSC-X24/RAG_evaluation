"""Embedding area barrel: re-exports :class:`EmbeddingClient` and helpers.

For an explicit path use ``src.components.embedding.embedding_client``."""

from .embedding_client import (
    AzureCohereEmbedding,
    EmbeddingClient,
    LocalEmbeddingClient,
    LocalGemmaEmbedding,
    get_embedder,
)
from .symmetric_cohere_embedding import SymmetricCohereEmbedding

__all__ = [
    "AzureCohereEmbedding",
    "EmbeddingClient",
    "LocalGemmaEmbedding",
    "LocalEmbeddingClient",
    "get_embedder",
    "SymmetricCohereEmbedding",
]
