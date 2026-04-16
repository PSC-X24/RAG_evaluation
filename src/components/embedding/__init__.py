"""Embedding area barrel: re-exports :class:`EmbeddingClient` and helpers.

For an explicit path use ``src.components.embedding.embedding_client``."""

from .embedding_client import CohereEmbeddingClient, EmbeddingClient, get_embedder

__all__ = ["CohereEmbeddingClient", "EmbeddingClient", "get_embedder"]
