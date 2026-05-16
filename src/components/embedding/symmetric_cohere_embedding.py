"""Symmetric Cohere embedding: forces input_type='text' for both query and document sides."""

from __future__ import annotations

from src.components.embedding.azure_embedding_client import AzureCohereEmbedding


class SymmetricCohereEmbedding:
    """Cohere Embed v4 in symmetric (text-text) mode — forces input_type='text' for both query and document sides."""

    def __init__(self, base: AzureCohereEmbedding) -> None:
        self._base = base

    def embed(self, text: str, input_type: str = "text") -> list[float]:
        return self._base.embed(text, input_type="text")

    def embed_batch(
        self,
        texts: list[str],
        batch_size: int = 32,
        input_type: str = "text",
    ) -> list[list[float]]:
        return self._base.embed_batch(texts, batch_size=batch_size, input_type="text")
