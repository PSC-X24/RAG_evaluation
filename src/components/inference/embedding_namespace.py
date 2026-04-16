"""Embedding namespace compatible with Mistral client shape."""

from __future__ import annotations

from src.core.models.inference import EmbeddingItem, EmbeddingResponse


class _EmbeddingsNamespace:
    """Expose ``create(model=..., inputs=...)`` routed to embedding client."""

    def __init__(self) -> None:
        self._embedder = None

    def create(self, *, model: str, inputs: list[str]) -> EmbeddingResponse:
        _ = model
        if self._embedder is None:
            from src.components.embedding.embedding_client import get_embedder

            self._embedder = get_embedder()
        embeddings = self._embedder.embed_batch(inputs)
        return EmbeddingResponse(data=[EmbeddingItem(embedding=emb) for emb in embeddings])
