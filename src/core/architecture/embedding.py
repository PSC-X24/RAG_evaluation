"""Abstract interfaces for embedding providers."""

from __future__ import annotations

from abc import ABC, abstractmethod

import numpy as np


class EmbeddingClientBase(ABC):
    """Abstract base for embedding providers."""

    @abstractmethod
    def embed(self, text: str, input_type: str = "search_query") -> list[float]:
        """Embed one text."""

    @abstractmethod
    def embed_batch(
        self,
        texts: list[str],
        batch_size: int = 32,
        input_type: str = "search_document",
    ) -> list[list[float]]:
        """Embed a batch of texts."""

    @abstractmethod
    def encode(
        self,
        texts: str | list[str],
        batch_size: int = 16,
        input_type: str | None = None,
    ) -> np.ndarray:
        """Sentence-transformers compatible encode API."""
