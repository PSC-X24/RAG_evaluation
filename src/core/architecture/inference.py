from __future__ import annotations

from abc import ABC, abstractmethod

from .chunking import Chunk

# TODO improve the class


class Inference(ABC):
    """Abstract base class for inference models."""

    @abstractmethod
    def infer_from_chunks(self, query: str, retrieved_chunks: list[Chunk]) -> str | None:
        """Answers a question based on retrieved chunks.

        Args:
            query: The input question.
            retrieved_chunks: The chunks retrieved from the database.

        Returns:
            The answer to the question.

        """
        pass
