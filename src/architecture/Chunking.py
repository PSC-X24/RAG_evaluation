from abc import ABC, abstractmethod

from src.document_models.document import Chunk, ChunkedDocument, SourceDocument

# Re-export Chunk for architecture layer compatibility
__all__ = ["Chunker", "Chunk", "SourceDocument", "ChunkedDocument"]


class Chunker(ABC):
    """Abstract base class for chunking data.

    A Chunker takes a list of SourceDocument objects and produces a list of
    ChunkedDocument objects, each containing a collection of Chunks.
    """

    @abstractmethod
    def chunk(self, data: list[SourceDocument]) -> list[ChunkedDocument]:
        """Split the input data files into chunks.

        Args:
            data: List of SourceDocument objects to be chunked (can be a single element).

        Returns:
            List of ChunkedDocument objects, each containing a collection of Chunks.

        """
        pass

    @abstractmethod
    def overlap(self) -> int:
        """Return the number of tokens to overlap between chunks."""
        pass
