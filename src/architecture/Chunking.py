from abc import ABC, abstractmethod
from typing import List
from src.models.document import SourceDocument, ChunkedDocument, Chunk

# Re-export Chunk for architecture layer compatibility
__all__ = ["Chunker", "Chunk", "SourceDocument", "ChunkedDocument"]


class Chunker(ABC):
    """Abstract base class for chunking data.

    A Chunker takes a list of SourceDocument objects and produces a list of
    ChunkedDocument objects, each containing a collection of Chunks.
    """

    @abstractmethod
    def chunk(self, data: List[SourceDocument]) -> List[ChunkedDocument]:
        """Splits the input data files into chunks.

        Args:
            data: List of SourceDocument objects to be chunked (can be a single element).

        Returns:
            List of ChunkedDocument objects, each containing a collection of Chunks.
        """
        pass
