"""BM25 indexer/retriever implementation with simple tokenization."""

from __future__ import annotations

import re

from src.components.retrieval.bm25.query import QueryProcessor
from src.core.architecture.chunking import Chunk
from src.core.architecture.index_retrieve import Database, IndexerRetriever


class InMemoryBM25Database(Database):
    """In-memory BM25 storage for chunks and tokenized corpus."""

    def __init__(self) -> None:
        self.chunks: list[Chunk] = []
        self.corpus_tokens: dict[str, list[str]] = {}

    def serialize(self) -> bytes:
        """Serialize database.

        Returns:
            Empty bytes. Serialization is not implemented for this in-memory index.
        """
        return b""

    def deserialize(self, data: bytes) -> None:
        """Deserialize database.

        Args:
            data: Serialized payload.

        Raises:
            NotImplementedError: Always raised because this in-memory index is not persisted.
        """
        _ = data
        raise NotImplementedError("Serialization is not implemented for InMemoryBM25Database.")


class BM25IndexerRetriever(IndexerRetriever):
    """Indexer/retriever using BM25 scores on tokenized chunks."""

    def __init__(self, *, top_k: int = 5) -> None:
        super().__init__(InMemoryBM25Database(), top_k=top_k)
        self.database: InMemoryBM25Database

    @staticmethod
    def _tokenize(text: str) -> list[str]:
        """Tokenize text for BM25 lookup.

        Args:
            text: Input text.

        Returns:
            Lowercased alphanumeric tokens.
        """
        return re.findall(r"[a-z0-9]+", text.lower())

    def index(self, chunks: list[Chunk], overlap: int = 0) -> None:
        """Index chunks into in-memory BM25 corpus.

        Args:
            chunks: Chunks to index.
            overlap: Unused overlap argument for interface compatibility.

        Raises:
            ValueError: If no valid chunks are provided.
        """
        _ = overlap
        valid_chunks = [chunk for chunk in chunks if chunk.get_content() and chunk.get_content().strip()]
        if not valid_chunks:
            raise ValueError("No chunks with valid content to index.")
        self.database.chunks = valid_chunks
        self.database.corpus_tokens = {
            str(index): self._tokenize(chunk.get_content()) for index, chunk in enumerate(valid_chunks)
        }

    def retrieve(self, query: str, top_k: int = 5) -> list[Chunk]:
        """Retrieve top chunks matching a query with BM25.

        Args:
            query: User query.
            top_k: Maximum number of chunks to return.

        Returns:
            Ranked list of chunks.
        """
        if not self.database.chunks:
            return []

        query_tokens = self._tokenize(query)
        if not query_tokens:
            return []

        query_processor = QueryProcessor([query_tokens], self.database.corpus_tokens)
        scores = query_processor.run()[0]
        ranked_ids = sorted(scores.items(), key=lambda item: item[1], reverse=True)
        k = min(top_k, len(ranked_ids))
        return [self.database.chunks[int(doc_id)] for doc_id, _ in ranked_ids[:k]]
