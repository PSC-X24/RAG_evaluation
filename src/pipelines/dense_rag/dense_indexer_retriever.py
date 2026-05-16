"""FAISS-based dense indexer/retriever with pluggable embedder."""

from __future__ import annotations

import faiss
import numpy as np

from src.components.embedding.embedding_client import EmbeddingClient, get_embedder
from src.core.architecture.chunking import Chunk
from src.core.architecture.index_retrieve import Database, IndexerRetriever


class InMemoryFaissDatabase(Database):
    """Simple in-memory FAISS database implementing the Database interface."""

    def __init__(self):
        self.index = None  # faiss.IndexFlatL2
        self.dimension = None
        self._serialized_chunks: list[dict] = []  # store chunk metadata/content

    def serialize(self) -> bytes:  # type: ignore[override]
        if self.index is None:
            return b""
        xb = self.index.reconstruct_n(0, self.index.ntotal)  # type: ignore
        arr = np.array(xb, dtype=np.float32)
        header = np.array([arr.shape[0], arr.shape[1]], dtype=np.int32).tobytes()
        chunk_blob = str(self._serialized_chunks).encode("utf-8")
        return header + arr.tobytes() + b"||CHUNKS||" + chunk_blob

    def deserialize(self, data: bytes):  # type: ignore[override]
        if not data:
            return
        parts = data.split(b"||CHUNKS||")
        emb_blob = parts[0]
        chunk_blob = parts[1] if len(parts) > 1 else b"[]"
        header = np.frombuffer(emb_blob[:8], dtype=np.int32)
        n, d = header.tolist()
        emb_data = np.frombuffer(emb_blob[8:], dtype=np.float32).reshape(n, d)
        self.index = faiss.IndexFlatL2(d)
        self.index.add(emb_data)  # type: ignore
        self.dimension = d
        try:
            import ast

            self._serialized_chunks = ast.literal_eval(chunk_blob.decode("utf-8"))
        except Exception:
            self._serialized_chunks = []


class DenseIndexerRetriever(IndexerRetriever):
    """Indexer & retriever using dense embeddings and FAISS."""

    embedding_batch_size: int

    def __init__(
        self,
        *,
        top_k: int = 5,
        embedding_batch_size: int = 64,
        embedder: EmbeddingClient | None = None,
    ):
        super().__init__(InMemoryFaissDatabase())
        self.embedding_batch_size = embedding_batch_size
        self.embedder = embedder or get_embedder()
        self._stored_chunks: list[Chunk] = []
        self.top_k = top_k
        self.database: InMemoryFaissDatabase

    def get_text_embedding(self, input: str) -> list[float]:
        return self.embedder.embed(input, input_type="search_query")

    def get_text_embeddings_batch(self, inputs: list[str], batch_size: int | None = None) -> list[list[float]]:
        if batch_size is None:
            batch_size = self.embedding_batch_size
        return self.embedder.embed_batch(inputs, batch_size=batch_size, input_type="search_document")

    def index(self, chunks: list[Chunk], overlap: int = 0):  # type: ignore[override]
        _ = overlap
        if not chunks:
            raise ValueError("No chunks provided to index.")
        valid_chunks = [c for c in chunks if c.get_content() and c.get_content().strip()]
        if not valid_chunks:
            raise ValueError("No chunks with valid content to index.")

        embeddings = self.get_text_embeddings_batch([c.get_content() for c in valid_chunks])
        arr = np.array(embeddings).astype("float32")
        d = arr.shape[1]
        if self.database.index is None:
            self.database.index = faiss.IndexFlatL2(d)
            self.database.dimension = d
        self.database.index.add(arr)  # type: ignore
        self._stored_chunks.extend(valid_chunks)
        self.database._serialized_chunks.extend(
            [{"content": c.get_content(), "metadata": getattr(c, "metadata", {})} for c in valid_chunks]
        )

    def retrieve(self, query: str, top_k: int = 5, embed_as_document: bool = False) -> list[Chunk]:  # type: ignore[override]
        if self.database.index is None or not self._stored_chunks:
            return []
        input_type = "search_document" if embed_as_document else "search_query"
        q_emb = self.embedder.embed(query, input_type=input_type)
        q_arr = np.array([q_emb], dtype="float32")
        k = min(top_k, len(self._stored_chunks))
        distances_arr, idx_arr = self.database.index.search(q_arr, k)  # type: ignore
        distances = distances_arr[0].tolist()
        indices = idx_arr[0].tolist()
        sorted_pairs = sorted(zip(distances, indices), key=lambda x: x[0])
        unique_indices = []
        seen = set()
        for _, idx in sorted_pairs:
            if idx not in seen:
                unique_indices.append(idx)
                seen.add(idx)
        return [self._stored_chunks[i] for i in unique_indices]

    def retrieve_with_scores(
        self, query: str, top_k: int = 5, embed_as_document: bool = False
    ) -> list[tuple[Chunk, float]]:
        """Retrieve chunks with their L2 distances for score-ranked merging."""
        if self.database.index is None or not self._stored_chunks:
            return []
        input_type = "search_document" if embed_as_document else "search_query"
        q_emb = self.embedder.embed(query, input_type=input_type)
        q_arr = np.array([q_emb], dtype="float32")
        k = min(top_k, len(self._stored_chunks))
        distances_arr, idx_arr = self.database.index.search(q_arr, k)  # type: ignore
        distances = distances_arr[0].tolist()
        indices = idx_arr[0].tolist()
        seen: set[int] = set()
        result: list[tuple[Chunk, float]] = []
        for dist, idx in sorted(zip(distances, indices), key=lambda x: x[0]):
            if idx not in seen:
                seen.add(idx)
                result.append((self._stored_chunks[idx], dist))
        return result


__all__ = ["DenseIndexerRetriever", "InMemoryFaissDatabase"]
