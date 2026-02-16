"""FAISS-based Indexer & Retriever using Mistral embeddings.

Ported and adapted from `mistralRAG.old.py` to conform to the
`IndexerRetriever` architecture abstraction. Maintains an in-memory
FAISS index plus a side list mapping indices back to `Chunk` objects.
"""

from __future__ import annotations

import faiss
import numpy as np
from mistralai import Mistral

from src.architecture.Chunking import Chunk
from src.architecture.IndexRetrieve import Database, IndexerRetriever


class InMemoryFaissDatabase(Database):
    """Simple in-memory FAISS database implementing the Database interface."""

    def __init__(self):
        self.index = None  # faiss.IndexFlatL2
        self.dimension = None
        self._serialized_chunks: list[dict] = []  # store chunk metadata/content

    def serialize(self) -> bytes:  # type: ignore[override]
        # Minimal serialization: store embeddings matrix + chunk data sizes.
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


class MistralIndexerRetriever(IndexerRetriever):
    """Indexer & Retriever using Mistral embeddings and FAISS."""

    embedding_batch_size: int

    def __init__(self, api_key: str, top_k: int = 5, embedding_batch_size: int = 10):
        super().__init__(InMemoryFaissDatabase())
        self.embedding_batch_size = embedding_batch_size
        self.client = Mistral(api_key=api_key)
        self._stored_chunks: list[Chunk] = []
        self.top_k = top_k
        self.database: InMemoryFaissDatabase

    # Embedding helpers -------------------------------------------------
    def get_text_embedding(self, input: str) -> list[float]:
        resp = self.client.embeddings.create(model="mistral-embed", inputs=[input])
        if not resp.data[0].embedding:
            raise ValueError("Received empty embedding from Mistral API.")
        return resp.data[0].embedding

    def get_text_embeddings_batch(
        self, inputs: list[str], batch_size: int | None = None
    ) -> list[list[float]]:
        if batch_size is None:
            batch_size = self.embedding_batch_size
        all_embeddings: list[list[float]] = []
        for i in range(0, len(inputs), batch_size):
            batch = inputs[i : i + batch_size]
            try:
                resp = self.client.embeddings.create(
                    model="mistral-embed", inputs=batch
                )
                if any(d.embedding is None for d in resp.data):
                    raise ValueError(
                        "Received at least an empty embedding in batch from Mistral API."
                    )
                all_embeddings.extend([d.embedding for d in resp.data])  # type: ignore
            except Exception:
                all_embeddings.extend([[0.0] * 1024] * len(batch))
        return all_embeddings

    # Indexing -----------------------------------------------------------
    def index(self, chunks: list[Chunk]):  # type: ignore[override]
        if not chunks:
            raise ValueError("No chunks provided to index.")

        # Filter out chunks with empty content
        valid_chunks = [
            c for c in chunks if c.get_content() and c.get_content().strip()
        ]
        if not valid_chunks:
            raise ValueError("No chunks with valid content to index.")

        embeddings = self.get_text_embeddings_batch(
            [c.get_content() for c in valid_chunks]
        )
        arr = np.array(embeddings).astype("float32")
        d = arr.shape[1]
        if self.database.index is None:
            self.database.index = faiss.IndexFlatL2(d)
            self.database.dimension = d
        self.database.index.add(arr)  # type: ignore
        self._stored_chunks.extend(valid_chunks)
        # For potential serialization
        self.database._serialized_chunks.extend(
            [
                {"content": c.get_content(), "metadata": getattr(c, "metadata", {})}
                for c in valid_chunks
            ]
        )

    # Retrieval ----------------------------------------------------------
    def retrieve(self, query: str) -> list[Chunk]:  # type: ignore[override]
        if self.database.index is None or not self._stored_chunks:
            return []
        q_emb = self.get_text_embedding(query)
        q_arr = np.array([q_emb], dtype="float32")
        k = min(self.top_k, len(self._stored_chunks))
        D, Idx = self.database.index.search(q_arr, k)  # type: ignore
        # D contains distances (lower is better), I contains indices
        # Sort by distance to ensure best matches first
        distances = D[0].tolist()
        indices = Idx[0].tolist()
        # Sort by distance (ascending)
        sorted_pairs = sorted(zip(distances, indices), key=lambda x: x[0])
        unique_indices = []
        seen = set()
        for dist, idx in sorted_pairs:
            if idx not in seen:
                unique_indices.append(idx)
                seen.add(idx)
        return [self._stored_chunks[i] for i in unique_indices]


__all__ = ["MistralIndexerRetriever", "InMemoryFaissDatabase"]
