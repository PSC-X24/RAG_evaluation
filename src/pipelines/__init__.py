"""Module defining all the RAG implementations."""

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from .bm25_rag import BM25RAG
    from .dense_rag import DenseRAG
    from .e2graph_rag import E2GraphRAG

__all__ = [
    "BM25RAG",
    "DenseRAG",
    "E2GraphRAG",
]


def __getattr__(name: str):
    if name == "BM25RAG":
        from .bm25_rag import BM25RAG

        return BM25RAG
    if name == "DenseRAG":
        from .dense_rag import DenseRAG

        return DenseRAG
    if name == "E2GraphRAG":
        from .e2graph_rag import E2GraphRAG

        return E2GraphRAG
    raise AttributeError(f"module '{__name__}' has no attribute '{name}'")
