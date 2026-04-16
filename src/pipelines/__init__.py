"""Module defining all the RAG implementations."""

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from .dense_rag import DenseRAG

__all__ = [
    "DenseRAG",
]


def __getattr__(name: str):
    if name == "DenseRAG":
        from .dense_rag import DenseRAG

        return DenseRAG
    raise AttributeError(f"module '{__name__}' has no attribute '{name}'")
