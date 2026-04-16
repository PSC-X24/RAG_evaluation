"""Module defining all the RAG implementations."""

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from .dense_rag import DenseRAG, MistralRAG

__all__ = [
    "DenseRAG",
    "MistralRAG",
]


def __getattr__(name: str):
    if name == "DenseRAG":
        from .dense_rag import DenseRAG

        return DenseRAG
    if name == "MistralRAG":
        from .dense_rag import MistralRAG

        return MistralRAG
    raise AttributeError(f"module '{__name__}' has no attribute '{name}'")
