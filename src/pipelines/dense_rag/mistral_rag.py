"""Backward-compatible alias module for the dense RAG class."""

from .dense_rag import DenseRAG

MistralRAG = DenseRAG

__all__ = ["MistralRAG", "DenseRAG"]
