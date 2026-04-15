"""Backward-compatible alias module for dense indexer/retriever."""

from .dense_indexer_retriever import DenseIndexerRetriever, InMemoryFaissDatabase

MistralIndexerRetriever = DenseIndexerRetriever

__all__ = ["MistralIndexerRetriever", "DenseIndexerRetriever", "InMemoryFaissDatabase"]
