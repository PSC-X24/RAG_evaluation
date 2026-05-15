"""High-level dense RAG composition with modular inference and embedder."""

from __future__ import annotations

from src.components.chunking import BaselineChunker, PropositionChunker
from src.components.embedding.embedding_client import EmbeddingClient
from src.components.inference.mistral_inference import MistralInference
from src.core.architecture.index_retrieve import IndexerRetriever
from src.core.architecture.inference import Inference
from src.core.architecture.rag import RAG

from .dense_indexer_retriever import DenseIndexerRetriever


class DenseRAG(RAG):
    """Dense RAG using FAISS retrieval with pluggable embedder and inference.

    Defaults:
    - retrieval: `DenseIndexerRetriever` with the centralized embedding router
    - generation: `MistralInference`
    """

    Metadata = {
        "name": "DenseRAG",
        "description": "Dense retrieval + LLM inference with modular components.",
        "version": "1.0.0",
    }

    def __init__(
        self,
        *,
        chunk_size: int = 1024,
        top_k: int = 5,
        model: str = "mistral-medium",
        use_page_breaks: bool = True,
        embedder: EmbeddingClient | None = None,
        inference: Inference | None = None,
        indexer_retriever: IndexerRetriever | None = None,
        chunk_as_propositions_list: bool = False,
    ) -> None:
        chunker: BaselineChunker = (
            BaselineChunker(chunk_size=chunk_size, use_page_breaks=use_page_breaks)
            if not chunk_as_propositions_list
            else PropositionChunker()
        )
        indexer = indexer_retriever or DenseIndexerRetriever(top_k=top_k, embedder=embedder)
        infer = inference or MistralInference(model=model)
        super().__init__(chunker, indexer, infer)


__all__ = ["DenseRAG"]
