"""High-level BM25 RAG composition."""

from __future__ import annotations

from typing import Any

from src.components.augmentation.hyde import HyDE
from src.components.chunking import BaselineChunker
from src.components.inference.mistral_inference import MistralInference
from src.core.architecture.query_augmenter import QueryAugmenter
from src.core.architecture.rag import RAG

from .bm25_indexer_retriever import BM25IndexerRetriever


class BM25RAG(RAG):
    """BM25 retrieval + LLM inference pipeline."""

    Metadata = {
        "name": "BM25RAG",
        "description": "Sparse BM25 retrieval + LLM inference with modular components.",
        "version": "1.0.0",
    }

    def __init__(
        self,
        *,
        chunk_size: int = 1024,
        top_k: int = 5,
        model: str = "mistral-medium",
        use_hyde: bool = False,
        chunking_strategy: str = "fixed_length",
        chunker_kwargs: dict[str, Any] | None = None,
        show_pbar: bool = True,
    ) -> None:
        """Initialize BM25 RAG.

        Args:
            chunk_size: Chunk size for baseline chunking.
            top_k: Number of retrieved chunks.
            model: LLM model identifier for generation.
            use_hyde: Whether to enable HyDE query augmentation.
            show_pbar: Whether to display progress bars.
        """
        query_augmenter: QueryAugmenter | None = HyDE() if use_hyde else None
        chunker = BaselineChunker(
            chunk_size=chunk_size,
            strategy=chunking_strategy,
            **(chunker_kwargs or {}),
        )
        indexer = BM25IndexerRetriever(top_k=top_k)
        inference = MistralInference(model=model)
        super().__init__(chunker, indexer, inference, query_augmenter=query_augmenter, show_pbar=show_pbar)
