"""High-level Mistral RAG composition using architecture abstractions.

Combines: BaselineChunker + MistralIndexerRetriever + MistralInference
and provides convenience helpers for dataset initialization similar to
the legacy `mistralRAG.old.py` implementation.
"""

from __future__ import annotations

import os
from typing import List

from src.architecture.RAG import RAG 
from src.baseline.mistralRAG.baselineChunker import BaselineChunker
from src.baseline.mistralRAG.mistralIndexerRetriever import MistralIndexerRetriever
from src.baseline.mistralRAG.mistralInference import MistralInference
from src.datasets.datasets import load_documents_from_dataset
from src.classes import RagDataset, RagDatasetAnswers, RagDatasetAnswer, RagQuestion, RagAnswer
from datetime import datetime


class MistralRAG(RAG):
    Metadata = {
        "name": "MistralRAG",
        "description": "Mistral RAG using Mistral embeddings + chat.",
        "version": "1.0.0",
    }

    def __init__(self, chunk_size: int = 2048, top_k: int = 5, model: str = "mistral-medium"):
        if "MISTRAL_API_KEY" not in os.environ:
            raise ValueError(
                "MISTRAL_API_KEY not set. Export MISTRAL_API_KEY or place it in a .env file."
            )
        api_key = os.environ["MISTRAL_API_KEY"]
        chunker = BaselineChunker(chunk_size=chunk_size)
        indexer = MistralIndexerRetriever(api_key=api_key, top_k=top_k)
        inference = MistralInference(api_key=api_key, model=model)
        super().__init__(chunker, indexer, inference)

    # Convenience initialization from dataset ---------------------------
    def create_index_from_dataset(self, dataset_name: str):
        documents = load_documents_from_dataset(dataset_name, verbose=False)
        if not documents:
            raise ValueError(f"No documents found for dataset '{dataset_name}'.")
        self.initialize_from_documents(documents)

    # Direct usage should call BaseRAG.answer_question(query: str) which
    # internally calls IndexerRetriever.retrieve and Inference.infer_from_chunks.


__all__ = ["MistralRAG"]
