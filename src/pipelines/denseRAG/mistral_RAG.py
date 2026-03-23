"""High-level Mistral RAG composition using architecture abstractions.

Combines: BaselineChunker + MistralIndexerRetriever + MistralInference
and provides convenience helpers for dataset initialization similar to
the legacy `mistralRAG.old.py` implementation.
"""

from __future__ import annotations

import os
from datetime import datetime
from pathlib import Path

from typing import TYPE_CHECKING

from dotenv import load_dotenv

from src.architecture.RAG import RAG
from src.classes import Document
from src.datasets.datasets import load_documents_from_dataset
from src.pipelines.baselineChunker import BaselineChunker
from src.pipelines.denseRAG.mistral_IndexerRetriever import MistralIndexerRetriever
from src.pipelines.mistralInference import MistralInference

if TYPE_CHECKING:
    from src.extensions.ReferenceResolver import ReferenceResolver


class MistralRAG(RAG):
    """Mistral RAG implementation using BaselineChunker, MistralIndexerRetriever, and MistralInference."""

    Metadata = {
        "name": "MistralRAG",
        "description": "Mistral RAG using Mistral embeddings + chat.",
        "version": "1.0.0",
    }

    def __init__(
        self,
        chunk_size: int = 2048,
        top_k: int = 5,
        model: str = "mistral-medium",
        reference_resolver: ReferenceResolver | None = None,
    ):
        load_dotenv()
        api_key = os.getenv("MISTRAL_API_KEY")

        if not api_key:
            raise ValueError("MISTRAL_API_KEY not set. Export MISTRAL_API_KEY or place it in a .env file.")
        chunker: BaselineChunker = BaselineChunker(chunk_size=chunk_size)
        indexer: MistralIndexerRetriever = MistralIndexerRetriever(api_key=api_key, top_k=top_k)
        inference: MistralInference = MistralInference(api_key=api_key, model=model)
        super().__init__(chunker, indexer, inference, reference_resolver=reference_resolver)

    # Convenience initialization from dataset ---------------------------
    # USE DIRECTLY initialize_from_documents, run "load_documents_from_dataset" outside of the RAG logic
    """def create_index_from_dataset(self, dataset_name: str):
        documents = load_documents_from_dataset(dataset_name, verbose=False)
        if not documents:
            raise ValueError(f"No documents found for dataset '{dataset_name}'.")
        self.initialize_from_documents(documents)"""

    # Direct usage should call BaseRAG.answer_question(query: str) which
    # internally calls IndexerRetriever.retrieve and Inference.infer_from_chunks.


__all__ = ["MistralRAG"]

if __name__ == "__main__":
    # Example usage
    rag = MistralRAG(chunk_size=2048, top_k=5, model="mistral-medium")
    start_time = datetime.now()
    try:
        # rag.create_index_from_dataset("financeQA")
        documents = load_documents_from_dataset("financeQA", verbose=False)
        rag.initialize_from_documents(documents)
    except (FileNotFoundError, ValueError):
        dummy_path = Path("tests/dummy_data.txt")
        if dummy_path.exists():
            dummy_text = dummy_path.read_text(encoding="utf-8")
            fallback_source = str(dummy_path)
        else:
            dummy_text = (
                "The solar system consists of the Sun and the celestial bodies that orbit it,"
                " including planets, their moons, and smaller objects like asteroids and comets."
            )
            fallback_source = "inline default text"
        fallback_doc = Document(
            id=0,
            title=dummy_path.stem,
            extension=dummy_path.suffix or ".txt",
            complete_content=dummy_text,
            description="Fallback dummy document for local runs",
            labels=[],
            pages_content=[dummy_text],
        )
        rag.initialize_from_documents([fallback_doc])  # type: ignore
        print(f"Loaded fallback document from {fallback_source} for indexing.")
    end_time = datetime.now()
    print(f"Indexing completed in {end_time - start_time}")

    question = "What is the main topic of the documents?"
    answer = rag.answer_question(question)
    print(f"Q: {question}\nA: {answer}")
