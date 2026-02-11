#!/usr/bin/python3

from os import getenv

from dotenv import load_dotenv

from src.baseline.E2graph_IndexerRetriever.E2graphRAG import E2GraphRAG
from src.baseline.mistralRAG import MistralRAG
from src.datasets.datasets import load_dataset, load_documents_from_dataset
from src.evaluation.evaluator import evaluate_metrics_for_dataset
from src.extensions.query_augmentations.HyDE import HyDE

if __name__ == "__main__":
    rag = E2GraphRAG()

    documents = load_documents_from_dataset("paulgrahamQA")
    rag.initialize_from_documents(documents, authorize_cache_recycling=True)
    # Fake test of the RAG on a custom prompt:
    question = "What is the main idea of the essay 'Hackers and Painters' by Paul Graham?"
    chunks = rag.retrieved_chunks_for_prompt(question, top_k=3)
    for i, chunk in enumerate(chunks):
        print(f"--- Retrieved Chunk {i + 1} ---")
        print(chunk.content)
        print()
    # dataset = load_dataset("paulgrahamQA")
    # answers = rag.retrieve_dataset(dataset)

    # evaluate_metrics_for_dataset(answers)
