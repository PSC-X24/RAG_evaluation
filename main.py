#!/usr/bin/python3

from src.baseline.E2graph_IndexerRetriever.E2graphRAG import E2GraphRAG
from src.baseline.mistralRAG import MistralRAG
from src.datasets.datasets import load_dataset, load_documents_from_dataset
from src.evaluation.evaluator import evaluate_metrics_for_dataset

if __name__ == "__main__":
    rag = E2GraphRAG()

    documents = load_documents_from_dataset("paulgrahamQA")
    rag.initialize_from_documents(documents)
    dataset = load_dataset("paulgrahamQA")
    answers = rag.retrieve_dataset(dataset)

    evaluate_metrics_for_dataset(answers)
