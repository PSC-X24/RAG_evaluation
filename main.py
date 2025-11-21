#!/usr/bin/python3

from src.datasets.datasets import load_dataset
from src.baseline.mistralRAG import MistralRAG
from src.evaluation.evaluator import evaluate_metrics_for_dataset

if __name__ == "__main__":
    rag = MistralRAG(top_k=3)

    rag.create_index_from_dataset("paulgrahamQA")

    dataset = load_dataset("paulgrahamQA")
    answers = rag.retrieve_dataset(dataset)

    evaluate_metrics_for_dataset(answers)
