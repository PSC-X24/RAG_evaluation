#!/usr/bin/python3

from src.datasets.datasets import load_dataset
from src.baseline.mistralRAG import MistralRAG
from src.utils.display import display_rag_demo_results
from src.evaluation.evaluator import evaluate_metrics_for_dataset

if __name__ == "__main__":

    rag = MistralRAG(k=3)

    rag.create_index_from_dataset("paulgrahamQA")

    dataset = load_dataset("paulgrahamQA")
    answers = rag.retrieve_dataset(dataset)

    display_rag_demo_results(dataset, answers)

    evaluate_metrics_for_dataset(answers)
