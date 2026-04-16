"""Smoke test for DenseRAG on one dataset."""

from __future__ import annotations

import argparse
from datetime import datetime

from src.core.models import RagDatasetAnswer, RagDatasetAnswers
from src.datasets.datasets_loader import load_dataset, load_documents_from_dataset
from src.evaluation.evaluator import evaluate_metrics_for_dataset
from src.pipelines.dense_rag import DenseRAG


def run_smoke_test(dataset_name: str, questions_to_run: int, top_k: int) -> None:
    """Run a minimal end-to-end DenseRAG test on a dataset."""
    dataset = load_dataset(dataset_name)
    if dataset is None:
        raise ValueError(f"Failed to load dataset: {dataset_name}")

    documents = load_documents_from_dataset(
        dataset_name=dataset_name,
        refresh_cache=False,
        reference_resolver=None,
        proposition_extractor=None,
        use_legacy_pdf_parser=False,
        verbose=True,
    )
    if not documents:
        raise ValueError(f"No documents loaded for dataset: {dataset_name}")

    rag = DenseRAG(top_k=top_k)
    rag.initialize_from_documents(documents)

    sampled_questions = dataset.sample_question(k=questions_to_run)
    answers = {}
    for question in sampled_questions:
        retrieved_chunks = rag.retrieved_chunks_for_prompt(question.question, top_k=top_k)
        retrieved_labels: list[str] = []
        for chunk in retrieved_chunks:
            retrieved_labels.extend(chunk.get_labels())

        answer_text = rag.answer_question(question.question, top_k=top_k)
        answers[question.id] = RagDatasetAnswer(
            member_of_dataset=dataset_name,
            question_id=question.id,
            answer=answer_text,
            retrieved_chunks=retrieved_labels,
            relevant_chunks=question.relevant_chunks,
            k=top_k,
        )

    rag_answers = RagDatasetAnswers(
        dataset_name=dataset_name,
        timestamp=datetime.now().isoformat(),
        answers=answers,
    )
    evaluate_metrics_for_dataset(rag_answers, verbose=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", type=str, required=True, help="Dataset name, e.g. vidore_v3_hr")
    parser.add_argument("--questions", type=int, default=1, help="Number of random questions to run")
    parser.add_argument("--top-k", type=int, default=4, help="Top-k chunks for retrieval")
    args = parser.parse_args()
    run_smoke_test(dataset_name=args.dataset, questions_to_run=args.questions, top_k=args.top_k)
