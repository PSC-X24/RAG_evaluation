"""Run a local DenseRAG smoke evaluation on a ViDoRe dataset.

This script forces local providers by default:
- Local embedding model (EmbeddingGemma)
- Local LLM model (Gemma 3 instruct) for generation and LLM-as-judge
"""

from __future__ import annotations

import argparse
import os
import sys
import time
from datetime import datetime
from pathlib import Path

project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root))

from src.core.models import RagDatasetAnswer, RagDatasetAnswers  # noqa: E402
from src.datasets.datasets_loader import load_dataset, load_documents_from_dataset  # noqa: E402
from src.evaluation.evaluator import evaluate_metrics_for_dataset  # noqa: E402
from src.evaluation.llm_as_judge import binary_score  # noqa: E402
from src.pipelines.dense_rag import DenseRAG  # noqa: E402


def parse_args() -> argparse.Namespace:
    """Parse CLI arguments.

    Returns:
        Parsed command-line arguments.
    """
    parser = argparse.ArgumentParser(description="Run local DenseRAG on a ViDoRe dataset and score with LLM judge.")
    parser.add_argument("--dataset", type=str, default="vidore_v3_hr", help="Dataset name to evaluate.")
    parser.add_argument("--k", type=int, default=5, help="Top-k retrieval depth.")
    parser.add_argument("--questions", type=int, default=1, help="Number of sampled questions.")
    parser.add_argument(
        "--max-documents",
        type=int,
        default=2,
        help="Maximum number of documents to index. Use <1 to keep all.",
    )
    parser.add_argument(
        "--refresh-cache",
        action="store_true",
        help="Force document reprocessing and re-embedding path.",
    )
    return parser.parse_args()


def run_local_dense_rag(
    *,
    dataset_name: str,
    top_k: int,
    questions_to_run: int,
    max_documents: int,
    refresh_cache: bool,
) -> None:
    """Run DenseRAG and LLM-as-judge scoring for sampled dataset questions.

    Args:
        dataset_name: ViDoRe dataset identifier.
        top_k: Number of retrieved chunks.
        questions_to_run: Number of sampled questions.
        max_documents: Maximum documents to index; values <1 keep all.
        refresh_cache: Whether to force document cache refresh.
    """
    # Ensure local providers are used by default for this script.
    os.environ.setdefault("EMBEDDING_PROVIDER", "local_gemma")
    os.environ.setdefault("LLM_PROVIDER", "local_gemma")
    os.environ.setdefault("LOCAL_LLM_MODEL", "google/gemma-3-4b-it")
    os.environ.setdefault("LOCAL_EMBEDDING_MODEL", "google/embeddinggemma-300M")

    start_time = time.perf_counter()
    dataset = load_dataset(dataset_name)
    if dataset is None:
        raise ValueError(f"Failed to load dataset: {dataset_name}")

    documents = load_documents_from_dataset(
        dataset_name=dataset_name,
        refresh_cache=refresh_cache,
        reference_resolver=None,
        proposition_extractor=None,
        use_legacy_pdf_parser=False,
        verbose=True,
    )
    if not documents:
        raise ValueError(f"No documents loaded for dataset: {dataset_name}")

    if max_documents >= 1:
        documents = documents[:max_documents]

    rag = DenseRAG(top_k=top_k)
    index_start = time.perf_counter()
    rag.initialize_from_documents(documents)
    index_time_s = time.perf_counter() - index_start

    sampled_questions = dataset.sample_question(m=questions_to_run)
    answers: dict[str, RagDatasetAnswer] = {}
    judge_model = os.getenv("LOCAL_LLM_MODEL", "google/gemma-3-4b-it")

    for question in sampled_questions:
        retrieved_chunks = rag.retrieved_chunks_for_prompt(question.question, top_k=top_k)
        retrieved_labels: list[str] = []
        for chunk in retrieved_chunks:
            retrieved_labels.extend(chunk.get_labels())

        answer_text = rag.answer_question(question.question, top_k=top_k)
        judge_score = binary_score(
            query=question.question,
            answer=answer_text,
            chunks=retrieved_chunks,
            llm=rag.inference.client,
            use_llm=True,
            model=judge_model,
        )

        answers[question.id] = RagDatasetAnswer(
            member_of_dataset=dataset_name,
            question_id=question.id,
            answer=answer_text,
            retrieved_chunks=retrieved_labels,
            relevant_chunks=question.relevant_chunks,
            k=top_k,
        )

        print("\n--- Question Result ---")
        print(f"question_id={question.id}")
        print(f"judge_model={judge_model}")
        print(f"judge_binary_score={judge_score:.3f}")
        print(f"question={question.question}")
        print(f"answer={answer_text}")

    rag_answers = RagDatasetAnswers(
        dataset_name=dataset_name,
        timestamp=datetime.now().isoformat(),
        answers=answers,
    )
    evaluate_metrics_for_dataset(rag_answers, verbose=True)

    total_time_s = time.perf_counter() - start_time
    print("\n=== DenseRAG Local Run Summary ===")
    print(f"dataset={dataset_name}")
    print(f"k={top_k}")
    print(f"questions={questions_to_run}")
    print(f"documents_indexed={len(documents)}")
    print(f"refresh_cache={refresh_cache}")
    print(f"index_time_s={index_time_s:.2f}")
    print(f"total_time_s={total_time_s:.2f}")


def main() -> None:
    """Script entry point."""
    args = parse_args()
    run_local_dense_rag(
        dataset_name=args.dataset,
        top_k=args.k,
        questions_to_run=args.questions,
        max_documents=args.max_documents,
        refresh_cache=args.refresh_cache,
    )


if __name__ == "__main__":
    main()
