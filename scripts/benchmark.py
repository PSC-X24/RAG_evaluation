"""Benchmark DenseRAG across selected ViDoRe v3 datasets and k values.

This script runs a retrieval-oriented benchmark on:
- vidore_v3_computer_science
- vidore_v3_hr
- vidore_v3_industrial

For each dataset, it evaluates DenseRAG with k in {3, 5, 7}, computes retrieval
metrics with the project evaluator, and prints per-run plus aggregated results.
"""

from __future__ import annotations

import argparse
import sys
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from time import perf_counter
from typing import Any

from tqdm import tqdm

project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root))

from src.core.models import RagDatasetAnswer, RagDatasetAnswers, SourceDocument  # noqa: E402
from src.datasets import VidoreV3Hr, load_documents_from_dataset  # noqa: E402
from src.evaluation.evaluator import evaluate_metrics_for_dataset  # noqa: E402
from src.pipelines.dense_rag import DenseRAG  # noqa: E402

METRIC_NAMES: tuple[str, ...] = (
    "precision",
    "recall",
    "f1",
    "ndcg",
    "mrr",
    "map",
    "hit_rate",
    "r_precision",
)


@dataclass
class BenchmarkRunResult:
    """Container for one dataset/k benchmark outcome.

    Attributes:
        dataset_name: Dataset identifier.
        top_k: Retrieval depth used in DenseRAG.
        n_questions: Number of evaluated questions.
        elapsed_seconds: End-to-end elapsed runtime for this run.
        metrics: Mean retrieval metrics across questions.
    """

    dataset_name: str
    top_k: int
    n_questions: int
    elapsed_seconds: float
    metrics: dict[str, float]


def _limit_documents_to_first_pages(documents: list[SourceDocument], max_pages: int) -> list[SourceDocument]:
    """Limit each document to at most ``max_pages`` pages.

    Args:
        documents: Original source documents.
        max_pages: Maximum number of pages per document. Values < 1 keep all pages.

    Returns:
        Possibly truncated documents list.
    """
    if max_pages < 1:
        return documents

    limited_docs: list[SourceDocument] = []
    for doc in documents:
        if not doc.pages_content:
            limited_docs.append(doc)
            continue
        pages = doc.pages_content[:max_pages]
        limited_docs.append(
            SourceDocument(
                id=doc.id,
                title=doc.title,
                extension=doc.extension,
                complete_content="\n".join(pages),
                description=doc.description,
                labels=doc.labels,
                pages_content=pages,
                metadata=doc.metadata,
            )
        )
    return limited_docs


def _build_dataset_answers(
    dataset_obj: Any,
    top_k: int,
    questions_to_run: int,
    max_documents: int,
    max_pages: int,
    *,
    show_pbar: bool = True,
) -> RagDatasetAnswers:
    """Run DenseRAG for one dataset/k and return answer objects.

    Args:
        dataset_obj: Loaded dataset object (ViDoRe dataset class instance).
        top_k: Number of chunks to retrieve.
        questions_to_run: Number of sampled questions.
        max_documents: Maximum number of source docs for indexing. Values < 1 keep all.
        max_pages: Maximum pages per document. Values < 1 keep all.

    Returns:
        RagDatasetAnswers populated with retrieved and relevant chunks.
    """
    dataset_name = dataset_obj.dataset_name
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

    if max_documents >= 1:
        documents = documents[:max_documents]
    documents = _limit_documents_to_first_pages(documents, max_pages=max_pages)

    rag = DenseRAG(top_k=top_k, show_pbar=show_pbar)
    rag.initialize_from_documents(documents)

    sampled_questions = dataset_obj.sample_question(m=questions_to_run)
    answers: dict[str, RagDatasetAnswer] = {}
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

    return RagDatasetAnswers(
        dataset_name=dataset_name,
        timestamp=datetime.now().isoformat(),
        answers=answers,
    )


def _mean_metrics(rag_answers: RagDatasetAnswers) -> dict[str, float]:
    """Compute mean retrieval metrics from scored answers.

    Args:
        rag_answers: Answer bundle with per-answer ``scores`` already evaluated.

    Returns:
        Dictionary of average metric values.
    """
    summary = {name: 0.0 for name in METRIC_NAMES}
    total = len(rag_answers.answers)
    if total == 0:
        return summary

    for answer in rag_answers.answers.values():
        if answer.scores is None:
            continue
        for metric_name in METRIC_NAMES:
            summary[metric_name] += float(getattr(answer.scores, metric_name, 0.0) or 0.0)

    return {metric_name: metric_value / total for metric_name, metric_value in summary.items()}


def _print_run_result(result: BenchmarkRunResult) -> None:
    """Print one benchmark run result in a compact format.

    Args:
        result: Single run result with timing and retrieval metrics.
    """
    metrics = " | ".join(f"{name}={result.metrics[name]:.3f}" for name in METRIC_NAMES)
    print(
        f"[method=DenseRAG] [{result.dataset_name}] k={result.top_k} "
        f"q={result.n_questions} time={result.elapsed_seconds:.2f}s | {metrics}"
    )


def _print_benchmark_config(
    *,
    questions: int,
    max_documents: int,
    max_pages: int,
    datasets: list[Any],
    k_values: list[int],
) -> None:
    """Print benchmark method and runtime configuration.

    Args:
        questions: Number of sampled questions per run.
        max_documents: Maximum indexed documents per run.
        max_pages: Maximum pages per document.
        datasets: Dataset objects included in the benchmark.
        k_values: Retrieval depth values.
    """
    dataset_names = ", ".join(dataset.dataset_name for dataset in datasets)
    k_values_str = ", ".join(str(k) for k in k_values)
    print("=== DenseRAG Benchmark Configuration ===")
    print("method: DenseRAG")
    print(f"datasets: {dataset_names}")
    print(f"k_values: {k_values_str}")
    print(f"questions_per_run: {questions}")
    print(f"max_documents: {max_documents}")
    print(f"max_pages: {max_pages}")
    print("")


def _print_global_summary(results: list[BenchmarkRunResult]) -> None:
    """Print aggregate benchmark summary across all runs.

    Args:
        results: List of completed run results.
    """
    if not results:
        return

    mean_metrics = {name: 0.0 for name in METRIC_NAMES}
    total_time = 0.0
    for result in results:
        total_time += result.elapsed_seconds
        for metric_name in METRIC_NAMES:
            mean_metrics[metric_name] += result.metrics[metric_name]

    runs_count = len(results)
    mean_metrics = {k: v / runs_count for k, v in mean_metrics.items()}

    print("\n=== Benchmark Summary ===")
    print(f"Runs: {runs_count}")
    print(f"Total runtime: {total_time:.2f}s")
    print(f"Mean runtime/run: {total_time / runs_count:.2f}s")
    print("Global mean retrieval metrics:")
    for metric_name in METRIC_NAMES:
        print(f"  - {metric_name}: {mean_metrics[metric_name]:.3f}")


def parse_args() -> argparse.Namespace:
    """Parse CLI arguments for benchmark execution.

    Returns:
        Parsed namespace.
    """
    parser = argparse.ArgumentParser(description="DenseRAG benchmark on ViDoRe subsets.")
    parser.add_argument(
        "--questions",
        type=int,
        default=1,
        help="Number of random questions per dataset/k run.",
    )
    parser.add_argument(
        "--max-documents",
        type=int,
        default=2,
        help="Maximum number of indexed documents per run. Use <1 for all.",
    )
    parser.add_argument(
        "--max-pages",
        type=int,
        default=2,
        help="Maximum pages per document. Use <1 for all pages.",
    )
    parser.add_argument(
        "--no-progress",
        action="store_true",
        help="Disable tqdm progress bars.",
    )
    return parser.parse_args()


def main() -> None:
    """Entry point for the DenseRAG ViDoRe benchmark."""
    args = parse_args()
    _run_benchmark(args, show_pbar=not args.no_progress)


def _run_benchmark(args: argparse.Namespace, *, show_pbar: bool = True) -> None:
    """Run benchmark loops for each dataset and k value."""
    datasets = [
        # VidoreV3ComputerScience(root="data", download=True, force_download=False),
        VidoreV3Hr(root="data", download=True, force_download=False),
        # VidoreV3Industrial(root="data", download=True, force_download=False),
    ]
    k_values = [3, 5, 7]
    _print_benchmark_config(
        questions=args.questions,
        max_documents=args.max_documents,
        max_pages=args.max_pages,
        datasets=datasets,
        k_values=k_values,
    )

    total_runs = len(datasets) * len(k_values)
    progress = tqdm(
        total=total_runs,
        desc="DenseRAG benchmark",
        unit="run",
        dynamic_ncols=True,
        disable=not show_pbar,
    )
    results: list[BenchmarkRunResult] = []

    for dataset in datasets:
        for top_k in k_values:
            progress.set_description(f"DenseRAG {dataset.dataset_name} k={top_k}")
            run_start = perf_counter()
            rag_answers = _build_dataset_answers(
                dataset_obj=dataset,
                top_k=top_k,
                questions_to_run=args.questions,
                max_documents=args.max_documents,
                max_pages=args.max_pages,
                show_pbar=show_pbar,
            )
            # This computes retrieval metrics using each answer's k value.
            evaluate_metrics_for_dataset(rag_answers, verbose=False)
            metrics = _mean_metrics(rag_answers)
            elapsed = perf_counter() - run_start
            result = BenchmarkRunResult(
                dataset_name=dataset.dataset_name,
                top_k=top_k,
                n_questions=len(rag_answers.answers),
                elapsed_seconds=elapsed,
                metrics=metrics,
            )
            results.append(result)
            _print_run_result(result)
            progress.update(1)

    progress.close()
    _print_global_summary(results)


if __name__ == "__main__":
    main()
