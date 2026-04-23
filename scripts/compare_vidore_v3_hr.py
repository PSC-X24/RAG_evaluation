"""Compare DenseRAG vs E2GraphRAG on ViDoRe v3 HR."""

from __future__ import annotations

import argparse
import gc
import os
import sys
from dataclasses import dataclass
from pathlib import Path
from statistics import mean
from typing import Any

from rich.console import Console
from rich.panel import Panel
from rich.table import Table
from tqdm import tqdm

project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root))

from src.core.architecture.chunking import Chunk  # noqa: E402
from src.core.models import RagDatasetAnswer  # noqa: E402
from src.datasets import VidoreV3Hr  # noqa: E402
from src.evaluation.evaluator import RetrievalMetricsEvaluator  # noqa: E402
from src.evaluation.llm_as_judge import (  # noqa: E402
    answer_correctness_score,
    binary_score,
)
from src.pipelines.dense_rag import DenseRAG  # noqa: E402
from src.pipelines.e2graph_rag import E2GraphRAG  # noqa: E402


@dataclass
class PerQuestionMetrics:
    """Per-question metrics for one pipeline."""

    question_id: str
    question_text: str
    precision: float
    recall: float
    f1: float
    ndcg: float
    mrr: float
    map_score: float
    hit_rate: float
    r_precision: float
    judge_ctx: float
    judge_ans: float


def shorten_text(text: str, limit: int = 260) -> str:
    """Return a compact single-line preview for terminal display.

    Args:
        text: Raw chunk or question text.
        limit: Maximum character length before truncation.

    Returns:
        Whitespace-normalized string, truncated with ``...`` when needed.
    """
    normalized = " ".join(text.split())
    if len(normalized) <= limit:
        return normalized
    return normalized[: limit - 1] + "..."


def _judge_model_id(rag: Any) -> str:
    """Return the chat model name used for LLM-as-judge calls.

    Prefers ``rag.inference.model``, then ``LOCAL_LLM_MODEL`` / ``LLM_MODEL`` env vars.

    Args:
        rag: Initialized RAG instance with an ``inference`` object.

    Returns:
        Model identifier string passed to the LLM client.
    """
    inference = getattr(rag, "inference", None)
    if inference is not None:
        model = getattr(inference, "model", None)
        if model:
            return str(model)
    return (
        os.environ.get("LOCAL_LLM_MODEL")
        or os.environ.get("LLM_MODEL")
        or "mistral-medium"
    )


def _llm_client(rag: Any) -> Any:
    """Return the LLM client used by the RAG inference layer.

    Args:
        rag: Initialized RAG instance.

    Returns:
        Client exposing ``chat.complete`` (same as generation).

    Raises:
        ValueError: If inference or client is missing.
    """
    inference = getattr(rag, "inference", None)
    if inference is None:
        raise ValueError("RAG has no inference component")
    client = getattr(inference, "client", None)
    if client is None:
        raise ValueError("RAG inference has no client for LLM-as-judge")
    return client


def build_dataset_answer(
    question: Any,
    retrieved_chunks: list[Chunk],
    generated_answer: str,
    top_k: int,
) -> RagDatasetAnswer:
    """Build a ``RagDatasetAnswer`` with aligned labels and chunk text.

    Uses the first label per chunk (empty string if none), matching the pipeline
    convention in ``RAG.retrieve_dataset``.

    Args:
        question: Dataset question with id, answer, and relevant_chunks fields.
        retrieved_chunks: Retrieved chunks from the RAG index.
        generated_answer: Model answer from ``infer_from_chunks``.
        top_k: Nominal retrieval depth for metrics.

    Returns:
        Answer object ready for ``RetrievalMetricsEvaluator.evaluate``.
    """
    retrieved_labels: list[str] = []
    retrieved_contents: list[str] = []
    for chunk in retrieved_chunks:
        labels = chunk.get_labels()
        retrieved_labels.append(labels[0] if labels else "")
        retrieved_contents.append(chunk.get_content())

    return RagDatasetAnswer(
        member_of_dataset=str(getattr(question, "member_of_dataset", "vidore_v3_hr")),
        question_id=question.id,
        answer=generated_answer,
        retrieved_chunks=retrieved_labels,
        retrieved_chunks_content=retrieved_contents,
        relevant_chunks=list(question.relevant_chunks),
        k=top_k,
    )


def _f(value: float) -> str:
    """Format a metric value with three decimals.

    Args:
        value: Metric value.

    Returns:
        String formatted with three decimal places.
    """
    return f"{value:.3f}"


def _highlight_best(dense_value: float, e2_value: float) -> tuple[str, str]:
    """Format aggregate cells and color the best score in orange.

    Args:
        dense_value: DenseRAG metric value.
        e2_value: E2GraphRAG metric value.

    Returns:
        Tuple of Rich-formatted strings for Dense and E2 values.
    """
    dense_cell = _f(dense_value)
    e2_cell = _f(e2_value)
    if dense_value > e2_value:
        dense_cell = f"[orange3]{dense_cell}[/orange3]"
    elif e2_value > dense_value:
        e2_cell = f"[orange3]{e2_cell}[/orange3]"
    else:
        dense_cell = f"[orange3]{dense_cell}[/orange3]"
        e2_cell = f"[orange3]{e2_cell}[/orange3]"
    return dense_cell, e2_cell


def _clear_cuda_between_dense_and_e2graph(dense_rag: Any) -> None:
    """Drop the dense pipeline and free CUDA allocator cache before E2Graph indexing.

    After dense retrieval metrics are computed, the embedding model is no longer needed.
    Releasing it avoids competing with the local LLM used for the E2Graph summary tree.

    Args:
        dense_rag: DenseRAG instance to dispose of (caller must not use it afterward).
    """
    del dense_rag
    gc.collect()
    try:
        import torch

        if torch.cuda.is_available():
            torch.cuda.synchronize()
            torch.cuda.empty_cache()
    except ImportError:
        pass


def _set_default_env() -> None:
    """Set default model environment values if missing."""
    os.environ.setdefault("EMBEDDING_PROVIDER", "local_gemma")
    os.environ.setdefault("LOCAL_EMBEDDING_MODEL", "google/embeddinggemma-300M")
    # Use Azure chat by default for this comparison to avoid local-GPU LLM OOMs.
    os.environ.setdefault("LLM_PROVIDER", "azure")
    os.environ.setdefault("AZURE_MISTRALAI_MODEL", "mistral-medium")


def _build_e2graph_rag(*, show_pbar: bool = True) -> E2GraphRAG:
    """Build E2GraphRAG with the same settings as the debug script.

    Args:
        show_pbar: When ``False``, tqdm bars are disabled for indexing and eval loops.

    Returns:
        Configured E2GraphRAG instance.
    """
    return E2GraphRAG(
        cache_folder_name=".cache/notebooks/e2graph_debug_vidore_v3_hr",
        summary_tree_clustering_strategy="document",
        use_hyde_dense=False,
        retrieval_start="local",
        use_legacy_query=False,
        use_bm25_support_path_retrieval=False,
        use_reworked_occurrence_scoring=False,
        chunk_as_propositions_list=False,
        show_pbar=show_pbar,
    )


def _evaluate_pipeline(
    rag: Any,
    dataset: VidoreV3Hr,
    questions: list[Any],
    top_k: int,
    *,
    progress_desc: str = "Evaluating questions",
) -> list[PerQuestionMetrics]:
    """Evaluate one RAG pipeline on a fixed question list.

    Args:
        rag: Initialized RAG object.
        dataset: Dataset used for evaluation.
        questions: Shared sampled questions for fair comparison.
        top_k: Retrieval depth.
        progress_desc: Label for the tqdm progress bar.

    Returns:
        List of per-question metric objects.
    """
    evaluator = RetrievalMetricsEvaluator()
    llm = _llm_client(rag)
    judge_model = _judge_model_id(rag)
    rows: list[PerQuestionMetrics] = []

    show_pbar = getattr(rag, "show_pbar", True)
    for question in tqdm(
        questions,
        desc=progress_desc,
        unit="q",
        disable=not show_pbar,
    ):
        retrieved_chunks = rag.retrieved_chunks_for_prompt(question.question, top_k=top_k)
        generated = rag.inference.infer_from_chunks(question.question, retrieved_chunks)

        ds_answer = build_dataset_answer(question, retrieved_chunks, generated, top_k)
        evaluator.evaluate(ds_answer)
        scores = ds_answer.scores
        if scores is None:
            raise RuntimeError("Missing retrieval scores after evaluation")

        judge_ctx = binary_score(
            question.question,
            generated,
            retrieved_chunks,
            llm=llm,
            use_llm=True,
            model=judge_model,
        )
        judge_ans = answer_correctness_score(
            question.question,
            generated,
            question.answer,
            llm=llm,
            use_llm=True,
            model=judge_model,
        )

        rows.append(
            PerQuestionMetrics(
                question_id=question.id,
                question_text=question.question,
                precision=scores.precision,
                recall=scores.recall,
                f1=scores.f1,
                ndcg=scores.ndcg,
                mrr=scores.mrr,
                map_score=scores.map,
                hit_rate=scores.hit_rate,
                r_precision=scores.r_precision,
                judge_ctx=judge_ctx,
                judge_ans=judge_ans,
            )
        )

    return rows


def _aggregate(rows: list[PerQuestionMetrics]) -> dict[str, float]:
    """Compute mean metrics across questions.

    Args:
        rows: Per-question metric rows.

    Returns:
        Mapping from metric name to mean score.
    """
    if not rows:
        return {}
    return {
        "precision": mean([r.precision for r in rows]),
        "recall": mean([r.recall for r in rows]),
        "f1": mean([r.f1 for r in rows]),
        "ndcg": mean([r.ndcg for r in rows]),
        "mrr": mean([r.mrr for r in rows]),
        "map": mean([r.map_score for r in rows]),
        "hit_rate": mean([r.hit_rate for r in rows]),
        "r_precision": mean([r.r_precision for r in rows]),
        "judge_ctx": mean([r.judge_ctx for r in rows]),
        "judge_ans": mean([r.judge_ans for r in rows]),
    }


def _render_per_question_table(
    console: Console,
    dense_rows: list[PerQuestionMetrics],
    e2_rows: list[PerQuestionMetrics],
) -> None:
    """Render side-by-side per-question comparison table."""
    table = Table(title="Per-question comparison (Dense vs E2Graph)", header_style="bold cyan")
    table.add_column("#", style="bold", width=3)
    table.add_column("Question", overflow="fold", width=40)
    table.add_column("Q id", width=12)
    table.add_column("Dense nDCG", justify="right")
    table.add_column("E2 nDCG", justify="right")
    table.add_column("Dense MRR", justify="right")
    table.add_column("E2 MRR", justify="right")
    table.add_column("Dense Judge ctx", justify="right")
    table.add_column("E2 Judge ctx", justify="right")
    table.add_column("Dense Judge ans", justify="right")
    table.add_column("E2 Judge ans", justify="right")

    for idx, (d_row, e_row) in enumerate(zip(dense_rows, e2_rows), start=1):
        table.add_row(
            str(idx),
            shorten_text(d_row.question_text, 80),
            d_row.question_id,
            _f(d_row.ndcg),
            _f(e_row.ndcg),
            _f(d_row.mrr),
            _f(e_row.mrr),
            _f(d_row.judge_ctx),
            _f(e_row.judge_ctx),
            _f(d_row.judge_ans),
            _f(e_row.judge_ans),
        )

    console.print(table)


def _render_aggregate_table(
    console: Console,
    dense_agg: dict[str, float],
    e2_agg: dict[str, float],
) -> None:
    """Render metric-by-metric aggregate comparison table."""
    table = Table(title="Aggregate metric means", header_style="bold magenta")
    table.add_column("Metric", style="bold")
    table.add_column("DenseRAG", justify="right")
    table.add_column("E2GraphRAG", justify="right")
    table.add_column("Delta (E2 - Dense)", justify="right")

    metric_order = [
        ("precision", "Precision@k"),
        ("recall", "Recall@k"),
        ("f1", "F1"),
        ("ndcg", "nDCG"),
        ("mrr", "MRR"),
        ("map", "mAP"),
        ("hit_rate", "Hit rate"),
        ("r_precision", "R-precision"),
        ("judge_ctx", "Judge ctx"),
        ("judge_ans", "Judge ans"),
    ]
    for key, label in metric_order:
        d = dense_agg[key]
        e = e2_agg[key]
        dense_cell, e2_cell = _highlight_best(d, e)
        table.add_row(label, dense_cell, e2_cell, _f(e - d))

    console.print(table)
    console.print(
        "[dim]Judge ctx: retrieved context supports generated answer (binary). "
        "Judge ans: generated answer matches expected answer (binary).[/dim]"
    )


def main() -> None:
    """Run side-by-side Dense vs E2Graph comparison on ViDoRe v3 HR."""
    parser = argparse.ArgumentParser(description="Compare DenseRAG vs E2GraphRAG on ViDoRe v3 HR.")
    parser.add_argument(
        "--no-progress",
        action="store_true",
        help="Disable tqdm progress bars (script loop and RAG indexing).",
    )
    args = parser.parse_args()
    show_pbar = not args.no_progress

    _set_default_env()
    console = Console()
    top_k = int(os.environ.get("VIDORE_V3_HR_TOP_K", "5"))
    show_first_n = min(5, max(0, int(os.environ.get("VIDORE_V3_HR_SHOW_FIRST", "5"))))

    dataset = VidoreV3Hr(root="data", download=True, force_download=False)
    all_questions = list(dataset.questions.values())
    if not all_questions:
        console.print("[red]No questions available to evaluate.[/red]")
        return
    shown_questions = all_questions[:show_first_n]

    question_ids = ", ".join(q.id for q in shown_questions) if shown_questions else "(none)"
    console.print(
        Panel.fit(
            f"[bold]Dataset:[/bold] {dataset.dataset_name}\n"
            f"[bold]Evaluated questions:[/bold] {len(all_questions)} (full dataset)\n"
            f"[bold]Questions shown:[/bold] first {len(shown_questions)}\n"
            f"[bold]Shown question ids:[/bold] {question_ids}\n"
            f"[bold]top_k:[/bold] {top_k}",
            title="ViDoRe v3 HR RAG Comparison",
            border_style="cyan",
        )
    )

    dense_rag = DenseRAG(top_k=top_k, show_pbar=show_pbar)
    dense_rag.initialize_from_dataset(dataset)
    dense_rows = _evaluate_pipeline(
        dense_rag, dataset, all_questions, top_k, progress_desc="DenseRAG: eval"
    )

    _clear_cuda_between_dense_and_e2graph(dense_rag)

    e2_rag = _build_e2graph_rag(show_pbar=show_pbar)
    e2_rag.initialize_from_dataset(dataset)
    e2_rows = _evaluate_pipeline(
        e2_rag, dataset, all_questions, top_k, progress_desc="E2GraphRAG: eval"
    )

    console.print()
    _render_per_question_table(console, dense_rows[:show_first_n], e2_rows[:show_first_n])
    console.print()
    _render_aggregate_table(console, _aggregate(dense_rows), _aggregate(e2_rows))


if __name__ == "__main__":
    main()
