"""Shared display and evaluation helpers for Paul Graham RAG debug scripts."""

from __future__ import annotations

import os
from typing import Any

from rich.console import Console
from rich.panel import Panel
from rich.table import Table

from src.core.architecture.chunking import Chunk
from src.core.models import RagDataset, RagDatasetAnswer, RagDatasetQuestion
from src.evaluation.evaluator import RetrievalMetricsEvaluator
from src.evaluation.llm_as_judge import answer_correctness_score, binary_score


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
    question: RagDatasetQuestion,
    dataset: RagDataset,
    retrieved_chunks: list[Chunk],
    generated_answer: str,
    top_k: int,
) -> RagDatasetAnswer:
    """Build a ``RagDatasetAnswer`` with aligned labels and chunk text.

    Uses the first label per chunk (empty string if none), matching the pipeline
    convention in ``RAG.retrieve_dataset``.

    Args:
        question: Dataset question (ids, gold labels, expected answer).
        dataset: Parent dataset (for ``dataset_name``).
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
        member_of_dataset=dataset.dataset_name,
        question_id=question.id,
        answer=generated_answer,
        retrieved_chunks=retrieved_labels,
        retrieved_chunks_content=retrieved_contents,
        relevant_chunks=list(question.relevant_chunks),
        k=top_k,
    )


def _format_scores_row(
    question: RagDatasetQuestion,
    rank: int,
    ds_answer: RagDatasetAnswer,
    judge_support: float,
    judge_answer_ok: float,
) -> list[str]:
    """Format one Rich table row for retrieval scores and judge outputs."""
    scores = ds_answer.scores
    if scores is None:
        raise RuntimeError("Scores missing after RetrievalMetricsEvaluator.evaluate")

    def f(x: float) -> str:
        return f"{x:.3f}"

    return [
        str(rank),
        shorten_text(question.question, 48),
        shorten_text(question.id, 14),
        f(scores.precision),
        f(scores.recall),
        f(scores.f1),
        f(scores.ndcg),
        f(scores.mrr),
        f(scores.map),
        f(scores.hit_rate),
        f(scores.r_precision),
        f(judge_support),
        f(judge_answer_ok),
    ]


def run_paul_graham_debug(
    *,
    console: Console,
    panel_title: str,
    dataset: RagDataset,
    rag: Any,
    top_k: int,
    num_questions: int,
) -> None:
    """Print per-question chunk tables and one summary metrics table.

    For each sampled question, runs retrieval, generation, ``RetrievalMetricsEvaluator``
    (precision, recall, F1, nDCG, MRR, mAP, hit rate, R-precision), and two LLM judges:
    context support for the generated answer, and binary answer correctness vs. dataset
    gold text.

    Args:
        console: Rich console for output.
        panel_title: Title shown on each question panel.
        dataset: Loaded Paul Graham (or compatible) dataset.
        rag: Initialized Dense or E2Graph RAG instance.
        top_k: Retrieval depth.
        num_questions: Number of random questions to sample (``dataset.sample_question``).
    """
    questions = dataset.sample_question(m=num_questions)
    evaluator = RetrievalMetricsEvaluator()
    judge_model = _judge_model_id(rag)
    llm = _llm_client(rag)

    metrics_table = Table(
        title="Retrieval + LLM-as-judge (per question)",
        show_header=True,
        header_style="bold cyan",
    )
    metrics_table.add_column("#", style="bold", width=3)
    metrics_table.add_column("Question", overflow="fold")
    metrics_table.add_column("Q id", width=14)
    metrics_table.add_column("P@k", justify="right")
    metrics_table.add_column("R@k", justify="right")
    metrics_table.add_column("F1", justify="right")
    metrics_table.add_column("nDCG", justify="right")
    metrics_table.add_column("MRR", justify="right")
    metrics_table.add_column("mAP", justify="right")
    metrics_table.add_column("Hit", justify="right")
    metrics_table.add_column("R-prec", justify="right")
    metrics_table.add_column("Judge ctx", justify="right", header_style="yellow")
    metrics_table.add_column("Judge ans", justify="right", header_style="yellow")

    for i, question in enumerate(questions, start=1):
        retrieved_chunks = rag.retrieved_chunks_for_prompt(question.question, top_k=top_k)
        generated = rag.inference.infer_from_chunks(question.question, retrieved_chunks)

        expected_labels = (
            ", ".join(question.relevant_chunks) if question.relevant_chunks else "(none)"
        )
        console.print(
            Panel.fit(
                f"[bold]Question {i}/{len(questions)}[/bold]\n\n"
                f"[bold]Q:[/bold] {question.question}\n\n"
                f"[bold]Expected chunk labels:[/bold] {expected_labels}",
                title=panel_title,
                border_style="cyan",
            )
        )

        chunk_table = Table(show_header=True, header_style="bold magenta")
        chunk_table.add_column("#", style="bold", width=4)
        chunk_table.add_column("Retrieved labels", style="green", width=24)
        chunk_table.add_column("Chunk preview", style="white", overflow="fold")

        for idx, chunk in enumerate(retrieved_chunks, start=1):
            labels = chunk.get_labels()
            rendered_labels = ", ".join(labels) if labels else "(no label)"
            chunk_table.add_row(str(idx), rendered_labels, shorten_text(chunk.get_content()))

        console.print(chunk_table)

        ds_answer = build_dataset_answer(
            question, dataset, retrieved_chunks, generated, top_k
        )
        evaluator.evaluate(ds_answer)

        judge_support = binary_score(
            question.question,
            generated,
            retrieved_chunks,
            llm=llm,
            use_llm=True,
            model=judge_model,
        )
        judge_answer_ok = answer_correctness_score(
            question.question,
            generated,
            question.answer,
            llm=llm,
            use_llm=True,
            model=judge_model,
        )

        metrics_table.add_row(
            *_format_scores_row(question, i, ds_answer, judge_support, judge_answer_ok)
        )

    console.print()
    console.print(
        "[dim]Judge ctx: retrieved context supports the generated answer (binary). "
        "Judge ans: generated answer matches dataset expected answer (binary).[/dim]"
    )
    console.print(metrics_table)
