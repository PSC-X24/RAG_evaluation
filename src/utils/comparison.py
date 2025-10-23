#!/usr/bin/env python3
"""
Comparison utilities for RAG evaluation results.
Provides functions to compare different RAG evaluation results and analyze differences.
"""
from typing import Dict, List, Any, Optional, Tuple
from datetime import datetime

from rich.console import Console
from rich.panel import Panel
from rich.table import Table
from rich.columns import Columns

from src.classes import RagDatasetResults, RagDatasetAnswers, RagAnswer
from src.utils.display import display_analysis_summary

console = Console()


def compare_results(result1: RagDatasetResults, result2: RagDatasetResults) -> Dict[str, Any]:
    """
    Compare two RAG evaluation results.

    Args:
        result1: First RAG evaluation results
        result2: Second RAG evaluation results

    Returns:
        Dict containing comparison metrics and analysis
    """
    if result1 is None or result2 is None:
        raise ValueError("Both results must be provided")

    comparison = {
        "metadata": {
            "result1_name": f"{result1.rag_name} v{result1.version}",
            "result2_name": f"{result2.rag_name} v{result2.version}",
            "comparison_date": datetime.now().isoformat(),
            "result1_created": result1.creation_date,
            "result2_created": result2.creation_date,
        },
        "overview": {
            "result1_datasets": len(result1.datasets),
            "result2_datasets": len(result2.datasets),
            "result1_total_questions": sum(len(dataset.answers) for dataset in result1.datasets.values()),
            "result2_total_questions": sum(len(dataset.answers) for dataset in result2.datasets.values()),
        },
        "dataset_comparison": {},
        "performance_metrics": {},
        "detailed_analysis": {},
    }

    # Get analysis summaries for both results
    analysis1 = display_analysis_summary(result1)
    analysis2 = display_analysis_summary(result2)

    # Compare performance metrics
    comparison["performance_metrics"] = {
        "result1": {
            "avg_answer_length": analysis1.get("average_answer_length", 0),
            "avg_chunks_per_answer": analysis1.get("average_chunks_per_answer", 0),
            "total_chunks": analysis1.get("total_chunks", 0),
        },
        "result2": {
            "avg_answer_length": analysis2.get("average_answer_length", 0),
            "avg_chunks_per_answer": analysis2.get("average_chunks_per_answer", 0),
            "total_chunks": analysis2.get("total_chunks", 0),
        },
        "differences": {
            "answer_length_diff": analysis2.get("average_answer_length", 0) - analysis1.get("average_answer_length", 0),
            "chunks_diff": analysis2.get("average_chunks_per_answer", 0) - analysis1.get("average_chunks_per_answer", 0),
            "total_chunks_diff": analysis2.get("total_chunks", 0) - analysis1.get("total_chunks", 0),
        },
    }

    # Compare datasets
    all_datasets = set(result1.datasets.keys()) | set(result2.datasets.keys())

    for dataset_name in all_datasets:
        dataset1 = result1.datasets.get(dataset_name)
        dataset2 = result2.datasets.get(dataset_name)

        comparison["dataset_comparison"][dataset_name] = {
            "result1_questions": len(dataset1.answers) if dataset1 else 0,
            "result2_questions": len(dataset2.answers) if dataset2 else 0,
            "common_questions": 0,
            "answer_similarity": 0.0,
            "chunk_retrieval_diff": 0.0,
        }

        if dataset1 and dataset2:
            # Find common questions
            common_questions = set(dataset1.answers.keys()) & set(dataset2.answers.keys())
            comparison["dataset_comparison"][dataset_name]["common_questions"] = len(common_questions)

            if common_questions:
                # Calculate answer similarity and chunk retrieval differences
                total_similarity = 0.0
                total_chunk_diff = 0.0

                for q_id in common_questions:
                    answer1 = dataset1.answers[q_id]
                    answer2 = dataset2.answers[q_id]

                    # Simple similarity based on answer length ratio
                    len1, len2 = len(answer1.answer), len(answer2.answer)  # Use 'answer' field
                    if len1 > 0 and len2 > 0:
                        similarity = min(len1, len2) / max(len1, len2)
                        total_similarity += similarity

                    # Chunk retrieval difference
                    chunks1 = len(answer1.retrieved_chunks) if answer1.retrieved_chunks else 0
                    chunks2 = len(answer2.retrieved_chunks) if answer2.retrieved_chunks else 0
                    total_chunk_diff += abs(chunks1 - chunks2)

                comparison["dataset_comparison"][dataset_name]["answer_similarity"] = total_similarity / len(common_questions)
                comparison["dataset_comparison"][dataset_name]["chunk_retrieval_diff"] = total_chunk_diff / len(common_questions)

    return comparison


def display_comparison_results(comparison: Dict[str, Any]) -> None:
    """
    Display comparison results in a beautiful format.

    Args:
        comparison: The comparison results from compare_results()
    """
    metadata = comparison["metadata"]
    overview = comparison["overview"]
    performance = comparison["performance_metrics"]

    console.print(f"\n[bold cyan]RAG Results Comparison[/bold cyan]")

    # Metadata panel
    metadata_panel = Panel(
        f"[bold]Result 1:[/bold] {metadata['result1_name']}\n"
        f"[bold]Result 2:[/bold] {metadata['result2_name']}\n"
        f"[bold]Comparison Date:[/bold] {metadata['comparison_date'][:19]}\n"
        f"[bold]Result 1 Created:[/bold] {metadata['result1_created'][:19]}\n"
        f"[bold]Result 2 Created:[/bold] {metadata['result2_created'][:19]}",
        title="📊 Comparison Metadata",
        border_style="blue",
    )
    console.print(metadata_panel)

    # Overview comparison
    overview_table = Table(title="📋 Overview Comparison")
    overview_table.add_column("Metric", style="cyan")
    overview_table.add_column("Result 1", style="green")
    overview_table.add_column("Result 2", style="blue")
    overview_table.add_column("Difference", style="yellow")

    overview_table.add_row(
        "Datasets",
        str(overview["result1_datasets"]),
        str(overview["result2_datasets"]),
        str(overview["result2_datasets"] - overview["result1_datasets"]),
    )

    overview_table.add_row(
        "Total Questions",
        str(overview["result1_total_questions"]),
        str(overview["result2_total_questions"]),
        str(overview["result2_total_questions"] - overview["result1_total_questions"]),
    )

    console.print(overview_table)

    # Performance comparison
    perf_table = Table(title="📈 Performance Comparison")
    perf_table.add_column("Metric", style="cyan")
    perf_table.add_column("Result 1", style="green")
    perf_table.add_column("Result 2", style="blue")
    perf_table.add_column("Difference", style="yellow")

    perf_table.add_row(
        "Avg Answer Length",
        f"{performance['result1']['avg_answer_length']:.1f}",
        f"{performance['result2']['avg_answer_length']:.1f}",
        f"{performance['differences']['answer_length_diff']:+.1f}",
    )

    perf_table.add_row(
        "Avg Chunks per Answer",
        f"{performance['result1']['avg_chunks_per_answer']:.1f}",
        f"{performance['result2']['avg_chunks_per_answer']:.1f}",
        f"{performance['differences']['chunks_diff']:+.1f}",
    )

    perf_table.add_row(
        "Total Chunks",
        str(performance["result1"]["total_chunks"]),
        str(performance["result2"]["total_chunks"]),
        f"{performance['differences']['total_chunks_diff']:+d}",
    )

    console.print(perf_table)

    # Dataset comparison
    if comparison["dataset_comparison"]:
        dataset_table = Table(title="📊 Dataset Comparison")
        dataset_table.add_column("Dataset", style="cyan")
        dataset_table.add_column("Result 1 Qs", style="green")
        dataset_table.add_column("Result 2 Qs", style="blue")
        dataset_table.add_column("Common Qs", style="yellow")
        dataset_table.add_column("Answer Similarity", style="magenta")
        dataset_table.add_column("Chunk Diff", style="red")

        for dataset_name, dataset_comp in comparison["dataset_comparison"].items():
            dataset_table.add_row(
                dataset_name,
                str(dataset_comp["result1_questions"]),
                str(dataset_comp["result2_questions"]),
                str(dataset_comp["common_questions"]),
                f"{dataset_comp['answer_similarity']:.2f}",
                f"{dataset_comp['chunk_retrieval_diff']:.1f}",
            )

        console.print(dataset_table)


def compare_answer_quality(
    result1: RagDatasetResults,
    result2: RagDatasetResults,
    dataset_name: Optional[str] = None,
) -> Dict[str, Any]:
    """
    Compare answer quality between two RAG results.

    Args:
        result1: First RAG evaluation results
        result2: Second RAG evaluation results
        dataset_name: Optional specific dataset to compare

    Returns:
        Dict containing quality comparison metrics
    """
    if result1 is None or result2 is None:
        raise ValueError("Both results must be provided")

    quality_metrics = {
        "answer_length_analysis": {},
        "chunk_retrieval_analysis": {},
        "dataset_specific": {},
    }

    # Analyze answer lengths
    lengths1 = []
    lengths2 = []

    for dataset_answers in result1.datasets.values():
        if dataset_name and dataset_answers.dataset_name != dataset_name:
            continue
        for answer in dataset_answers.answers.values():
            lengths1.append(len(answer.answer))  # Use 'answer' field

    for dataset_answers in result2.datasets.values():
        if dataset_name and dataset_answers.dataset_name != dataset_name:
            continue
        for answer in dataset_answers.answers.values():
            lengths2.append(len(answer.answer))  # Use 'answer' field

    if lengths1 and lengths2:
        quality_metrics["answer_length_analysis"] = {
            "result1_avg": sum(lengths1) / len(lengths1),
            "result2_avg": sum(lengths2) / len(lengths2),
            "result1_min": min(lengths1),
            "result2_min": min(lengths2),
            "result1_max": max(lengths1),
            "result2_max": max(lengths2),
            "length_variance": abs(sum(lengths2) / len(lengths2) - sum(lengths1) / len(lengths1)),
        }

    # Analyze chunk retrieval
    chunks1 = []
    chunks2 = []

    for dataset_answers in result1.datasets.values():
        if dataset_name and dataset_answers.dataset_name != dataset_name:
            continue
        for answer in dataset_answers.answers.values():
            chunks1.append(len(answer.retrieved_chunks) if answer.retrieved_chunks else 0)

    for dataset_answers in result2.datasets.values():
        if dataset_name and dataset_answers.dataset_name != dataset_name:
            continue
        for answer in dataset_answers.answers.values():
            chunks2.append(len(answer.retrieved_chunks) if answer.retrieved_chunks else 0)

    if chunks1 and chunks2:
        quality_metrics["chunk_retrieval_analysis"] = {
            "result1_avg_chunks": sum(chunks1) / len(chunks1),
            "result2_avg_chunks": sum(chunks2) / len(chunks2),
            "result1_total_chunks": sum(chunks1),
            "result2_total_chunks": sum(chunks2),
            "chunk_efficiency_diff": abs(sum(chunks2) / len(chunks2) - sum(chunks1) / len(chunks1)),
        }

    return quality_metrics
