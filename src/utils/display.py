#!/usr/bin/env python3
"""
Rich display utilities for RAG evaluation results.
Provides beautiful, informative display functions for results, answers, and comparisons.

This module contains functions for displaying RAG evaluation results in a user-friendly format.
All functions use the Rich library for enhanced console output with colors, tables, and panels.

Key Functions:
- display_rag_results(): Display comprehensive RAG evaluation results
- display_dataset_answers(): Display detailed dataset answers with questions
- display_question_answer(): Display individual question-answer pairs
- display_comparison(): Compare original dataset vs RAG results
- display_analysis_summary(): Show performance statistics
- display_chunk_analysis(): Analyze retrieved chunk patterns
- display_export_options(): Show export suggestions
- display_results_dashboard(): Interactive results dashboard
- display_rag_demo_results(): Main display function for RAG demos

Updated Function Signatures (2024):
- display_dataset_answers(dataset: RagDataset, answers: RagDatasetAnswers)
- display_question_answer(question: RagDatasetQuestion, answer: RagDatasetAnswer)
- display_comparison(original: RagDataset, results: RagDatasetResults, dataset_name: Optional[str] = None)
- display_rag_demo_results(dataset: RagDataset, dataset_answers: RagDatasetAnswers, rag_name: str = "RAG")
"""

from typing import Dict, List, Optional, Any

from rich.console import Console
from rich.panel import Panel
from rich.table import Table
from rich.columns import Columns
from rich.live import Live


from src.classes import (
    RagDatasetResults,
    RagDatasetAnswers,
    RagDatasetAnswer,
    RagDataset,
    RagDatasetQuestion,
)

console = Console()


def format_answer(answer_text: str) -> str:
    """
    Format answer text for display, handling empty answers.

    Args:
        answer_text: The raw answer text

    Returns:
        Formatted answer text with special handling for empty answers
    """
    if not answer_text or answer_text.strip() == "":
        return "[orange3]No answer generated[/orange3]"
    return answer_text


def sort_chunk_labels(chunks: list[str]) -> list[str]:
    """
    Sort chunk labels in increasing order.

    Chunk labels are in format 'document_id.page_number' (e.g., '1.4', '2.13').
    This function sorts them numerically by document_id first, then by page_number.

    Args:
        chunks: List of chunk labels to sort

    Returns:
        Sorted list of chunk labels
    """

    def chunk_sort_key(chunk):
        try:
            # Split by '.' and convert to integers for proper numerical sorting
            parts = chunk.split(".")
            if len(parts) == 2:
                doc_id = int(parts[0])
                page_num = int(parts[1])
                return (doc_id, page_num)
            else:
                # Fallback for malformed chunks
                return (0, 0)
        except (ValueError, IndexError):
            # Fallback for chunks that can't be parsed
            return (0, 0)

    return sorted(chunks, key=chunk_sort_key)


def display_rag_results(results: RagDatasetResults, show_details: bool = True) -> None:
    """
    Display RAG results in a beautiful, comprehensive format.

    Args:
        results: The RagDatasetResults to display
        show_details: Whether to show detailed question-level information
    """
    console.print(f"\n[bold cyan]RAG Evaluation Results: {results.rag_name} v{results.version}[/bold cyan]")

    summary_panel = Panel(
        f"[bold]RAG System:[/bold] {results.rag_name}\n"
        f"[bold]Version:[/bold] {results.version}\n"
        f"[bold]Datasets Evaluated:[/bold] {len(results.datasets)}\n"
        f"[bold]Created:[/bold] {results.creation_date}\n"
        f"[bold]Last Updated:[/bold] {results.last_update}",
        title="📊 Evaluation Summary",
        border_style="blue",
    )
    console.print(summary_panel)

    # Dataset overview table
    dataset_table = Table(title="📋 Dataset Overview")
    dataset_table.add_column("Dataset", style="cyan", no_wrap=True)
    dataset_table.add_column("Questions", style="green", justify="center")
    dataset_table.add_column("Timestamp", style="yellow")
    dataset_table.add_column("Status", style="magenta")

    for dataset_name, dataset_answers in results.datasets.items():
        question_count = len(dataset_answers.answers)
        timestamp = dataset_answers.timestamp[:19] if len(dataset_answers.timestamp) > 19 else dataset_answers.timestamp
        status = "✅ Complete" if question_count > 0 else "❌ Empty"

        dataset_table.add_row(dataset_name, str(question_count), timestamp, status)

    console.print(dataset_table)

    if show_details:
        for dataset_name, dataset_answers in results.datasets.items():
            try:
                from src.datasets.datasets import load_dataset

                dataset = load_dataset(dataset_name)
                display_dataset_answers(dataset, dataset_answers)
            except ValueError as e:
                # Handle case where dataset is not available (e.g., test datasets)
                console.print(f"[yellow]⚠️  Dataset '{dataset_name}' not available for detailed display: {e}[/yellow]")
                console.print(f"[dim]Skipping detailed display for {dataset_name}[/dim]")
            except Exception as e:
                console.print(f"[red]Error loading dataset '{dataset_name}': {e}[/red]")


def display_dataset_answers(dataset: RagDataset, answers: RagDatasetAnswers) -> None:
    """
    Display dataset answers in a detailed, organized format.

    This function shows comprehensive information about a dataset's evaluation results,
    including dataset metadata, question summaries, and detailed question-answer analysis.

    Args:
        dataset: The original RagDataset containing questions and metadata
        answers: The RagDatasetAnswers containing RAG responses and evaluation data

    Example:
        >>> dataset = load_dataset("paulgrahamQA")
        >>> answers = rag.retrieve_dataset(dataset)
        >>> display_dataset_answers(dataset, answers)
    """
    title = f"Dataset: {dataset.dataset_name}"

    console.print(f"\n[bold blue]{title}[/bold blue]")

    # Dataset info panel
    info_panel = Panel(
        f"[bold]Dataset:[/bold] {answers.dataset_name}\n" f"[bold]Questions:[/bold] {len(answers.answers)}\n" f"[bold]Timestamp:[/bold] {answers.timestamp}",
        title="📋 Dataset Information",
        border_style="green",
    )
    console.print(info_panel)

    # Questions summary table
    questions_table = Table(title="❓ Questions Summary")
    questions_table.add_column("Question ID", style="cyan", no_wrap=True)
    questions_table.add_column("Answer Length", style="green", justify="center")
    questions_table.add_column("Retrieved Chunks", style="blue", justify="center")
    questions_table.add_column("Status", style="magenta")

    for question_id, answer in answers.answers.items():
        answer_length = len(answer.answer)
        chunk_count = len(answer.retrieved_chunks)
        status = "✅" if answer_length > 0 else "❌"

        questions_table.add_row(question_id, str(answer_length), str(chunk_count), status)

    console.print(questions_table)

    console.print(f"\n[bold green]Detailed Question Analysis:[/bold green]")

    for question, answer in [(dataset.questions[qid], answers.answers[qid]) for qid in answers.answers.keys()]:
        display_question_answer(question, answer)


def display_question_answer(question: RagDatasetQuestion, answer: RagDatasetAnswer) -> None:
    """
    Display a single question and its answer in detail.

    This function creates a side-by-side comparison of the original question
    and the RAG-generated answer, showing expected vs actual results.

    Args:
        question: The original RagDatasetQuestion containing the question text,
                 expected answer, and relevant chunks
        answer: The RagDatasetAnswer containing the RAG-generated response
                and retrieved chunks

    Example:
        >>> question = dataset.get_question("1")
        >>> answer = dataset_answers.answers["1"]
        >>> display_question_answer(question, answer)
    """
    # Create panels for question and answer
    question_panel = Panel(
        f"[bold]Question:[/bold] {question.question}\n\n" f"[bold]Expected Answer:[/bold] {question.answer}\n\n" f"[bold]Expected Chunks:[/bold] {', '.join(question.relevant_chunks)}",
        title=f"Question: {answer.question_id}",
        border_style="blue",
    )

    answer_panel = Panel(
        f"[bold]RAG Answer:[/bold] {format_answer(answer.answer)}\n\n" f"[bold]Retrieved Chunks:[/bold] {', '.join(answer.retrieved_chunks)}",  # do not sort retrieved chunks
        # f"[bold]RAG Answer:[/bold] {format_answer(answer.answer)}\n\n" f"[bold]Retrieved Chunks:[/bold] {', '.join(sort_chunk_labels(answer.retrieved_chunks))}",
        title="RAG Response",
        border_style="yellow",
    )

    columns = Columns([question_panel, answer_panel])
    console.print(columns)


def display_comparison(original: RagDataset, results: RagDatasetResults, dataset_name: Optional[str] = None) -> None:
    """
    Display a comparison between original dataset and RAG results.

    Args:
        original: The original RagDataset
        results: The RagDatasetResults to compare against
        dataset_name: Optional specific dataset name to compare
    """
    console.print("\n[bold cyan]Dataset vs RAG Results Comparison[/bold cyan]")

    # Original dataset info
    original_panel = Panel(
        f"[bold]Dataset:[/bold] {original.dataset_name}\n"
        f"[bold]Version:[/bold] {original.version}\n"
        f"[bold]Questions:[/bold] {original.total_questions}\n"
        f"[bold]Created:[/bold] {original.creation_date}\n"
        f"[bold]Language:[/bold] {original.lang}",
        title="📚 Original Dataset",
        border_style="green",
    )

    # RAG results info
    rag_panel = Panel(
        f"[bold]RAG System:[/bold] {results.rag_name}\n"
        f"[bold]Version:[/bold] {results.version}\n"
        f"[bold]Datasets:[/bold] {len(results.datasets)}\n"
        f"[bold]Created:[/bold] {results.creation_date}",
        title="🤖 RAG Results",
        border_style="blue",
    )

    console.print(Columns([original_panel, rag_panel]))

    target_dataset = dataset_name or original.dataset_name
    if target_dataset in results.datasets:
        dataset_results = results.datasets[target_dataset]

        # Comparison table
        comparison_table = Table(title="📊 Question-by-Question Comparison")
        comparison_table.add_column("Question ID", style="cyan", no_wrap=True)
        comparison_table.add_column("Original Answer", style="green", width=40)
        comparison_table.add_column("Generated Answer", style="yellow", width=40)
        comparison_table.add_column("Expected Chunks", style="blue", no_wrap=True)
        comparison_table.add_column("Retrieved Chunks", style="magenta", no_wrap=True)
        comparison_table.add_column("Match Score", style="red", justify="center")

        for question_id, question in original.questions.items():
            if question_id in dataset_results.answers:
                answer = dataset_results.answers[question_id]

                # Calculate simple match score (length similarity)
                original_length = len(question.answer)
                generated_length = len(answer.answer)
                if original_length > 0:
                    length_ratio = min(generated_length, original_length) / max(generated_length, original_length)
                    match_score = f"{length_ratio:.2f}"
                else:
                    match_score = "N/A"

                # Truncate text for display
                original_text = question.answer[:100] + "..." if len(question.answer) > 100 else question.answer
                generated_text = format_answer(answer.answer)
                generated_text = generated_text[:100] + "..." if len(generated_text) > 100 else generated_text

                comparison_table.add_row(
                    question_id,
                    original_text,
                    generated_text,
                    ", ".join(question.relevant_chunks),
                    # ", ".join(sort_chunk_labels(answer.retrieved_chunks)),
                    ", ".join(answer.retrieved_chunks),
                    match_score,
                )

        console.print(comparison_table)
    else:
        console.print(f"[red]No results found for dataset: {target_dataset}[/red]")


def display_analysis_summary(results: RagDatasetResults) -> Dict[str, Any]:
    """
    Generate and display analysis summary of RAG results.

    Args:
        results: The RagDatasetResults to analyze

    Returns:
        Dict containing analysis statistics
    """
    console.print("\n[bold cyan]RAG Performance Analysis[/bold cyan]")

    analysis_stats = {
        "total_datasets": len(results.datasets),
        "total_questions": 0,
        "total_answers": 0,
        "avg_answer_length": 0,
        "avg_chunks_per_answer": 0,
        "datasets": {},
    }

    total_answer_length = 0
    total_chunks = 0

    # Analyze each dataset
    for dataset_name, dataset_answers in results.datasets.items():
        dataset_stats = {
            "questions": len(dataset_answers.answers),
            "answers": len(dataset_answers.answers),
            "avg_answer_length": 0,
            "avg_chunks_per_answer": 0,
            "total_chunks": 0,
        }

        dataset_answer_length = 0
        dataset_chunks = 0

        for answer in dataset_answers.answers.values():
            answer_length = len(answer.answer)
            chunk_count = len(answer.retrieved_chunks)

            dataset_answer_length += answer_length
            dataset_chunks += chunk_count
            total_answer_length += answer_length
            total_chunks += chunk_count

        if dataset_stats["answers"] > 0:
            dataset_stats["avg_answer_length"] = dataset_answer_length / dataset_stats["answers"]
            dataset_stats["avg_chunks_per_answer"] = dataset_chunks / dataset_stats["answers"]

        dataset_stats["total_chunks"] = dataset_chunks
        analysis_stats["datasets"][dataset_name] = dataset_stats
        analysis_stats["total_questions"] += dataset_stats["questions"]
        analysis_stats["total_answers"] += dataset_stats["answers"]

    if analysis_stats["total_answers"] > 0:
        analysis_stats["avg_answer_length"] = total_answer_length / analysis_stats["total_answers"]
        analysis_stats["avg_chunks_per_answer"] = total_chunks / analysis_stats["total_answers"]

    # Display summary statistics
    summary_panel = Panel(
        f"[bold]Total Datasets:[/bold] {analysis_stats['total_datasets']}\n"
        f"[bold]Total Questions:[/bold] {analysis_stats['total_questions']}\n"
        f"[bold]Total Answers:[/bold] {analysis_stats['total_answers']}\n"
        f"[bold]Average Answer Length:[/bold] {analysis_stats['avg_answer_length']:.1f} characters\n"
        f"[bold]Average Chunks per Answer:[/bold] {analysis_stats['avg_chunks_per_answer']:.1f}",
        title="📈 Performance Summary",
        border_style="green",
    )
    console.print(summary_panel)

    # Dataset-specific analysis table
    if analysis_stats["datasets"]:
        analysis_table = Table(title="📊 Dataset Performance Analysis")
        analysis_table.add_column("Dataset", style="cyan", no_wrap=True)
        analysis_table.add_column("Questions", style="green", justify="center")
        analysis_table.add_column("Avg Answer Length", style="blue", justify="center")
        analysis_table.add_column("Avg Chunks", style="yellow", justify="center")
        analysis_table.add_column("Total Chunks", style="magenta", justify="center")

        for dataset_name, stats in analysis_stats["datasets"].items():
            analysis_table.add_row(
                dataset_name,
                str(stats["questions"]),
                f"{stats['avg_answer_length']:.1f}",
                f"{stats['avg_chunks_per_answer']:.1f}",
                str(stats["total_chunks"]),
            )

        console.print(analysis_table)

    return analysis_stats


def display_chunk_analysis(answers: RagDatasetAnswers, chunk_labels: List[str], chunks: List[str]) -> None:
    """
    Display analysis of retrieved chunks.

    Args:
        answers: The RagDatasetAnswers to analyze
        chunk_labels: List of chunk labels
        chunks: List of chunk contents
    """
    console.print("\n[bold cyan]Retrieved Chunks Analysis[/bold cyan]")

    # Count chunk usage
    chunk_usage = {}
    for answer in answers.answers.values():
        for chunk_label in answer.retrieved_chunks:
            chunk_usage[chunk_label] = chunk_usage.get(chunk_label, 0) + 1

    # Most used chunks
    if chunk_usage:
        most_used_chunks = sorted(chunk_usage.items(), key=lambda x: x[1], reverse=True)[:5]

        usage_table = Table(title="🔝 Most Retrieved Chunks")
        usage_table.add_column("Chunk Label", style="cyan", no_wrap=True)
        usage_table.add_column("Usage Count", style="green", justify="center")
        usage_table.add_column("Usage %", style="blue", justify="center")

        total_answers = len(answers.answers)
        for chunk_label, count in most_used_chunks:
            usage_percent = (count / total_answers) * 100
            usage_table.add_row(chunk_label, str(count), f"{usage_percent:.1f}%")

        console.print(usage_table)

        # Show content of most used chunk
        if most_used_chunks:
            top_chunk_label = most_used_chunks[0][0]
            try:
                chunk_idx = chunk_labels.index(top_chunk_label)
                chunk_content = chunks[chunk_idx]

                content_panel = Panel(
                    (chunk_content[:500] + "..." if len(chunk_content) > 500 else chunk_content),
                    title=f"📄 Content of Most Used Chunk: {top_chunk_label}",
                    border_style="blue",
                )
                console.print(content_panel)
            except ValueError:
                console.print(f"[red]Chunk {top_chunk_label} not found in chunk list[/red]")


def display_export_options(results: RagDatasetResults, output_dir: str = "output") -> None:
    """
    Display export options and suggestions for the results.

    Args:
        results: The RagDatasetResults to suggest exports for
        output_dir: The output directory for exports
    """
    console.print("[bold cyan]Export Options[/bold cyan]")

    export_panel = Panel(
        f"[bold]Available Export Formats:[/bold]\n\n"
        f"📄 [bold]JSON:[/bold] Already saved to {output_dir}/results/\n"
        f"📊 [bold]CSV:[/bold] Use export_results_to_csv() function\n"
        f"📈 [bold]Excel:[/bold] Convert CSV to Excel format\n"
        f"📋 [bold]Markdown:[/bold] Generate report in Markdown format\n\n"
        f"[bold]Suggested Analysis:[/bold]\n"
        f"• Compare with other RAG implementations\n"
        f"• Analyze chunk retrieval patterns\n"
        f"• Generate performance metrics\n"
        f"• Create visualizations",
        title="💾 Export and Analysis Suggestions",
        border_style="yellow",
    )

    console.print(export_panel)


def display_results_dashboard(results: RagDatasetResults, live_update: bool = False) -> None:
    """
    Display a comprehensive dashboard of RAG results.

    Args:
        results: The RagDatasetResults to display
        live_update: Whether to use live updates (for real-time monitoring)
    """
    if live_update:
        with Live(console=console, refresh_per_second=1) as live:
            while True:
                dashboard_content = create_dashboard_content(results)
                live.update(dashboard_content)
    else:
        dashboard_content = create_dashboard_content(results)
        console.print(dashboard_content)


def create_dashboard_content(results: RagDatasetResults):
    """
    Create dashboard content using Columns for side-by-side display.

    Args:
        results: The RagDatasetResults to display

    Returns:
        Rich renderable object
    """
    from rich.columns import Columns

    # Summary panel
    total_questions = sum(len(dataset.answers) for dataset in results.datasets.values())
    summary_panel = Panel(
        f"[bold]Total Questions:[/bold] {total_questions}\n" f"[bold]Datasets:[/bold] {len(results.datasets)}\n" f"[bold]Status:[/bold] ✅ Complete",
        title="📊 Summary",
        border_style="green",
    )

    # Details table
    details_table = Table(title="Dataset Details")
    details_table.add_column("Dataset", style="cyan")
    details_table.add_column("Questions", style="green", justify="center")
    details_table.add_column("Status", style="magenta")

    for dataset_name, dataset_answers in results.datasets.items():
        question_count = len(dataset_answers.answers)
        status = "✅" if question_count > 0 else "❌"
        details_table.add_row(dataset_name, str(question_count), status)

    details_panel = Panel(details_table, title="📋 Details", border_style="blue")

    # Create columns for side-by-side display
    columns = Columns([summary_panel, details_panel], equal=True, expand=True)

    return columns


def display_rag_demo_results(dataset: RagDataset, dataset_answers: RagDatasetAnswers, rag_name: str = "RAG") -> None:
    """
    Display comprehensive RAG results in a beautiful, organized format.
    This is the main display function for RAG demo results.

    This function provides a complete demonstration of RAG evaluation results,
    including results tables, detailed analysis, and demonstrations of available
    display functions. It's designed to be the primary display function for
    RAG demo scripts.

    Args:
        dataset: The original RagDataset containing questions and metadata
        dataset_answers: The RagDatasetAnswers containing RAG responses
        rag_name: Name of the RAG system (e.g., "Laive", "MistralRAG")

    Example:
        >>> dataset = load_dataset("paulgrahamQA")
        >>> answers = laive_rag.retrieve_dataset(dataset)
        >>> display_rag_demo_results(dataset, answers, "Laive")

    Note:
        This function is designed to be used as the main display function
        in RAG demo scripts, replacing individual display function calls.
    """
    console.print(f"{rag_name} result with {dataset.dataset_name} Dataset")

    # Create comprehensive results table
    results_table = Table(title="Dataset Evaluation Results")
    results_table.add_column("Question ID", style="cyan", no_wrap=True)
    results_table.add_column("Question", style="white", width=40)
    results_table.add_column("Expected Answer", style="green", width=40)
    results_table.add_column("Generated Answer", style="yellow", width=40)
    results_table.add_column("Expected Chunks", style="blue", no_wrap=True)
    results_table.add_column("Retrieved Chunks", style="magenta", no_wrap=True)

    for question_id, answer in dataset_answers.answers.items():
        question = dataset.get_question(question_id)
        expected_chunks = question.relevant_chunks

        # Truncate long text for table display
        question_text = question.question[:100] + "..." if len(question.question) > 100 else question.question
        expected_text = question.answer[:100] + "..." if len(question.answer) > 100 else question.answer
        generated_text = answer.answer[:100] + "..." if len(answer.answer) > 100 else answer.answer

        results_table.add_row(
            question_id,
            question_text,
            expected_text,
            generated_text,
            ", ".join(expected_chunks),
            # ", ".join(sort_chunk_labels(answer.retrieved_chunks)),
            ", ".join(answer.retrieved_chunks),
        )

    console.print(results_table)

    # Show detailed results with chunk content
    console.print("\n[bold green]Detailed Results with Retrieved Chunks:[/bold green]")
    for question_id, answer in dataset_answers.answers.items():
        question = dataset.get_question(question_id)
        expected_chunks = question.relevant_chunks

        question_panel = Panel(
            f"[bold]Question:[/bold] {question.question}\n\n[bold]Expected Answer:[/bold] {question.answer}\n\n[bold]Expected Relevant Chunks:[/bold] {', '.join(expected_chunks)}",
            title=f"Question {question_id}",
            border_style="green",
        )

        answer_panel = Panel(
            f"[bold]Generated Answer:[/bold] {answer.answer}\n\n[bold]Retrieved Chunks:[/bold] {', '.join(answer.retrieved_chunks)}",  # do not sort retrieved chunks
            # f"[bold]Generated Answer:[/bold] {answer.answer}\n\n[bold]Retrieved Chunks:[/bold] {', '.join(sort_chunk_labels(answer.retrieved_chunks))}",
            title="RAG Response",
            border_style="yellow",
        )

        console.print(Columns([question_panel, answer_panel]))
