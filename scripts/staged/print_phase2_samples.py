"""Print phase-2 sample rows with a colorful Rich console view."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

from rich.console import Console
from rich.panel import Panel
from rich.table import Table

project_root = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(project_root))

from scripts.staged.common import RUN_INDEX_PATH


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    if not path.exists():
        return rows
    with open(path, encoding="utf-8") as file:
        for raw_line in file:
            line = raw_line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def _latest_completed_generation_runs(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    latest_by_combo: dict[tuple[str, str, int], dict[str, Any]] = {}
    for row in rows:
        stage_status = row.get("stage_status", {})
        if stage_status.get("generation") != "completed":
            continue
        spec = row.get("spec", {})
        dataset_key = spec.get("dataset_key")
        rag_variant = spec.get("rag_variant")
        top_k = spec.get("top_k")
        if dataset_key is None or rag_variant is None or top_k is None:
            continue
        key = (str(dataset_key), str(rag_variant), int(top_k))
        if key not in latest_by_combo or row.get("created_at", "") > latest_by_combo[key].get("created_at", ""):
            latest_by_combo[key] = row
    return [latest_by_combo[key] for key in sorted(latest_by_combo)]


def _shorten(text: str, width: int) -> str:
    normalized = " ".join(text.split())
    if len(normalized) <= width:
        return normalized
    return normalized[: width - 3] + "..."


def _first_answer_row(run_row: dict[str, Any]) -> dict[str, Any] | None:
    answers_path_str = run_row.get("artifacts", {}).get("answers")
    if not answers_path_str:
        return None
    answers_path = Path(answers_path_str)
    if not answers_path.exists():
        return None
    rows = _read_jsonl(answers_path)
    if not rows:
        return None
    return rows[0]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Print one phase-2 sample row per dataset/rag/k using Rich.")
    parser.add_argument(
        "--width",
        type=int,
        default=140,
        help="Max characters for question/answer previews.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    console = Console()
    run_rows = _read_jsonl(RUN_INDEX_PATH)
    selected_runs = _latest_completed_generation_runs(run_rows)

    if not selected_runs:
        console.print("[red]No completed generation runs found in run_index.jsonl.[/red]")
        return

    table = Table(title="Phase-2 Sample Rows (Deduplicated Label Sets)", header_style="bold cyan")
    table.add_column("Dataset", style="bold")
    table.add_column("RAG")
    table.add_column("k", justify="right")
    table.add_column("Question")
    table.add_column("Generated Answer")
    table.add_column("Expected Answer")
    table.add_column("Expected Labels (set)")
    table.add_column("Retrieved Labels (set)")

    for run_row in selected_runs:
        sample = _first_answer_row(run_row)
        spec = run_row.get("spec", {})
        dataset = str(spec.get("dataset_key", "unknown"))
        rag = str(spec.get("rag_variant", "unknown"))
        top_k = str(spec.get("top_k", "unknown"))

        if sample is None:
            table.add_row(dataset, rag, top_k, "[red]Missing answers[/red]", "-", "-", "-", "-")
            continue

        expected_labels = sorted(set(sample.get("relevant_chunks", []) or []))
        retrieved_labels = sorted(
            {
                str(chunk.get("label", "")).strip()
                for chunk in sample.get("retrieved_chunks", []) or []
                if str(chunk.get("label", "")).strip()
            }
        )

        table.add_row(
            dataset,
            rag,
            top_k,
            _shorten(str(sample.get("question", "")), args.width),
            _shorten(str(sample.get("generated_answer", "")), args.width),
            _shorten(str(sample.get("expected_answer", "")), args.width),
            str(expected_labels),
            str(retrieved_labels),
        )

    console.print(
        Panel.fit(
            f"Runs shown: [bold]{len(selected_runs)}[/bold]\n"
            f"Source index: [cyan]{RUN_INDEX_PATH}[/cyan]\n"
            "Expected/Retrieved labels are deduplicated with Python sets.",
            title="Phase-2 Samples Summary",
            border_style="green",
        )
    )
    console.print(table)


if __name__ == "__main__":
    main()
