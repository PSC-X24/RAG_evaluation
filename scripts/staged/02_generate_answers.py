"""Stage 2: generate answers from persisted retrieved chunks."""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path
from typing import Any

from tqdm import tqdm

project_root = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(project_root))

from src.components.inference.mistral_inference import MistralInference

from scripts.staged.common import (
    OUTPUT_ROOT,
    RUN_INDEX_PATH,
    chunk_from_payload,
    clear_cuda_cache,
    ensure_local_env_defaults,
    now_timestamp,
    parse_csv_values,
    read_jsonl,
    run_dir,
    upsert_run_index_entry,
    write_jsonl,
)


def _run_ids_to_process(args: argparse.Namespace) -> list[str]:
    """Resolve run IDs from args and run index."""
    if args.run_ids:
        return parse_csv_values(args.run_ids)
    rows = read_jsonl(RUN_INDEX_PATH)
    run_ids: list[str] = []
    for row in rows:
        stage_status = row.get("stage_status", {})
        retrieval_done = stage_status.get("retrieval") == "completed"
        generation_done = stage_status.get("generation") == "completed"
        if retrieval_done and not generation_done:
            run_ids.append(row["run_id"])
    return run_ids


def _load_retrieval_rows(run_id: str) -> tuple[Path, list[dict[str, Any]]]:
    """Load retrieval rows for one run."""
    retrieval_path = run_dir(run_id) / "retrieval.jsonl"
    if not retrieval_path.exists():
        raise FileNotFoundError(f"Missing retrieval artifact for run '{run_id}': {retrieval_path}")
    return retrieval_path, read_jsonl(retrieval_path)


def _generate_for_run(run_id: str, show_pbar: bool) -> dict[str, Any]:
    """Generate answers for one run from retrieved chunks."""
    _, retrieval_rows = _load_retrieval_rows(run_id)
    if not retrieval_rows:
        raise ValueError(f"Run '{run_id}' has no retrieval rows.")

    model_name = os.environ.get("LOCAL_LLM_MODEL") or "google/gemma-3-4b-it"
    inference = MistralInference(model=model_name)
    answer_rows: list[dict[str, Any]] = []
    row_iterator = tqdm(
        retrieval_rows,
        desc=f"{run_id}: generate",
        unit="q",
        disable=not show_pbar,
    )
    for row in row_iterator:
        retrieved_chunks = [chunk_from_payload(payload) for payload in row.get("retrieved_chunks", [])]
        answer_text = inference.infer_from_chunks(row["question"], retrieved_chunks)
        answer_rows.append(
            {
                "run_id": run_id,
                "dataset_key": row["dataset_key"],
                "dataset_name": row["dataset_name"],
                "rag_variant": row["rag_variant"],
                "top_k": row["top_k"],
                "question_id": row["question_id"],
                "question": row["question"],
                "expected_answer": row.get("expected_answer", ""),
                "relevant_chunks": row.get("relevant_chunks", []),
                "retrieved_chunks": row.get("retrieved_chunks", []),
                "generated_answer": answer_text,
                "generated_at": now_timestamp(),
            }
        )

    answers_path = run_dir(run_id) / "answers.jsonl"
    write_jsonl(answers_path, answer_rows)
    clear_cuda_cache()
    first = answer_rows[0]
    return {
        "run_id": run_id,
        "created_at": now_timestamp(),
        "dataset_name": first["dataset_name"],
        "spec": {
            "dataset_key": first["dataset_key"],
            "rag_variant": first["rag_variant"],
            "top_k": first["top_k"],
        },
        "stage_status": {
            "retrieval": "completed",
            "generation": "completed",
            "evaluation": "pending",
        },
        "artifacts": {
            "retrieval": str(run_dir(run_id) / "retrieval.jsonl"),
            "answers": str(answers_path),
        },
    }


def parse_args() -> argparse.Namespace:
    """Parse CLI args."""
    parser = argparse.ArgumentParser(description="Stage 2: generate answers from retrieval JSONL.")
    parser.add_argument(
        "--run-ids",
        type=str,
        default="",
        help="Comma-separated run IDs. If empty, auto-pick runs with completed retrieval only.",
    )
    parser.add_argument(
        "--no-progress",
        action="store_true",
        help="Disable tqdm progress bars.",
    )
    return parser.parse_args()


def main() -> None:
    """Run stage-2 generation."""
    args = parse_args()
    ensure_local_env_defaults()
    run_ids = _run_ids_to_process(args)
    if not run_ids:
        print("No run IDs to process for generation.")
        return
    for run_id in run_ids:
        index_row = _generate_for_run(run_id, show_pbar=not args.no_progress)
        upsert_run_index_entry(index_row)
        print(f"[generation] completed {run_id}")


if __name__ == "__main__":
    main()
