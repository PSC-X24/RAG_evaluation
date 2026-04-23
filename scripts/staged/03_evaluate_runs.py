"""Stage 3: evaluate retrieval metrics from generated answer artifacts."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from statistics import mean
from typing import Any

project_root = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(project_root))

from src.core.models import RagDatasetAnswer, RagDatasetAnswers
from src.evaluation.evaluator import RetrievalMetricsEvaluator

from scripts.staged.common import (
    RUN_INDEX_PATH,
    now_timestamp,
    parse_csv_values,
    read_jsonl,
    run_dir,
    upsert_run_index_entry,
    write_json,
    write_jsonl,
)

METRIC_NAMES = [
    "precision",
    "recall",
    "f1",
    "ndcg",
    "mrr",
    "map",
    "hit_rate",
    "r_precision",
]


def _run_ids_to_process(args: argparse.Namespace) -> list[str]:
    """Resolve run IDs from args and run index."""
    if args.run_ids:
        return parse_csv_values(args.run_ids)
    rows = read_jsonl(RUN_INDEX_PATH)
    run_ids: list[str] = []
    for row in rows:
        stage_status = row.get("stage_status", {})
        generation_done = stage_status.get("generation") == "completed"
        evaluation_done = stage_status.get("evaluation") == "completed"
        if generation_done and not evaluation_done:
            run_ids.append(row["run_id"])
    return run_ids


def _evaluate_one_run(run_id: str) -> dict[str, Any]:
    """Evaluate a run from answers JSONL and persist metric artifacts."""
    print(f"[evaluation] starting run_id={run_id}", flush=True)
    answers_path = run_dir(run_id) / "answers.jsonl"
    print(f"[evaluation] loading answers from {answers_path}", flush=True)
    answer_rows = read_jsonl(answers_path)
    if not answer_rows:
        raise ValueError(f"Run '{run_id}' has no answers to evaluate.")
    print(f"[evaluation] loaded {len(answer_rows)} answer rows for {run_id}", flush=True)

    answers_map: dict[str, RagDatasetAnswer] = {}
    total_rows = len(answer_rows)
    progress_step = max(1, total_rows // 10)
    for idx, row in enumerate(answer_rows, start=1):
        labels = [chunk.get("label", "") for chunk in row.get("retrieved_chunks", [])]
        contents = [chunk.get("content", "") for chunk in row.get("retrieved_chunks", [])]
        answers_map[row["question_id"]] = RagDatasetAnswer(
            member_of_dataset=row["dataset_name"],
            question_id=row["question_id"],
            answer=row.get("generated_answer", ""),
            retrieved_chunks=labels,
            retrieved_chunks_content=contents,
            relevant_chunks=row.get("relevant_chunks", []),
            k=int(row.get("top_k", len(labels))),
        )
        if idx % progress_step == 0 or idx == total_rows:
            print(
                f"[evaluation] prepared {idx}/{total_rows} question entries for {run_id}",
                flush=True,
            )

    dataset_answers = RagDatasetAnswers(
        dataset_name=answer_rows[0]["dataset_name"],
        timestamp=now_timestamp(),
        answers=answers_map,
    )
    print(
        f"[evaluation] running metric evaluation for {run_id} "
        f"on dataset={dataset_answers.dataset_name}",
        flush=True,
    )
    evaluator = RetrievalMetricsEvaluator()
    evaluator.evaluate(dataset_answers)
    print(f"[evaluation] metric computation finished for {run_id}", flush=True)

    per_question_rows: list[dict[str, Any]] = []
    for question_id, answer in dataset_answers.answers.items():
        assert answer.scores is not None
        per_question_rows.append(
            {
                "run_id": run_id,
                "question_id": question_id,
                "scores": {
                    "precision": answer.scores.precision,
                    "recall": answer.scores.recall,
                    "f1": answer.scores.f1,
                    "ndcg": answer.scores.ndcg,
                    "mrr": answer.scores.mrr,
                    "map": answer.scores.map,
                    "hit_rate": answer.scores.hit_rate,
                    "r_precision": answer.scores.r_precision,
                },
            }
        )

    summary = {
        metric: mean([row["scores"][metric] for row in per_question_rows]) if per_question_rows else 0.0
        for metric in METRIC_NAMES
    }
    summary_payload = {
        "run_id": run_id,
        "evaluated_at": now_timestamp(),
        "dataset_name": dataset_answers.dataset_name,
        "n_questions": len(per_question_rows),
        "summary": summary,
    }

    per_question_path = run_dir(run_id) / "evaluation_per_question.jsonl"
    summary_path = run_dir(run_id) / "evaluation_summary.json"
    write_jsonl(per_question_path, per_question_rows)
    write_json(summary_path, summary_payload)
    print(
        f"[evaluation] wrote artifacts for {run_id}: "
        f"per_question={per_question_path} summary={summary_path}",
        flush=True,
    )

    return {
        "run_id": run_id,
        "created_at": now_timestamp(),
        "dataset_name": dataset_answers.dataset_name,
        "spec": {
            "dataset_key": answer_rows[0]["dataset_key"],
            "rag_variant": answer_rows[0]["rag_variant"],
            "top_k": answer_rows[0]["top_k"],
        },
        "stage_status": {
            "retrieval": "completed",
            "generation": "completed",
            "evaluation": "completed",
        },
        "artifacts": {
            "answers": str(answers_path),
            "evaluation_per_question": str(per_question_path),
            "evaluation_summary": str(summary_path),
        },
    }


def parse_args() -> argparse.Namespace:
    """Parse CLI args."""
    parser = argparse.ArgumentParser(description="Stage 3: retrieval metrics evaluation.")
    parser.add_argument(
        "--run-ids",
        type=str,
        default="",
        help="Comma-separated run IDs. If empty, auto-pick runs with completed generation only.",
    )
    return parser.parse_args()


def main() -> None:
    """Run stage-3 evaluation."""
    args = parse_args()
    run_ids = _run_ids_to_process(args)
    if not run_ids:
        print("No run IDs to process for evaluation.")
        return
    print(f"[evaluation] queued runs: {len(run_ids)}", flush=True)
    for index, run_id in enumerate(run_ids, start=1):
        print(f"[evaluation] run {index}/{len(run_ids)} => {run_id}", flush=True)
        index_row = _evaluate_one_run(run_id)
        upsert_run_index_entry(index_row)
        print(f"[evaluation] completed {run_id}")


if __name__ == "__main__":
    main()
