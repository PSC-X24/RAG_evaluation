"""Stage 4: run LLM-as-judge metrics on generated answers."""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path
from statistics import mean
from typing import Any

project_root = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(project_root))

from src.components.inference.mistral_inference import MistralInference
from src.evaluation.llm_as_judge import (
    ANSWER_CORRECTNESS,
    CONTEXT_RELEVANCE,
    FAITHFULNESS,
    answer_correctness_score,
    context_relevance_score,
    faithfulness_score,
)

from scripts.staged.common import (
    RUN_INDEX_PATH,
    chunk_from_payload,
    now_timestamp,
    parse_csv_values,
    read_jsonl,
    run_dir,
    upsert_run_index_entry,
    write_json,
    write_jsonl,
)


def _run_ids_to_process(args: argparse.Namespace) -> list[str]:
    """Resolve run IDs from args and run index.

    Args:
        args: Parsed CLI arguments.

    Returns:
        Run IDs eligible for phase-4 judging.
    """
    if args.run_ids:
        return parse_csv_values(args.run_ids)

    rows = read_jsonl(RUN_INDEX_PATH)
    run_ids: list[str] = []
    for row in rows:
        stage_status = row.get("stage_status", {})
        generation_done = stage_status.get("generation") == "completed"
        if not generation_done:
            continue
        llm_judge_summary = row.get("artifacts", {}).get("llm_judge_summary")
        if llm_judge_summary:
            continue
        run_ids.append(str(row["run_id"]))
    return run_ids


def _evaluate_one_run(run_id: str, model_name: str) -> dict[str, Any]:
    """Evaluate one run with LLM-as-judge metrics.

    Args:
        run_id: Run identifier in ``outputs/staged_runs``.
        model_name: LLM model id for judge calls.

    Returns:
        Run index row update payload.
    """
    print(f"[llm_judge] starting run_id={run_id}", flush=True)
    answers_path = run_dir(run_id) / "answers.jsonl"
    print(f"[llm_judge] loading answers from {answers_path}", flush=True)
    answer_rows = read_jsonl(answers_path)
    if not answer_rows:
        raise ValueError(f"Run '{run_id}' has no answers to evaluate.")
    print(f"[llm_judge] loaded {len(answer_rows)} rows for {run_id}", flush=True)

    inference = MistralInference(model=model_name)
    llm_client = inference.client

    per_question_rows: list[dict[str, Any]] = []
    total_rows = len(answer_rows)
    progress_step = max(1, total_rows // 10)
    for idx, row in enumerate(answer_rows, start=1):
        query = str(row.get("question", ""))
        generated_answer = str(row.get("generated_answer", ""))
        expected_answer = str(row.get("expected_answer", ""))
        retrieved_chunks = [
            chunk_from_payload(payload)
            for payload in row.get("retrieved_chunks", []) or []
        ]

        relevance = context_relevance_score(
            query=query,
            context=retrieved_chunks,
            llm=llm_client,
            use_llm=True,
            model=model_name,
        )
        faithfulness = faithfulness_score(
            query=query,
            answer=generated_answer,
            context=retrieved_chunks,
            llm=llm_client,
            use_llm=True,
            model=model_name,
        )
        correctness = answer_correctness_score(
            query=query,
            answer=generated_answer,
            expected_answer=expected_answer,
            llm=llm_client,
            use_llm=True,
            model=model_name,
        )

        per_question_rows.append(
            {
                "run_id": run_id,
                "question_id": row.get("question_id", ""),
                "scores": {
                    CONTEXT_RELEVANCE: relevance,
                    FAITHFULNESS: faithfulness,
                    ANSWER_CORRECTNESS: correctness,
                },
                "scored_at": now_timestamp(),
            }
        )
        if idx % progress_step == 0 or idx == total_rows:
            print(
                f"[llm_judge] scored {idx}/{total_rows} rows for {run_id}",
                flush=True,
            )

    summary = {
        CONTEXT_RELEVANCE: mean(
            row["scores"][CONTEXT_RELEVANCE] for row in per_question_rows
        ),
        FAITHFULNESS: mean(row["scores"][FAITHFULNESS] for row in per_question_rows),
        ANSWER_CORRECTNESS: mean(
            row["scores"][ANSWER_CORRECTNESS] for row in per_question_rows
        ),
    }

    per_question_path = run_dir(run_id) / "llm_judge_per_question.jsonl"
    summary_path = run_dir(run_id) / "llm_judge_summary.json"
    write_jsonl(per_question_path, per_question_rows)
    write_json(
        summary_path,
        {
            "run_id": run_id,
            "scored_at": now_timestamp(),
            "model": model_name,
            "n_questions": len(per_question_rows),
            "summary": summary,
        },
    )
    print(
        f"[llm_judge] wrote artifacts for {run_id}: "
        f"per_question={per_question_path} summary={summary_path}",
        flush=True,
    )

    first_row = answer_rows[0]
    return {
        "run_id": run_id,
        "created_at": now_timestamp(),
        "dataset_name": first_row.get("dataset_name"),
        "spec": {
            "dataset_key": first_row.get("dataset_key"),
            "rag_variant": first_row.get("rag_variant"),
            "top_k": first_row.get("top_k"),
        },
        "stage_status": {
            "retrieval": "completed",
            "generation": "completed",
            "evaluation": "completed",
        },
        "artifacts": {
            "answers": str(answers_path),
            "llm_judge_per_question": str(per_question_path),
            "llm_judge_summary": str(summary_path),
        },
    }


def parse_args() -> argparse.Namespace:
    """Parse CLI args for phase-4 judging."""
    parser = argparse.ArgumentParser(description="Stage 4: run LLM-as-judge on phase-2 answers.")
    parser.add_argument(
        "--run-ids",
        type=str,
        default="",
        help="Comma-separated run IDs. If empty, process generation-completed runs missing judge artifacts.",
    )
    parser.add_argument(
        "--model",
        type=str,
        default="",
        help="Optional judge model override. Defaults to LOCAL_LLM_MODEL, then LLM_MODEL, then mistral-medium.",
    )
    return parser.parse_args()


def main() -> None:
    """Run stage-4 LLM-as-judge evaluation."""
    args = parse_args()
    model_name = args.model or os.environ.get("LOCAL_LLM_MODEL") or os.environ.get("LLM_MODEL") or "mistral-medium"
    run_ids = _run_ids_to_process(args)
    if not run_ids:
        print("[llm_judge] no run IDs to process.")
        return

    print(f"[llm_judge] queued runs: {len(run_ids)}", flush=True)
    print(f"[llm_judge] model: {model_name}", flush=True)
    for index, run_id in enumerate(run_ids, start=1):
        print(f"[llm_judge] run {index}/{len(run_ids)} => {run_id}", flush=True)
        index_row = _evaluate_one_run(run_id, model_name=model_name)
        upsert_run_index_entry(index_row)
        print(f"[llm_judge] completed {run_id}", flush=True)


if __name__ == "__main__":
    main()
