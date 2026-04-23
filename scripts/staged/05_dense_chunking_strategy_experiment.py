"""Run a DenseRAG chunking-strategy sweep on a small ViDoRe dataset.

This script orchestrates all staged experiment steps:
1. Retrieval (`01_retrieve_chunks.py`)
2. Answer generation (`02_generate_answers.py`)
3. Deterministic retrieval metrics (`03_evaluate_runs.py`)
4. LLM-as-judge metrics (`04_llm_judge_runs.py`)

By default, it auto-selects the smallest available local ViDoRe dataset and
evaluates all chunking strategies for k in {3, 5, 7}.
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import random
import subprocess
import sys
from typing import Iterable

import numpy as np

project_root = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(project_root))

from scripts.staged.common import RUN_INDEX_PATH, ensure_local_env_defaults, normalize_dataset_key, read_jsonl

DEFAULT_CHUNKING_STRATEGIES = ("fixed_length", "sentence", "paragraph", "semantic", "hybrid")
DEFAULT_K_VALUES = (3, 5, 7)
VIDORE_DATASET_CANDIDATES = (
    "vidore_v3_computer_science",
    "vidore_v3_hr",
    "vidore_v3_industrial",
    "vidore_v3_physics",
)


def _parse_csv(raw_values: str) -> list[str]:
    """Parse comma-separated values into a non-empty token list.

    Args:
        raw_values: Comma-separated string.

    Returns:
        Parsed non-empty tokens in original order.
    """
    return [value.strip() for value in raw_values.split(",") if value.strip()]


def _find_smallest_local_vidore_dataset(data_root: Path, candidates: Iterable[str]) -> str:
    """Return the local ViDoRe dataset with the smallest question count.

    Args:
        data_root: Base dataset directory.
        candidates: Dataset keys to inspect.

    Returns:
        Dataset key with minimum available `total_questions`.

    Raises:
        RuntimeError: If no candidate dataset has a local `dataset.json`.
    """
    best_dataset: str | None = None
    best_size: int | None = None
    for dataset_key in candidates:
        dataset_json_path = data_root / dataset_key / "dataset.json"
        if not dataset_json_path.exists():
            continue
        with open(dataset_json_path, encoding="utf-8") as dataset_file:
            payload = json.load(dataset_file)
        dataset_size = int(payload.get("dataset_info", {}).get("total_questions", len(payload.get("questions", []))))
        if best_size is None or dataset_size < best_size:
            best_dataset = dataset_key
            best_size = dataset_size
    if best_dataset is None:
        raise RuntimeError(
            "No local ViDoRe dataset found. Download one first (e.g. vidore_v3_computer_science)."
        )
    return best_dataset


def _build_stage_command(script_name: str, args: list[str]) -> list[str]:
    """Build a python command for one staged script.

    Args:
        script_name: Script filename inside `scripts/staged`.
        args: CLI args for the script.

    Returns:
        Shell-safe command token list for `subprocess.run`.
    """
    script_path = project_root / "scripts" / "staged" / script_name
    return [sys.executable, str(script_path), *args]


def _run_command(command: list[str], env: dict[str, str], dry_run: bool) -> None:
    """Run one command (or print it when dry-run is enabled).

    Args:
        command: Process command tokens.
        env: Environment variables for subprocess.
        dry_run: Whether to only print commands.
    """
    printable = " ".join(command)
    print(f"[experiment] command: {printable}", flush=True)
    if dry_run:
        return
    subprocess.run(command, check=True, env=env, cwd=str(project_root))


def _resolve_run_ids(
    dataset_key: str,
    k_values: list[int],
    chunking_strategies: list[str],
) -> list[str]:
    """Resolve run IDs for the requested dense chunking sweep.

    Args:
        dataset_key: Dataset key used for retrieval.
        k_values: Requested top-k values.
        chunking_strategies: Requested chunking strategies.

    Returns:
        Run IDs sorted by creation time, latest per (strategy, k) pair.
    """
    normalized_dataset_key = normalize_dataset_key(dataset_key)
    rows = read_jsonl(RUN_INDEX_PATH)
    selected: dict[tuple[str, int], dict] = {}

    for row in rows:
        spec = row.get("spec", {})
        if normalize_dataset_key(str(spec.get("dataset_key", ""))) != normalized_dataset_key:
            continue
        if str(spec.get("rag_variant", "")) != "dense_base":
            continue
        strategy = str(spec.get("chunking_strategy", "fixed_length"))
        top_k = int(spec.get("top_k", -1))
        if strategy not in chunking_strategies or top_k not in k_values:
            continue
        if row.get("stage_status", {}).get("retrieval") != "completed":
            continue
        key = (strategy, top_k)
        previous = selected.get(key)
        if previous is None or str(row.get("created_at", "")) > str(previous.get("created_at", "")):
            selected[key] = row

    expected_total = len(chunking_strategies) * len(k_values)
    if len(selected) != expected_total:
        missing = []
        for strategy in chunking_strategies:
            for top_k in k_values:
                if (strategy, top_k) not in selected:
                    missing.append(f"{strategy}@k{top_k}")
        raise RuntimeError(f"Missing retrieval runs for combinations: {', '.join(missing)}")

    ordered_rows = sorted(selected.values(), key=lambda row: str(row.get("created_at", "")))
    return [str(row["run_id"]) for row in ordered_rows]


def _build_experiment_env(seed: int) -> dict[str, str]:
    """Build deterministic-friendly environment for staged scripts.

    Args:
        seed: Global seed for Python and numeric libs.

    Returns:
        Environment mapping for subprocess calls.
    """
    random.seed(seed)
    np.random.seed(seed)
    try:
        import torch

        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)
    except Exception:
        pass

    experiment_env = os.environ.copy()
    experiment_env["PYTHONHASHSEED"] = str(seed)
    experiment_env.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    experiment_env.setdefault("TOKENIZERS_PARALLELISM", "false")
    return experiment_env


def parse_args() -> argparse.Namespace:
    """Parse CLI args for dense chunking strategy experiments.

    Returns:
        Parsed CLI namespace.
    """
    parser = argparse.ArgumentParser(
        description="DenseRAG chunking strategy sweep with deterministic + LLM-judge evaluation."
    )
    parser.add_argument(
        "--dataset",
        type=str,
        default="",
        help=(
            "ViDoRe dataset key. If omitted, auto-selects smallest available local ViDoRe "
            "(among computer_science/hr/industrial/physics)."
        ),
    )
    parser.add_argument(
        "--chunking-strategies",
        type=str,
        default=",".join(DEFAULT_CHUNKING_STRATEGIES),
        help="Comma-separated chunking strategies (fixed_length,sentence,paragraph,semantic,hybrid).",
    )
    parser.add_argument(
        "--k-values",
        type=str,
        default=",".join(str(k_value) for k_value in DEFAULT_K_VALUES),
        help="Comma-separated top-k values.",
    )
    parser.add_argument(
        "--questions-limit",
        type=int,
        default=-1,
        help="Max questions per run. Negative means all questions.",
    )
    parser.add_argument(
        "--max-documents",
        type=int,
        default=-1,
        help="Max indexed documents per run. Negative means all documents.",
    )
    parser.add_argument(
        "--max-pages",
        type=int,
        default=-1,
        help="Max pages per indexed document. Negative means all pages.",
    )
    parser.add_argument(
        "--judge-model",
        type=str,
        default="",
        help="Optional model override for stage-4 LLM-as-judge.",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Global deterministic seed for this experiment runner.",
    )
    parser.add_argument(
        "--force-rerun",
        action="store_true",
        help="Force stage-1 retrieval reruns even when matching completed runs exist.",
    )
    parser.add_argument(
        "--no-progress",
        action="store_true",
        help="Disable progress bars in called stage scripts.",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Print the staged commands without executing them.",
    )
    return parser.parse_args()


def main() -> None:
    """Run the dense chunking strategy experiment pipeline."""
    args = parse_args()
    ensure_local_env_defaults()

    dataset_key = (
        normalize_dataset_key(args.dataset)
        if args.dataset
        else _find_smallest_local_vidore_dataset(
            data_root=project_root / "data",
            candidates=VIDORE_DATASET_CANDIDATES,
        )
    )
    chunking_strategies = _parse_csv(args.chunking_strategies)
    k_values = [int(raw) for raw in _parse_csv(args.k_values)]
    run_env = _build_experiment_env(seed=args.seed)

    print(
        f"[experiment] dataset={dataset_key} strategies={chunking_strategies} k_values={k_values}",
        flush=True,
    )
    print(
        "[experiment] metrics plan: deterministic retrieval metrics (stage-3) + "
        "LLM-as-judge metrics (stage-4)",
        flush=True,
    )

    stage_1_args = [
        "--datasets",
        dataset_key,
        "--rag-variants",
        "dense_base",
        "--chunking-strategies",
        ",".join(chunking_strategies),
        "--k-values",
        ",".join(str(top_k) for top_k in k_values),
        "--questions-limit",
        str(args.questions_limit),
        "--max-documents",
        str(args.max_documents),
        "--max-pages",
        str(args.max_pages),
    ]
    if args.no_progress:
        stage_1_args.append("--no-progress")
    if args.force_rerun:
        stage_1_args.append("--force-rerun")

    _run_command(
        _build_stage_command("01_retrieve_chunks.py", stage_1_args),
        env=run_env,
        dry_run=args.dry_run,
    )

    run_ids = _resolve_run_ids(
        dataset_key=dataset_key,
        k_values=k_values,
        chunking_strategies=chunking_strategies,
    )
    run_ids_csv = ",".join(run_ids)
    print(f"[experiment] resolved run_ids ({len(run_ids)}): {run_ids_csv}", flush=True)

    stage_2_args = ["--run-ids", run_ids_csv]
    stage_3_args = ["--run-ids", run_ids_csv]
    stage_4_args = ["--run-ids", run_ids_csv]
    if args.no_progress:
        stage_2_args.append("--no-progress")
    if args.judge_model:
        stage_4_args.extend(["--model", args.judge_model])

    _run_command(
        _build_stage_command("02_generate_answers.py", stage_2_args),
        env=run_env,
        dry_run=args.dry_run,
    )
    _run_command(
        _build_stage_command("03_evaluate_runs.py", stage_3_args),
        env=run_env,
        dry_run=args.dry_run,
    )
    _run_command(
        _build_stage_command("04_llm_judge_runs.py", stage_4_args),
        env=run_env,
        dry_run=args.dry_run,
    )

    print("[experiment] setup complete. Execute this script when ready.", flush=True)


if __name__ == "__main__":
    main()
