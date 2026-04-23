"""Stage 1: retrieve chunks and persist run artifacts as JSONL."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Any

from tqdm import tqdm

project_root = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(project_root))

from scripts.staged.common import (
    OUTPUT_ROOT,
    RunSpec,
    build_rag_for_spec,
    chunk_to_payload,
    clear_cuda_cache,
    ensure_local_env_defaults,
    find_completed_retrieval_for_spec,
    get_dataset,
    load_documents_for_spec,
    make_run_id,
    normalize_dataset_key,
    now_timestamp,
    parse_csv_values,
    run_dir,
    upsert_run_index_entry,
    write_json,
    write_jsonl,
)


def _build_run_specs(args: argparse.Namespace) -> list[RunSpec]:
    """Create run specs from CLI sweeps."""
    dataset_keys = parse_csv_values(args.datasets)
    rag_variants = parse_csv_values(args.rag_variants)
    k_values = [int(k) for k in parse_csv_values(args.k_values)]
    chunking_strategies = parse_csv_values(args.chunking_strategies)
    show_pbar = not args.no_progress

    run_specs: list[RunSpec] = []
    for dataset_key in dataset_keys:
        normalized_dataset_key = normalize_dataset_key(dataset_key)
        for rag_variant in rag_variants:
            for top_k in k_values:
                for strategy in chunking_strategies:
                    run_specs.append(
                        RunSpec(
                            run_id=make_run_id(
                                normalized_dataset_key,
                                f"{rag_variant}_{strategy}",
                                top_k,
                            ),
                            dataset_key=normalized_dataset_key,
                            rag_variant=rag_variant,
                            top_k=top_k,
                            questions_limit=args.questions_limit,
                            max_documents=args.max_documents,
                            max_pages=args.max_pages,
                            show_pbar=show_pbar,
                            chunking_strategy=strategy,
                        )
                    )
    return run_specs


def _retrieve_for_run(spec: RunSpec) -> dict[str, Any]:
    """Execute retrieval for a single run and persist artifacts."""
    dataset = get_dataset(spec.dataset_key)
    rag = build_rag_for_spec(spec)
    documents = load_documents_for_spec(spec)
    rag.initialize_from_documents(documents)

    questions = list(dataset.questions.values())
    if spec.questions_limit is not None and spec.questions_limit >= 0:
        questions = questions[: spec.questions_limit]

    retrieval_rows: list[dict[str, Any]] = []
    question_iterator = tqdm(
        questions,
        desc=f"{spec.run_id}: retrieve",
        unit="q",
        disable=not spec.show_pbar,
    )
    for question in question_iterator:
        chunks = rag.retrieved_chunks_for_prompt(question.question, top_k=spec.top_k)
        retrieval_rows.append(
            {
                "run_id": spec.run_id,
                "dataset_key": spec.dataset_key,
                "dataset_name": dataset.dataset_name,
                "rag_variant": spec.rag_variant,
                "top_k": spec.top_k,
                "question_id": question.id,
                "question": question.question,
                "expected_answer": question.answer,
                "relevant_chunks": question.relevant_chunks,
                "retrieved_chunks": [chunk_to_payload(chunk) for chunk in chunks],
                "retrieved_at": now_timestamp(),
            }
        )

    current_run_dir = run_dir(spec.run_id)
    retrieval_path = current_run_dir / "retrieval.jsonl"
    config_path = current_run_dir / "config.json"
    write_jsonl(retrieval_path, retrieval_rows)
    write_json(
        config_path,
        {
            "run_id": spec.run_id,
            "created_at": now_timestamp(),
            "stage": "retrieval",
            "spec": spec.to_dict(),
            "dataset_name": dataset.dataset_name,
            "n_documents": len(documents),
            "n_questions": len(retrieval_rows),
        },
    )
    clear_cuda_cache()
    return {
        "run_id": spec.run_id,
        "created_at": now_timestamp(),
        "spec": spec.to_dict(),
        "dataset_name": dataset.dataset_name,
        "stage_status": {
            "retrieval": "completed",
            "generation": "pending",
            "evaluation": "pending",
        },
        "artifacts": {
            "config": str(config_path),
            "retrieval": str(retrieval_path),
        },
    }


def parse_args() -> argparse.Namespace:
    """Parse command line arguments."""
    parser = argparse.ArgumentParser(description="Stage 1: retrieve chunks only and persist JSONL artifacts.")
    parser.add_argument(
        "--datasets",
        type=str,
        default="vidore_v3_hr",
        help="Comma-separated dataset keys (e.g. vidore_v3_hr,vidore_v3_industrial).",
    )
    parser.add_argument(
        "--rag-variants",
        type=str,
        default="dense_base,e2graph_base,dense_hyde,dense_reference_solver,e2graph_reference_solver",
        help="Comma-separated rag variants.",
    )
    parser.add_argument(
        "--k-values",
        type=str,
        default="5",
        help="Comma-separated top-k values.",
    )
    parser.add_argument(
        "--chunking-strategies",
        type=str,
        default="fixed_length",
        help="Comma-separated chunking strategies used by DenseRAG (fixed_length,sentence,paragraph,semantic,hybrid).",
    )
    parser.add_argument(
        "--questions-limit",
        type=int,
        default=10,
        help="Max questions per run (negative keeps all questions).",
    )
    parser.add_argument(
        "--max-documents",
        type=int,
        default=2,
        help="Max documents indexed per run (negative keeps all).",
    )
    parser.add_argument(
        "--max-pages",
        type=int,
        default=2,
        help="Max pages per document (negative keeps all).",
    )
    parser.add_argument(
        "--no-progress",
        action="store_true",
        help="Disable tqdm progress bars.",
    )
    parser.add_argument(
        "--force-rerun",
        action="store_true",
        help="Rerun retrieval even when an equivalent completed run already exists in run_index.jsonl.",
    )
    return parser.parse_args()


def main() -> None:
    """Run stage-1 retrieval sweep."""
    args = parse_args()
    ensure_local_env_defaults()
    OUTPUT_ROOT.mkdir(parents=True, exist_ok=True)
    run_specs = _build_run_specs(args)
    for spec in run_specs:
        if not args.force_rerun:
            previous = find_completed_retrieval_for_spec(spec)
            if previous is not None:
                print(
                    "[retrieval] skipped existing "
                    f"{spec.dataset_key} {spec.rag_variant} k={spec.top_k} "
                    f"(run_id={previous.get('run_id', 'unknown')})"
                )
                continue
        index_row = _retrieve_for_run(spec)
        upsert_run_index_entry(index_row)
        print(f"[retrieval] completed {spec.run_id}")


if __name__ == "__main__":
    main()
