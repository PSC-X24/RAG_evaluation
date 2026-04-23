#!/usr/bin/env bash
set -euo pipefail

# Stage-1 matrix runner that launches ONE fresh Python process per run.
# This avoids keeping CUDA allocations across multiple (dataset, variant, k) combos.

ROOT_DIR="/Data/romain.poggi/RAG_evaluation"
UV_BIN="/users/eleves-a/2021/romain.poggi/.local/bin/uv"

DATASETS="${DATASETS:-vidore_v3_hr,vidore_v3_industrial}"
RAG_VARIANTS="${RAG_VARIANTS:-dense_base,e2graph_base,dense_hyde,dense_reference_solver,e2graph_reference_solver}"
K_VALUES="${K_VALUES:-3,5,7}"
QUESTIONS_LIMIT="${QUESTIONS_LIMIT:-12}"
MAX_DOCUMENTS="${MAX_DOCUMENTS:-2}"
MAX_PAGES="${MAX_PAGES:-2}"
NO_PROGRESS="${NO_PROGRESS:-1}"
FORCE_RERUN="${FORCE_RERUN:-0}"

IFS=',' read -r -a DATASET_ARR <<< "$DATASETS"
IFS=',' read -r -a VARIANT_ARR <<< "$RAG_VARIANTS"
IFS=',' read -r -a K_ARR <<< "$K_VALUES"

echo "Running stage-1 matrix with fresh process per run"
echo "datasets: $DATASETS"
echo "rag_variants: $RAG_VARIANTS"
echo "k_values: $K_VALUES"
echo "questions_limit=$QUESTIONS_LIMIT max_documents=$MAX_DOCUMENTS max_pages=$MAX_PAGES"

for dataset in "${DATASET_ARR[@]}"; do
  for variant in "${VARIANT_ARR[@]}"; do
    for k in "${K_ARR[@]}"; do
      echo ""
      echo "=== Stage1 run: dataset=${dataset} variant=${variant} k=${k} ==="
      cmd=(
        "$UV_BIN" run python scripts/staged/01_retrieve_chunks.py
        --datasets "$dataset"
        --rag-variants "$variant"
        --k-values "$k"
        --questions-limit "$QUESTIONS_LIMIT"
        --max-documents "$MAX_DOCUMENTS"
        --max-pages "$MAX_PAGES"
      )
      if [[ "$NO_PROGRESS" == "1" ]]; then
        cmd+=(--no-progress)
      fi
      if [[ "$FORCE_RERUN" == "1" ]]; then
        cmd+=(--force-rerun)
      fi

      (
        cd "$ROOT_DIR"
        "${cmd[@]}"
      )
    done
  done
done

echo ""
echo "Stage-1 matrix completed."
