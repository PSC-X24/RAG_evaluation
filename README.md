# RAG Evaluation Framework

[![Python 3.12](https://img.shields.io/badge/python-3.12-blue.svg)](https://www.python.org/downloads/release/python-3120/)
[![uv](https://img.shields.io/endpoint?url=https://raw.githubusercontent.com/astral-sh/uv/main/assets/badge/v0.json)](https://github.com/astral-sh/uv)

A framework for benchmarking RAG pipelines — **DenseRAG** and **E2GraphRAG** — with query augmentation strategies (**HyDE**, **ReferenceResolver**) across IR and LLM-as-judge metrics.

## Results

Benchmarked on **ViDoRe V3 HR** (document-retrieval, top-k=10). Run [`notebooks/augmentation_comparison.ipynb`](notebooks/augmentation_comparison.ipynb) to reproduce.

| Config | P@10 | Recall | F1 | NDCG | MRR | Hit Rate | Ctx Rel | Faithful | Ans Corr |
|---|---|---|---|---|---|---|---|---|---|
| DenseRAG baseline | 0.327 | 0.598 | 0.356 | 0.774 | 0.713 | 0.921 | 0.459 | 0.247 | 0.305 |
| DenseRAG + HyDE | 0.323 | 0.575 | 0.350 | 0.748 | 0.677 | 0.893 | 0.299 | 0.339 | 0.226 |
| DenseRAG + ReferenceResolver | **0.328** | **0.609** | **0.360** | 0.773 | 0.710 | **0.925** | 0.506 | 0.564 | **0.324** |
| E2GraphRAG baseline | 0.229 | 0.251 | 0.199 | 0.309 | 0.395 | 0.572 | 0.358 | 0.629 | 0.217 |
| E2GraphRAG + HyDE | 0.231 | 0.254 | 0.201 | 0.312 | 0.396 | 0.575 | 0.327 | 0.698 | 0.233 |
| E2GraphRAG + ReferenceResolver | 0.228 | 0.255 | 0.200 | 0.308 | 0.392 | 0.575 | 0.371 | **0.710** | 0.217 |

## Demo

[`notebooks/demo.ipynb`](notebooks/demo.ipynb) — end-to-end benchmark of all six configurations on ViDoRe V3 HR. Cached results load without API keys (`FORCE_RERUN = False`).

## Overview

**DenseRAG** indexes document chunks with FAISS and retrieves the top-k nearest neighbours for each query. **E2GraphRAG** builds an entity-relationship graph over the corpus and retrieves via graph traversal, then re-ranks by occurrence scoring.

Both pipelines are evaluated with three augmentation settings: no augmentation (baseline), **HyDE** (query expansion via a hypothetical answer document generated at retrieval time), and **ReferenceResolver** (cross-reference resolution applied at index time). Evaluation covers standard IR metrics plus three LLM-as-judge metrics via RAGAS.

## Architecture

<details>
<summary>Evaluation pipeline</summary>

```mermaid
graph TD
    A["Dataset<br/>ViDoRe V3, PaulGrahamQA"] --> B["RAG Pipeline<br/>DenseRAG, E2GraphRAG"]
    B --> C["Retrieved Results<br/>Chunks + Query"]

    C --> D["RetrievalMetricsEvaluator<br/>evaluator.py"]

    D --> E["Retrieval Metrics Path"]
    D --> F["Custom LLM-as-Judge Path"]
    D --> G["RAGAS + Custom Metrics Path"]

    E --> E1["metrics.py<br/>Standard IR Metrics"]
    E1 --> E1a["Precision@k"]
    E1 --> E1b["Recall@k"]
    E1 --> E1c["F1 Score"]
    E1 --> E1d["NDCG@k"]
    E1 --> E1e["MRR@k"]
    E1 --> E1f["MAP@k"]

    F --> F1["llm_as_judge.py<br/>Custom LLM Scoring"]
    F1 --> F1c["answer_correctness_score"]
    F1c --> F2["batch_executor.py<br/>Rate Limited Parallel Execution"]

    G --> G1["e2graph_ragas_evaluator.py<br/>RAGAS Framework Integration"]
    G1 --> G1b["Context Relevance (RAGAS)"]
    G1 --> G1c["Faithfulness (RAGAS)"]
    G1 --> G1d["Answer Correctness (custom)"]

    E1a --> H["Evaluation Results"]
    F1c --> H
    G1b --> H
```

</details>

## Installation

**Requirements:** Python 3.12, [uv](https://github.com/astral-sh/uv)

```bash
git clone <repository-url>
cd RAG_evaluation
uv venv --seed && uv sync
```

Create a `.env` file with your API key:

```
MISTRAL_API_KEY=your_key_here
```

For local inference with Gemma (no cloud API needed):

```
LLM_PROVIDER=local_gemma
LOCAL_LLM_MODEL=google/gemma-3-4b-it
EMBEDDING_PROVIDER=local_gemma
LOCAL_EMBEDDING_MODEL=google/embeddinggemma-300M
```

## Datasets

| Dataset | Domain | Source |
|---|---|---|
| `paulgrahamQA` | Essays (text) | [laive/paulgrahamQA](https://huggingface.co/datasets/laive/paulgrahamQA) |
| `vidore_v3_hr` | Document PDFs | laive HuggingFace collection |
| `lafontaineQA` | Fables (text) | laive HuggingFace collection |

Download with the HuggingFace CLI (requires a token with read access to laive collections):

```bash
uv run hf download laive/paulgrahamQA --repo-type=dataset --local-dir ./data/paulgrahamQA
uv run hf download laive/vidore_v3_hr  --repo-type=dataset --local-dir ./data/vidore_v3_hr
```

## Tests

```bash
uv run pytest
```

## Configuration

Copy `config.example.yaml` to `config.yaml` and edit non-secret defaults. Key options:

| Key | Default | Description |
|---|---|---|
| `dataset.name` | `paulgrahamQA` | Active dataset |
| `e2graph_rag.retrieval_start` | `local` | Entry point: `path`, `local`, `occurrence`, `dense` |
| `e2graph_rag.use_hyde_dense` | `false` | Enable HyDE augmentation |
| `e2graph_rag.tree_clustering` | `entity-normalized` | Clustering strategy |
| `evaluation.llm_judge.max_calls_per_second` | `0.7` | LLM judge rate limit |
| `performance.max_threads` | `4` | Parallelism ceiling |
