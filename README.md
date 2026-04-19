# RAG Evaluation Framework

A simple framework for evaluating RAG (Retrieval-Augmented Generation) systems.

## Contributing

Read **[CONTRIBUTING.md](CONTRIBUTING.md)** for **layout** (`core` / `components` / `pipelines`), **import rules** (no top-level `src.components` barrel; explicit module paths), **naming** (snake_case files, PascalCase classes), **Ruff** (enabled rules and ignores in `pyproject.toml`), and **configuration** (secrets in **`.env`** now; non-secret defaults in a root **`config.yaml`** planned).

## Quick Start

### Installation Tutorial (uv only)

**Step 1: Clone and setup with uv**
```bash
# Clone the repository
git clone <repository-url>
cd RAG_evaluation

# Create the project virtual environment (Python version from pyproject.toml)
uv venv --seed

# Install all project dependencies from pyproject.toml / uv.lock
uv sync
```

### 2. API Keys
Create a `.env` file with your Mistral API key:
```
MISTRAL_API_KEY=your_api_key_here
```
Get your API key from: https://console.mistral.ai/api-keys

### 2.b Local setup on `/Data` (Gemma defaults)

To avoid filling your home directory, keep Hugging Face caches on `/Data`:

```bash
export XDG_CACHE_HOME=/Data/$USER/.cache
export HF_HOME=/Data/$USER/.cache/huggingface
export HUGGINGFACE_HUB_CACHE=/Data/$USER/.cache/huggingface/hub
export HF_DATASETS_CACHE=/Data/$USER/.cache/huggingface/datasets
# export TRANSFORMERS_CACHE=/Data/$USER/.cache/huggingface/transformers
export HF_HOME=/Data/$USER/.cache/huggingface/transformers
mkdir -p /Data/$USER/.cache/huggingface/{hub,datasets,transformers}
```

Set local providers as defaults in `.env`:

```bash
LLM_PROVIDER=local_gemma
LOCAL_LLM_MODEL=google/gemma-3-4b-it
LOCAL_LLM_DEVICE=cuda
EMBEDDING_PROVIDER=local_gemma
LOCAL_EMBEDDING_MODEL=google/embeddinggemma-300M
```

Authorize Hugging Face access (accept model licenses in the browser, then login):
- [google/embeddinggemma-300m](https://huggingface.co/google/embeddinggemma-300m)
- [google/gemma-3-4b-it](https://huggingface.co/google/gemma-3-4b-it)

```bash
uv run huggingface-cli login
```

### 3. Download Datasets
Requires a hf token with read access to laive collections.
```bash
# Run CLI tools inside the uv environment
uv run hf auth login
uv run hf download laive/paulgrahamQA --repo-type=dataset --local-dir ./data/paulgrahamQA
uv run hf download laive/financeQA --repo-type=dataset --local-dir ./data/financeQA
# Or use the helper script:
uv run python scripts/download_datasets.py --dataset paulgrahamQA financeQA
# ViDoRe v3 subsets are also supported:
uv run python scripts/download_datasets.py --dataset vidore_v3_hr
```

### 4. Run
```bash
uv run python main.py
```

### 5. Notes
- This project is managed with `uv`; `requirements.txt` is intentionally not used.
- On first execution, spaCy may download and install `en_core_web_lg`, which can take time and disk space (~400MB).

### 6. Run tests
```bash
# Run all tests
uv run pytest

# Run a specific test file
uv run pytest tests/test_llm_client.py
```

### 7. Target layout (`src/`)

Implemented today: **`src/core/architecture/`** (RAG interfaces; modules are **snake_case**, e.g. `chunking`, `rag`, `index_retrieve`) and **`src/core/models/`** (datasets, documents, scores). **`RateLimiter`** lives in **`src/utils/inference/rate_limiter.py`** and is re-exported from **`src.core.models`**. Import from `src.core.architecture.<module>` and `src.core.models` (not the old `src.architecture` / `src.document_models` paths).

src/
  core/
    architecture/        # chunking, index_retrieve, inference, rag, query_augmenter (interfaces)
    models/              # RagDataset, SourceDocument, …
  components/
    chunking/            # BaselineChunker, PropositionChunker, tokenizer (see src.components.chunking)
    embedding/           # embedding_client
    inference/           # llm_client, mistralInference
    retrieval/
      bm25/
      metadata_filtering/
    augmentation/        # HyDE, ReferenceResolver, Propositions
  pipelines/
    dense_rag/           # snake_case modules: dense_rag.py, dense_indexer_retriever.py, …
    e2graph_rag/         # e2graph_rag.py, e2graph_indexer_retriever.py, …
  datasets/              # datasets use core/models objects
    vidoreV3hr
    vidoreV3energy
    ...
    financeQA
    insuranceQA
  evaluation/
    __init__.py          # RetrievalMetricsEvaluator, binary_score, metric helpers
    evaluator.py
    llm_as_judge.py
    metrics.py
    prompt/                # judge prompts (e.g. en.json)


### 8 Changelog

- Added pytorch-like datasets management: from src.datasets import FinanceQA, VidoreV3Hr
- Datasets can be downloaded in a consistent way in one line: FinanceQA(root="data", download=True)
- Renamed MistralRAG to DenseRAG with backward compatibility
- Added a notebook to show how to use datasets and run a basic RAG. useful to experiment with the few pipeline we have at the moment
- Fixed setup problem, removed `requirements.txt`, `setup.py` and `python-version` since we only use uv for setup.
- Fixed some tests which assumed existing data when not. TODO: add fixtures for meta data filtering tests (which is skipped for now)
- Core refactor: `architecture` and `document_models` live under `src/core/`; imports use `src.core.architecture` and `src.core.models`.
- Removed duplicate `core/models/classes.py` in favor of split modules; `RateLimiter` is implemented under `src/utils/inference/` and re-exported from `src.core.models`.
- Phase 2: chunking, embedding, inference, retrieval, and augmentation live under `src/components/`; pipelines are `dense_rag/` and `e2graph_rag/`. See [CONTRIBUTING.md](CONTRIBUTING.md) for import conventions.

## Evaluation Pipeline

The framework evaluates RAG systems through three parallel evaluation paths:

```mermaid
graph TD
    A["📊 Dataset<br/>ViDoRe V3, HotpotQA"] --> B["🔄 RAG Pipeline<br/>DenseRAG, E2GraphRAG"]
    B --> C["📋 Retrieved Results<br/>Chunks + Query"]
    
    C --> D["🎯 RetrievalMetricsEvaluator<br/>evaluator.py"]
    
    D --> E["📈 Retrieval Metrics Path"]
    D --> F["🤖 Custom LLM-as-Judge Path"]
    D --> G["⚡ RAGAS + Custom Metrics Path"]
    
    E --> E1["metrics.py<br/>Standard IR Metrics"]
    E1 --> E1a["✓ Precision@k<br/>Fraction of retrieved that are relevant"]
    E1 --> E1b["✓ Recall@k<br/>Fraction of relevant that were retrieved"]
    E1 --> E1c["✓ F1 Score<br/>Harmonic mean of precision & recall"]
    E1 --> E1d["✓ NDCG@k<br/>Quality of ranking order"]
    E1 --> E1e["✓ MRR@k<br/>Rank of first relevant item"]
    E1 --> E1f["✓ MAP@k<br/>Average precision across ranks"]
    
    F --> F1["llm_as_judge.py<br/>Custom LLM Scoring"]
    F1 --> F1c["🟠 answer_correctness_score<br/>Is answer factually correct?<br/>(RAGAS doesn't provide this)"]
    F1c --> F2["batch_executor.py<br/>Rate Limited Parallel Execution"]
    F2 --> F3["llm_parsing_utils.py<br/>Parse LLM Responses"]
    
    G --> G1["e2graph_ragas_evaluator.py<br/>RAGAS Framework Integration"]
    G1 --> G1a["dataset_mappers.py<br/>Standardize formats"]
    
    G1 --> G1_rel["_evaluate_context_relevance_batch()"]
    G1 --> G1_faith["_evaluate_faithfulness_batch()"]
    G1 --> G1_corr["answer_correctness_score_batch()<br/>from llm_as_judge.py"]
    
    G1_rel --> G1b["🔴 RAGAS Context Relevance<br/>Official RAGAS async metric<br/>Does context contain query info?"]
    G1_faith --> G1c["🔴 RAGAS Faithfulness<br/>Official RAGAS async metric<br/>Answer grounded in context?"]
    G1_corr --> G1d["🟠 Custom Answer Correctness<br/>LLM judge from llm_as_judge.py<br/>Factually correct vs ground truth?"]
    
    E1a --> H["✅ Evaluation Results<br/>Scores JSON"]
    F1c --> H
    G1b --> H
    
    style A fill:#e3f2fd
    style B fill:#f3e5f5
    style C fill:#fff3e0
    style D fill:#e8f5e9,stroke:#4caf50,stroke-width:3px
    style E1 fill:#f1f8e9
    style F2 fill:#ffe0b2
    style G1 fill:#fce4ec
    style G1_rel fill:#fce4ec
    style G1_faith fill:#fce4ec
    style G1_corr fill:#ffe0b2
    style G1b fill:#ffcdd2
    style G1c fill:#ffcdd2
    style G1d fill:#ffe0b2
    style H fill:#c8e6c9,stroke:#2e7d32,stroke-width:2px
```

### What Each Metric Measures

**Retrieval Metrics** (ranking quality of retrieved documents):
- **Precision@k** — Of top-k results, how many are actually relevant?
- **Recall@k** — Of all relevant documents, how many were retrieved in top-k?
- **F1 Score** — Balance between precision and recall (0=bad, 1=perfect)
- **NDCG@k** — Does ranking put relevant items at the top? (accounts for position)
- **MRR@k** — How quickly is the first relevant item found? (1/rank)
- **MAP@k** — Average precision computed across all relevant items

**Custom LLM-as-Judge Metrics** (RAGAS doesn't provide these):
- **Answer Correctness** *(Custom)* — Is the answer factually correct vs. ground truth?

**RAGAS Metrics** (official framework - uses RAGAS library):
- **🔴 Context Relevance** *(RAGAS Official)* — Does context contain information needed to answer the query?
- **🔴 Faithfulness** *(RAGAS Official)* — Is the answer grounded in the retrieved context without hallucinations?
- **🟠 Answer Correctness** *(Custom, via llm_as_judge.py)* — Factually correct vs. expected answer (custom metric bridged into RAGAS pipeline)

### Core Components & File Mapping

| Component | File | Responsibility | Called By |
|-----------|------|-----------------|-----------|
| **Entry Point** | [`evaluator.py`](src/evaluation/evaluator.py) | Routes to appropriate evaluation path | Scripts, notebooks |
| **Retrieval Metrics** | [`metrics.py`](src/evaluation/metrics.py) | Standard IR metrics (precision, recall, F1, NDCG, MRR, MAP) | `evaluator.py` |
| **LLM Scoring** | [`llm_as_judge.py`](src/evaluation/llm_as_judge.py) | Batch LLM scoring (answer_correctness only - RAGAS provides faithfulness & context_relevance) | Custom evaluation workflows, RAGAS evaluator |
| **Batch Executor** | [`batch_executor.py`](src/evaluation/batch_executor.py) | Concurrent execution with rate limiting & retries | `llm_as_judge.py` |
| **Response Parsing** | [`llm_parsing_utils.py`](src/evaluation/llm_parsing_utils.py) | Parse LLM responses (YES/NO, structured outputs) | `llm_as_judge.py` |
| **RAGAS Integration** | [`e2graph_ragas_evaluator.py`](src/evaluation/e2graph_ragas_evaluator.py) | RAGAS metrics + custom LLM judge for E2GraphRAG | E2GraphRAG workflows |
| **Dataset Mapping** | [`dataset_mappers.py`](src/evaluation/dataset_mappers.py) | Standardize dataset formats (ViDoRe V3, HotpotQA) | `e2graph_ragas_evaluator.py` |

### Call Sequences

**Standard Retrieval Evaluation:**
```
RetrievalMetricsEvaluator.evaluate()
  → metrics.precision_at_k(), recall_at_k(), f1_score(), ndcg_at_k(), mrr_at_k(), map_at_k()
  → Updates RagAnswer.scores in-place
```

**LLM-as-Judge Evaluation:**
```
llm_as_judge.binary_score_batch()
  → batch_executor.BatchExecutor.execute()
    → rate_limiter.wait_for_batch()  [applies rate limiting]
    → ThreadPoolExecutor.submit()  [parallel scoring]
      → binary_score()  [per-item LLM call]
        → llm_parsing_utils.parse_yes_no()  [parse response]
  → Returns list[float] scores
```

**RAGAS Evaluation:**
```
e2graph_ragas_evaluator.evaluate_batch()
  → dataset_mappers.map_vidore_v3() or map_hotpotqa()  [standardize format]
  → llm_as_judge.answer_correctness_score_batch()  [custom metric]
  → RAGAS context_relevance & faithfulness metrics  [official metrics]
  → Returns list[dict] with all scores
```