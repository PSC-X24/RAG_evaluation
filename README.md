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
export TRANSFORMERS_CACHE=/Data/$USER/.cache/huggingface/transformers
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