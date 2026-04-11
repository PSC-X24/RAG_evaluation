# Contributing

## Imports

- Use explicit paths: `from src.components.<area>.<module> import ...` (for example `src.components.inference.llm_client`). Do **not** import from `src.components` as a flat package.
- Domain models: `from src.core.models import ...` (prefer the package root over `src.core.models.document` and similar submodules when symbols are re-exported there).
- RAG interfaces: `from src.core.architecture.<snake_case_module> import ...` (for example `chunking`, `rag`, `index_retrieve`, `inference`, `query_augmenter`). You can also use `from src.core.architecture import RAG, Chunker, ...` when re-exports suffice.
- **Rate limiting:** implementation in `src.utils.inference.rate_limiter`; import **`RateLimiter`** via `from src.utils.inference import RateLimiter` to match the rest of the codebase.
- **Pipeline packages** (`src.pipelines.dense_rag`, `src.pipelines.e2graph_rag`): implementation modules are **snake_case** (e.g. `dense_rag.py`, `dense_indexer_retriever.py`, `e2graph_rag.py`). Prefer `from src.pipelines.dense_rag import DenseRAG` (package `__init__`) for public entry points.
- **Evaluation:** `from src.evaluation import RetrievalMetricsEvaluator, binary_score, stub_binary_score, ...` for the stable surface. ``binary_score(..., use_llm=False)`` (default) is a **stub** (no LLM); use ``use_llm=True`` and a real client for judging. ``src.evaluation.metrics`` and other submodules remain valid for granular imports.

## Naming

- **Modules and packages:** `snake_case` (file and directory names).
- **Classes:** `PascalCase`.

## Docstring style

**Deferred:** **PyTorch-style docstrings** (structure and tone aligned with PyTorch documentation—detailed `Args` / `Returns`, etc.) are **planned** for this codebase but **not enforced** today. Ruff’s pydocstyle-related ignores (`D100`, `D102`, … in `pyproject.toml`) reflect that deferral until the convention is adopted project-wide.

## Configuration

- **Secrets** (API keys): `.env` only; never commit secrets.
- **Non-secret defaults** (paths, model names, thresholds): a root `config.yaml` is planned; until then use env vars or constructor arguments as in existing code.

## Linting (Ruff)

Settings live in `pyproject.toml` under `[tool.ruff]` and `[tool.ruff.lint]`.

- **Line length:** 120.
- **Enabled rule sets:** `E`, `W`, `F`, `I`, `UP`, `N` (`select`).

**Ignored rules** (see `ignore` in the same section):

| Code | Rationale (short) |
|------|-------------------|
| `E501` | Line length handled at 120; occasional long strings URLs. |
| `E722` | Bare `except` allowed where legacy or intentional broad catch. |
| `N812` | Lowercase imports as non-lowercase (e.g. single-letter aliases). |
| `D100`, `D102`, `D103`, `D105`, `D107` | Docstring style not enforced yet; see **Docstring style** (PyTorch conventions planned). |
| `N806`, `N803`, `N816` | Naming in scientific / ML code (constants, args, globals). |

`N999` (invalid module names) is **not** ignored: keep new files **snake_case** so Ruff stays clean.

Run: `uv run ruff check .` and `uv run ruff format .`.
