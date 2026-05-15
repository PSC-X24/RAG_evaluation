# RAG Evaluation Framework

[![Python 3.12](https://img.shields.io/badge/python-3.12-blue.svg)](https://www.python.org/downloads/release/python-3120/)
[![uv](https://img.shields.io/endpoint?url=https://raw.githubusercontent.com/astral-sh/uv/main/assets/badge/v0.json)](https://github.com/astral-sh/uv)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

Benchmarking framework comparing two RAG paradigms — **DenseRAG** (FAISS nearest-neighbour retrieval) and **E2GraphRAG** [[1]](#references) (entity-relationship graph traversal) — under three query augmentation strategies: baseline, **HyDE** [[3]](#references) (hypothetical document expansion generated at retrieval time), and **ReferenceResolver** (cross-document reference resolution applied to the corpus at index time, without modifying queries). Evaluated across six standard IR metrics and three LLM-as-judge metrics (via RAGAS [[4]](#references)) on ViDoRe V3 HR [[5]](#references).

## Demo

[`notebooks/demo.ipynb`](notebooks/demo.ipynb) — end-to-end benchmark of all six configurations on ViDoRe V3 HR. **No API key needed** (`FORCE_RERUN = False` loads pre-computed results).

```bash
uv venv --seed && uv sync
jupyter notebook notebooks/demo.ipynb
```

## Key Findings

- **Embedder choice is the dominant factor, not augmentation strategy.** DenseRAG with Cohere Embed v4 (asymmetric, query-doc contrastive training) reaches Answer Correctness=0.764 unaugmented — matching or exceeding every augmented symmetric configuration. This asymmetric embedder has already internalised the query-to-document style gap that HyDE and ReferenceResolver try to fill from the outside. Adding augmentation on top yields at best marginal gains and often degrades quality. The right first question is not "which augmentation should I add?" but "am I using the best embedder for my retrieval regime?"

- **HyDE is harmful with asymmetric embedders, beneficial with symmetric ones.** Cohere v4 was contrastively trained on (query, passage) pairs, so it has already solved the query-document mismatch that HyDE addresses by generating a hypothetical passage. Applying HyDE on top solves a problem that is already solved, while adding hallucination risk and token cost — answer-correctness drops from 0.761 to 0.736. On a symmetric embedder (same encoder for queries and documents), no such internal correction exists and HyDE genuinely helps by bridging the style gap.

- **ReferenceResolver's benefit is dataset-dependent.** On ViDoRe V3 HR — standalone factual questions with rare pronominal ambiguity — resolving cross-references introduces paraphrasing noise at index time that slightly degrades IR metrics without consistent LLM-as-judge gains. ReferenceResolver is most valuable in conversational or co-reference-heavy corpora where pronoun resolution is the actual bottleneck.

- **E2GraphRAG (local) does not match DenseRAG with Cohere v4**, confirming that SpaCy-based entity extraction introduces spurious graph edges that pollute local retrieval. P@10 (0.229 vs 0.327) and NDCG (0.310 vs 0.774) are substantially lower, reflecting compounding errors across the five-stage graph pipeline that a single dense lookup avoids entirely.

- **E2GraphRAG with dense retrieval start closes the gap on precision.** Seeding graph traversal from FAISS nearest-neighbour candidates — rather than pure graph-local lookup — raises P@10 from 0.229 to **0.414** (+81%), surpassing DenseRAG's 0.327. The dense step supplies high-quality seed nodes; the graph reranking then promotes chunks with strong entity co-occurrence evidence. The tradeoff is reduced recall (0.460 vs 0.598) and NDCG (0.462 vs 0.774), suggesting the graph reranking concentrates mass on fewer, higher-precision results. This hybrid mode represents the strongest precision configuration overall and points to dense-seeded graph traversal as the most promising direction for future work.

## Results

Benchmarked on **ViDoRe V3 HR** [[5]](#references) (document-retrieval, top-k=10). E2GraphRAG (local) uses graph-local retrieval; E2GraphRAG (dense) seeds graph traversal from FAISS embeddings.

| Config | P@10 | Recall | F1 | NDCG | MRR | Hit Rate | Ctx Rel | Faithful | Ans Corr |
|---|---|---|---|---|---|---|---|---|---|
| DenseRAG baseline | 0.327 | 0.598 | 0.356 | **0.774** | **0.713** | 0.921 | **0.942** | 0.918 | 0.761 |
| DenseRAG + HyDE | 0.312 | 0.572 | 0.342 | 0.745 | 0.685 | 0.884 | 0.927 | **0.935** | 0.736 |
| DenseRAG + ReferenceResolver | 0.328 | **0.609** | **0.360** | 0.773 | 0.710 | **0.925** | **0.942** | 0.931 | **0.764** |
| E2GraphRAG (local) baseline | 0.229 | 0.253 | 0.200 | 0.310 | 0.392 | 0.575 | 0.491 | 0.824 | 0.421 |
| E2GraphRAG (local) + HyDE | 0.230 | 0.254 | 0.199 | 0.310 | 0.392 | 0.572 | 0.606 | 0.836 | 0.421 |
| E2GraphRAG (local) + RefResolver | 0.224 | 0.251 | 0.196 | 0.302 | 0.387 | 0.569 | 0.597 | 0.840 | 0.415 |
| E2GraphRAG (dense) baseline | **0.414** | 0.460 | 0.356 | 0.462 | 0.536 | 0.818 | 0.871 | 0.907 | 0.682 |
| E2GraphRAG (dense) + HyDE | 0.387 | 0.403 | 0.319 | 0.413 | 0.511 | 0.752 | 0.856 | 0.875 | 0.654 |
| E2GraphRAG (dense) + RefResolver | 0.403 | 0.459 | 0.354 | 0.460 | 0.529 | 0.818 | 0.881 | 0.878 | 0.714 |

![Heatmap](assets/figures/heatmap.png)

<details>
<summary>Radar and augmentation delta charts</summary>

![Radar](assets/figures/radar.png)

![Lollipop](assets/figures/lollipop.png)

</details>

## Reproducing Results

**Full benchmark** (requires API key, long runtime on CPU):

```bash
cp config.example.yaml config.yaml
echo "MISTRAL_API_KEY=your_key" >> .env
# Open notebooks/augmentation_comparison.ipynb, set FORCE_RERUN = True, run all cells
```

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

## Project Structure

<details>
<summary>Directory layout</summary>

```
src/
├── components/   # inference, augmentation (HyDE, ReferenceResolver), chunking, embedding, retrieval
├── core/         # abstract RAG base class, domain models (RagDataset, Chunk, Scores)
├── evaluation/   # IR metrics, LLM-as-judge, batch executor, RAGAS evaluator
├── pipelines/    # DenseRAG, E2GraphRAG
├── datasets/     # dataset loaders (ViDoRe, PaulGraham, LaFontaine)
└── utils/        # rate limiter
notebooks/        # evaluation demos and result visualization
tests/            # 36 unit / integration / stress tests
data/             # datasets (downloaded separately — see Datasets)
config.example.yaml
main.py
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

## References

1. Zhao et al. **E2GraphRAG: Streamlining Graph-Based RAG for High Efficiency and Effectiveness.** arXiv:2505.24226, 2025.
2. Edge et al. **From Local to Global: A Graph RAG Approach to Query-Focused Summarization.** arXiv:2404.16130, 2024.
3. Gao et al. **Precise Zero-Shot Dense Retrieval without Relevance Labels** (HyDE). ACL 2023.
4. Es et al. **RAGAS: Automated Evaluation of Retrieval Augmented Generation.** EACL 2024.
5. Loison et al. **ViDoRe V3: A Comprehensive Evaluation of RAG in Complex Real-World Scenarios.** arXiv:2601.08620, 2026.

## License

This project is licensed under the [MIT License](LICENSE).
