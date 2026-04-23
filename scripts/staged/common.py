"""Shared helpers for staged RAG retrieval/generation/evaluation scripts."""

from __future__ import annotations

import gc
import json
import os
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any

from src.components.augmentation.hyde import HyDE
from src.components.augmentation.reference_resolver import ReferenceResolver
from src.core.models import Chunk, SourceDocument
from src.datasets import (
    InsuranceQA,
    VidoreV3ComputerScience,
    VidoreV3Hr,
    VidoreV3Industrial,
    VidoreV3Physics,
    load_documents_from_dataset,
)
from src.pipelines.bm25_rag import BM25RAG
from src.pipelines.dense_rag import DenseRAG
from src.pipelines.e2graph_rag import E2GraphRAG

OUTPUT_ROOT = Path("outputs/staged_runs")
RUN_INDEX_PATH = OUTPUT_ROOT / "run_index.jsonl"

SUPPORTED_DATASETS = {
    "insuranceqa": InsuranceQA,
    "insurance_qa": InsuranceQA,
    "insuranceQA": InsuranceQA,
    "vidorev3_hr": VidoreV3Hr,
    "vidore_v3_hr": VidoreV3Hr,
    "vidorev3_computer_science": VidoreV3ComputerScience,
    "vidorev3computerscience": VidoreV3ComputerScience,
    "vidorev3ComputerScience": VidoreV3ComputerScience,
    "vidore_v3_computer_science": VidoreV3ComputerScience,
    "vidorev3_industrial": VidoreV3Industrial,
    "vidore_v3_industrial": VidoreV3Industrial,
    "vidorev3_physics": VidoreV3Physics,
    "vidore_v3_physics": VidoreV3Physics,
}

SUPPORTED_VARIANTS = {
    "dense_base",
    "dense_hyde",
    "dense_reference_solver",
    "e2graph_base",
    "e2graph_reference_solver",
    "bm25_rag",
}


@dataclass
class RunSpec:
    """Configuration for one pipeline run.

    Attributes:
        run_id: Unique run identifier.
        dataset_key: Dataset key in ``SUPPORTED_DATASETS``.
        rag_variant: Pipeline variant key.
        top_k: Retrieval depth.
        questions_limit: Optional max number of questions.
        max_documents: Optional max number of indexed documents.
        max_pages: Optional max pages per document.
        show_pbar: Whether progress bars are shown.
    """

    run_id: str
    dataset_key: str
    rag_variant: str
    top_k: int
    questions_limit: int | None
    max_documents: int
    max_pages: int
    show_pbar: bool
    chunking_strategy: str = "fixed_length"

    @property
    def use_reference_resolver(self) -> bool:
        """Return whether the selected variant uses reference resolution."""
        return self.rag_variant in {"dense_reference_solver", "e2graph_reference_solver"}

    @property
    def use_hyde(self) -> bool:
        """Return whether the selected variant uses HyDE."""
        return self.rag_variant == "dense_hyde"

    def to_dict(self) -> dict[str, Any]:
        """Convert run spec to a serializable dictionary."""
        return {
            "run_id": self.run_id,
            "dataset_key": self.dataset_key,
            "rag_variant": self.rag_variant,
            "top_k": self.top_k,
            "questions_limit": self.questions_limit,
            "max_documents": self.max_documents,
            "max_pages": self.max_pages,
            "show_pbar": self.show_pbar,
            "chunking_strategy": self.chunking_strategy,
            "use_reference_resolver": self.use_reference_resolver,
            "use_hyde": self.use_hyde,
        }


def ensure_local_env_defaults() -> None:
    """Set local embedding/LLM providers for staged runs."""
    os.environ.setdefault("EMBEDDING_PROVIDER", "local_gemma")
    os.environ.setdefault("LOCAL_EMBEDDING_MODEL", "google/embeddinggemma-300M")
    os.environ.setdefault("LLM_PROVIDER", "local_gemma")
    os.environ.setdefault("LOCAL_LLM_MODEL", "google/gemma-3-4b-it")
    os.environ.setdefault("LOCAL_LLM_DEVICE", "cuda")


def parse_csv_values(raw_values: str) -> list[str]:
    """Parse comma-separated values.

    Args:
        raw_values: Comma-separated string.

    Returns:
        List of stripped values.
    """
    return [value.strip() for value in raw_values.split(",") if value.strip()]


def now_timestamp() -> str:
    """Return UTC ISO timestamp."""
    return datetime.utcnow().isoformat(timespec="seconds") + "Z"


def make_run_id(dataset_key: str, rag_variant: str, top_k: int) -> str:
    """Build a deterministic run id prefix + timestamp suffix."""
    suffix = datetime.utcnow().strftime("%Y%m%dT%H%M%SZ")
    return f"{dataset_key}__{rag_variant}__k{top_k}__{suffix}"


def run_dir(run_id: str) -> Path:
    """Return run directory path."""
    return OUTPUT_ROOT / run_id


def normalize_dataset_key(dataset_key: str) -> str:
    """Normalize user-provided dataset key variants."""
    lowered = dataset_key.strip()
    if lowered in SUPPORTED_DATASETS:
        return lowered
    lowered = lowered.lower()
    if lowered in SUPPORTED_DATASETS:
        return lowered
    lowered = lowered.replace("-", "_")
    return lowered


def get_dataset(dataset_key: str):
    """Instantiate a dataset by key.

    Args:
        dataset_key: Key in ``SUPPORTED_DATASETS``.

    Returns:
        Dataset instance.

    Raises:
        ValueError: If the key is unknown.
    """
    normalized_key = normalize_dataset_key(dataset_key)
    if normalized_key not in SUPPORTED_DATASETS:
        supported = ", ".join(sorted(SUPPORTED_DATASETS))
        raise ValueError(f"Unsupported dataset '{dataset_key}'. Supported: {supported}")
    dataset_cls = SUPPORTED_DATASETS[normalized_key]
    return dataset_cls(root="data", download=True, force_download=False)


def find_completed_retrieval_for_spec(spec: RunSpec) -> dict[str, Any] | None:
    """Return latest completed retrieval run matching the specification.

    Args:
        spec: Candidate run spec.

    Returns:
        Matching run-index row when retrieval already completed, else ``None``.
    """
    rows = read_jsonl(RUN_INDEX_PATH)
    matched_rows: list[dict[str, Any]] = []
    normalized_dataset = normalize_dataset_key(spec.dataset_key)
    for row in rows:
        row_spec = row.get("spec", {})
        if row.get("stage_status", {}).get("retrieval") != "completed":
            continue
        if normalize_dataset_key(str(row_spec.get("dataset_key", ""))) != normalized_dataset:
            continue
        if str(row_spec.get("rag_variant")) != spec.rag_variant:
            continue
        if int(row_spec.get("top_k", -1)) != int(spec.top_k):
            continue
        if int(row_spec.get("max_documents", -9999)) != int(spec.max_documents):
            continue
        if int(row_spec.get("max_pages", -9999)) != int(spec.max_pages):
            continue
        if str(row_spec.get("chunking_strategy", "fixed_length")) != spec.chunking_strategy:
            continue
        row_questions_limit = row_spec.get("questions_limit")
        if row_questions_limit is None:
            row_questions_limit = -1
        spec_questions_limit = spec.questions_limit if spec.questions_limit is not None else -1
        if int(row_questions_limit) != int(spec_questions_limit):
            continue
        matched_rows.append(row)
    if not matched_rows:
        return None
    return max(matched_rows, key=lambda item: item.get("created_at", ""))


def _limit_documents_to_first_pages(documents: list[SourceDocument], max_pages: int) -> list[SourceDocument]:
    """Limit each source document to first ``max_pages`` pages."""
    if max_pages < 1:
        return documents
    limited_documents: list[SourceDocument] = []
    for document in documents:
        if not document.pages_content:
            limited_documents.append(document)
            continue
        pages = document.pages_content[:max_pages]
        limited_documents.append(
            SourceDocument(
                id=document.id,
                title=document.title,
                extension=document.extension,
                complete_content="\n".join(pages),
                description=document.description,
                labels=document.labels,
                pages_content=pages,
                metadata=document.metadata,
            )
        )
    return limited_documents


def load_documents_for_spec(spec: RunSpec) -> list[SourceDocument]:
    """Load and optionally preprocess documents for a run.

    Args:
        spec: Run configuration.

    Returns:
        Source documents list after optional limits.
    """
    dataset = get_dataset(spec.dataset_key)
    reference_resolver = ReferenceResolver() if spec.use_reference_resolver else None
    documents = load_documents_from_dataset(
        dataset_name=dataset.dataset_name,
        refresh_cache=False,
        reference_resolver=reference_resolver,
        proposition_extractor=None,
        use_legacy_pdf_parser=False,
        verbose=spec.show_pbar,
    )
    if spec.max_documents >= 1:
        documents = documents[: spec.max_documents]
    return _limit_documents_to_first_pages(documents, max_pages=spec.max_pages)


def build_rag_for_spec(spec: RunSpec):
    """Create a RAG instance for a run specification."""
    if spec.rag_variant not in SUPPORTED_VARIANTS:
        supported = ", ".join(sorted(SUPPORTED_VARIANTS))
        raise ValueError(f"Unsupported rag variant '{spec.rag_variant}'. Supported: {supported}")

    if spec.rag_variant == "dense_base":
        return DenseRAG(
            top_k=spec.top_k,
            chunking_strategy=spec.chunking_strategy,
            show_pbar=spec.show_pbar,
        )
    if spec.rag_variant == "dense_hyde":
        rag = DenseRAG(
            top_k=spec.top_k,
            chunking_strategy=spec.chunking_strategy,
            show_pbar=spec.show_pbar,
        )
        rag.query_augmenter = HyDE()
        return rag
    if spec.rag_variant == "dense_reference_solver":
        return DenseRAG(
            top_k=spec.top_k,
            chunking_strategy=spec.chunking_strategy,
            show_pbar=spec.show_pbar,
        )
    if spec.rag_variant == "bm25_rag":
        return BM25RAG(top_k=spec.top_k, use_hyde=False, show_pbar=spec.show_pbar)
    if spec.rag_variant == "e2graph_base":
        return E2GraphRAG(
            cache_folder_name=f".cache/staged_runs/{spec.run_id}",
            summary_tree_clustering_strategy="document",
            use_hyde_dense=False,
            retrieval_start="local",
            use_legacy_query=False,
            use_bm25_support_path_retrieval=False,
            use_reworked_occurrence_scoring=False,
            chunk_as_propositions_list=False,
            show_pbar=spec.show_pbar,
        )
    return E2GraphRAG(
        cache_folder_name=f".cache/staged_runs/{spec.run_id}",
        summary_tree_clustering_strategy="document",
        use_hyde_dense=False,
        retrieval_start="local",
        use_legacy_query=False,
        use_bm25_support_path_retrieval=False,
        use_reworked_occurrence_scoring=False,
        chunk_as_propositions_list=False,
        show_pbar=spec.show_pbar,
    )


def chunk_to_payload(chunk: Chunk) -> dict[str, Any]:
    """Serialize chunk to JSON-friendly dictionary."""
    labels = chunk.get_labels()
    return {
        "label": labels[0] if labels else "",
        "labels": labels,
        "content": chunk.get_content(),
        "document_id": chunk.document_id,
        "document_title": chunk.document_title,
        "page_span": chunk.page_span,
        "metadata": chunk.metadata,
    }


def chunk_from_payload(payload: dict[str, Any]) -> Chunk:
    """Build chunk object from persisted payload."""
    return Chunk(
        content=str(payload.get("content", "")),
        metadata=payload.get("metadata", {}) or {},
        document_id=payload.get("document_id"),
        document_title=payload.get("document_title"),
        page_span=payload.get("page_span"),
    )


def clear_cuda_cache() -> None:
    """Request CUDA allocator cleanup."""
    gc.collect()
    try:
        import torch

        if torch.cuda.is_available():
            torch.cuda.synchronize()
            torch.cuda.empty_cache()
    except ImportError:
        return


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    """Read JSONL file into list of dict rows."""
    rows: list[dict[str, Any]] = []
    if not path.exists():
        return rows
    with open(path, encoding="utf-8") as file:
        for raw_line in file:
            stripped = raw_line.strip()
            if stripped:
                rows.append(json.loads(stripped))
    return rows


def write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    """Write rows as JSONL."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as file:
        for row in rows:
            file.write(json.dumps(row, ensure_ascii=False) + "\n")


def write_json(path: Path, payload: dict[str, Any]) -> None:
    """Write JSON with indentation."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as file:
        json.dump(payload, file, ensure_ascii=False, indent=2)


def upsert_run_index_entry(entry: dict[str, Any]) -> None:
    """Insert or update one run entry in the run index JSONL file."""
    OUTPUT_ROOT.mkdir(parents=True, exist_ok=True)
    existing_rows = read_jsonl(RUN_INDEX_PATH)
    by_id = {row["run_id"]: row for row in existing_rows if "run_id" in row}
    current = by_id.get(entry["run_id"], {})
    current.update(entry)
    by_id[entry["run_id"]] = current
    ordered_rows = sorted(by_id.values(), key=lambda row: row.get("created_at", ""))
    write_jsonl(RUN_INDEX_PATH, ordered_rows)
