"""ViDoRe v3 dataset classes with shared download/conversion logic."""

from __future__ import annotations

import csv
import json
from collections import defaultdict
from datetime import datetime
from pathlib import Path
from typing import ClassVar

from huggingface_hub import hf_hub_download, list_repo_files

from datasets import load_dataset as hf_load_dataset
from src.core.models import RagDataset
from src.datasets.datasets_loader import load_dataset


class VidoreV3(RagDataset):
    """Base class for ViDoRe v3 datasets.

    Subclasses must define:
      - `DATASET_NAME` (e.g. `vidore_v3_hr`)
      - `HF_REPO_ID` (e.g. `vidore/vidore_v3_hr`)
    """

    DATASET_NAME: ClassVar[str]
    HF_REPO_ID: ClassVar[str]
    SUPPORTED_LANGUAGES: ClassVar[set[str]] = {
        "english",
        "french",
        "spanish",
        "italian",
        "german",
        "portuguese",
    }
    LANGUAGE_ALIASES: ClassVar[dict[str, str]] = {
        "en": "english",
        "fr": "french",
        "es": "spanish",
        "it": "italian",
        "de": "german",
        "pt": "portuguese",
    }

    def __init__(
        self,
        root: str | Path = "data",
        download: bool = False,
        force_download: bool = False,
        question_languages: set[str] | None = None,
        **data: object,
    ) -> None:
        """Initialize a ViDoRe dataset from local files.

        Args:
            root: Base directory where dataset folders are stored.
            download: Whether to download and convert the dataset if needed.
            force_download: Whether to force re-downloading files.
            question_languages: Allowed languages for filtering questions.
                Defaults to {"english"}.
            **data: Internal pydantic payload for direct model construction.
        """
        if data:
            super().__init__(**data)
            return

        normalized_languages = self._normalize_requested_languages(question_languages)

        if download:
            self.download(root=root, force_download=force_download, question_languages=normalized_languages)

        if not self.check_integrity(root=root):
            raise RuntimeError(
                f"Dataset not found or incomplete at '{Path(root) / self.DATASET_NAME}'. "
                "Use download=True to download it."
            )

        loaded = load_dataset(self.DATASET_NAME, data_dir=Path(root))
        if loaded is None:
            raise RuntimeError(f"Failed to load dataset '{self.DATASET_NAME}'.")
        prepared_languages = self._parse_dataset_lang_metadata(loaded.lang)
        if prepared_languages and not prepared_languages.issubset(normalized_languages):
            raise RuntimeError(
                f"Dataset '{self.DATASET_NAME}' was prepared for lang='{loaded.lang}', "
                f"requested languages='{sorted(normalized_languages)}'. Re-download with "
                "download=True and force_download=True."
            )
        super().__init__(**loaded.model_dump())

    @classmethod
    def dataset_dir(cls, root: str | Path = "data") -> Path:
        """Return local directory path for this dataset.

        Args:
            root: Base directory where dataset folders are stored.

        Returns:
            Full path to the dataset folder.
        """
        return Path(root) / cls.DATASET_NAME

    @classmethod
    def check_integrity(cls, root: str | Path = "data") -> bool:
        """Check whether basic dataset files are present.

        Args:
            root: Base directory where dataset folders are stored.

        Returns:
            True if the dataset appears complete enough to load.
        """
        dataset_dir = cls.dataset_dir(root)
        documents_dir = dataset_dir / "documents"
        return (
            dataset_dir.exists()
            and (dataset_dir / "dataset.json").exists()
            and (dataset_dir / "index.csv").exists()
            and documents_dir.exists()
            and any(documents_dir.glob("*.pdf"))
        )

    @classmethod
    def download(
        cls,
        root: str | Path = "data",
        force_download: bool = False,
        question_languages: set[str] | None = None,
    ) -> None:
        """Download and convert this ViDoRe dataset.

        Args:
            root: Base directory where dataset folders are stored.
            force_download: Whether to force re-downloading files.
            question_languages: Allowed languages used to filter queries.
        """
        normalized_languages = cls._normalize_requested_languages(question_languages)
        dataset_dir = cls.dataset_dir(root)
        documents_dir = dataset_dir / "documents"
        dataset_dir.mkdir(parents=True, exist_ok=True)
        documents_dir.mkdir(parents=True, exist_ok=True)

        cls._download_pdfs(dataset_dir=dataset_dir, force_download=force_download)
        cls._build_project_files(dataset_dir=dataset_dir, question_languages=normalized_languages)

    @classmethod
    def _download_pdfs(cls, dataset_dir: Path, force_download: bool) -> None:
        """Download all PDF assets from the dataset repo.

        Args:
            dataset_dir: Local target folder for this dataset.
            force_download: Whether to force re-download.
        """
        files = list_repo_files(repo_id=cls.HF_REPO_ID, repo_type="dataset")
        pdf_files = sorted([f for f in files if f.startswith("pdfs/") and f.endswith(".pdf")])
        if not pdf_files:
            raise ValueError(f"No PDF files found in '{cls.HF_REPO_ID}'.")

        for file_in_repo in pdf_files:
            hf_hub_download(
                repo_id=cls.HF_REPO_ID,
                repo_type="dataset",
                filename=file_in_repo,
                local_dir=str(dataset_dir),
                force_download=force_download,
            )

    @classmethod
    def _build_project_files(cls, dataset_dir: Path, question_languages: set[str] | None = None) -> None:
        """Generate `index.csv` and `dataset.json` in the project format.

        Args:
            dataset_dir: Local dataset folder.
            question_languages: Allowed languages used to filter queries.
        """
        normalized_languages = cls._normalize_requested_languages(question_languages)
        corpus_rows = hf_load_dataset(cls.HF_REPO_ID, "corpus", split="test")
        queries_rows = hf_load_dataset(cls.HF_REPO_ID, "queries", split="test")
        qrels_rows = hf_load_dataset(cls.HF_REPO_ID, "qrels", split="test")

        corpus_list = [dict(row) for row in corpus_rows]  # type: ignore[arg-type]
        queries_list = [dict(row) for row in queries_rows]  # type: ignore[arg-type]
        qrels_list = [dict(row) for row in qrels_rows]  # type: ignore[arg-type]
        filtered_queries = cls._filter_queries_by_language(queries_list, question_languages=normalized_languages)
        kept_query_ids = {int(row["query_id"]) for row in filtered_queries}

        doc_ids = [str(row["doc_id"]) for row in corpus_list]
        doc_id_to_numeric_id = cls._build_index_csv(dataset_dir=dataset_dir, doc_ids=doc_ids)

        cls._copy_pdfs_to_documents(dataset_dir=dataset_dir, doc_ids=list(doc_id_to_numeric_id.keys()))

        corpus_by_id = {int(row["corpus_id"]): row for row in corpus_list}
        qid_to_labels = cls._extract_qrels_labels(
            qrels_rows=qrels_list,
            corpus_by_id=corpus_by_id,
            doc_id_to_numeric_id=doc_id_to_numeric_id,
            query_ids_filter=kept_query_ids,
        )

        cls._build_dataset_json(
            dataset_dir=dataset_dir,
            queries_rows=filtered_queries,
            qid_to_labels=qid_to_labels,
            question_languages=normalized_languages,
        )

    @classmethod
    def _copy_pdfs_to_documents(cls, dataset_dir: Path, doc_ids: list[str]) -> None:
        """Move/copy PDF files into the local `documents/` folder.

        Args:
            dataset_dir: Local dataset folder.
            doc_ids: All expected document ids.
        """
        documents_dir = dataset_dir / "documents"
        for doc_id in doc_ids:
            source_pdf = dataset_dir / "pdfs" / f"{doc_id}.pdf"
            target_pdf = documents_dir / f"{doc_id}.pdf"
            if source_pdf.exists():
                target_pdf.write_bytes(source_pdf.read_bytes())

    @staticmethod
    def _build_index_csv(dataset_dir: Path, doc_ids: list[str]) -> dict[str, int]:
        """Create `index.csv` and return mapping from doc id to numeric id.

        Args:
            dataset_dir: Local dataset folder.
            doc_ids: Source document ids from ViDoRe corpus split.

        Returns:
            Mapping from ViDoRe document id to project numeric id.
        """
        mapping = {doc_id: idx for idx, doc_id in enumerate(sorted(set(doc_ids)), start=1)}
        index_path = dataset_dir / "index.csv"
        with open(index_path, "w", encoding="utf-8", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=["id", "title", "extension"])
            writer.writeheader()
            for doc_id, idx in mapping.items():
                writer.writerow({"id": idx, "title": doc_id, "extension": ".pdf"})
        return mapping

    @staticmethod
    def _extract_qrels_labels(
        qrels_rows: list[dict],
        corpus_by_id: dict[int, dict],
        doc_id_to_numeric_id: dict[str, int],
        query_ids_filter: set[int] | None = None,
    ) -> dict[int, list[str]]:
        """Build relevant chunk labels by query id.

        Args:
            qrels_rows: Qrels rows from ViDoRe split.
            corpus_by_id: Corpus lookup by corpus id.
            doc_id_to_numeric_id: Mapping from doc id to numeric id in project format.

        Returns:
            Mapping from query id to list of chunk labels (`<doc_id>.<page>`).
        """
        grouped: dict[int, set[str]] = defaultdict(set)
        for row in qrels_rows:
            if int(row.get("score", 0)) <= 0:
                continue

            query_id = int(row["query_id"])
            if query_ids_filter is not None and query_id not in query_ids_filter:
                continue
            corpus_id = int(row["corpus_id"])
            corpus_row = corpus_by_id.get(corpus_id)
            if corpus_row is None:
                continue

            doc_id = str(corpus_row["doc_id"])
            page_number_in_doc = int(corpus_row.get("page_number_in_doc", 0))
            numeric_doc_id = doc_id_to_numeric_id.get(doc_id)
            if numeric_doc_id is None:
                continue
            grouped[query_id].add(f"{numeric_doc_id}.{page_number_in_doc + 1}")

        return {qid: sorted(labels) for qid, labels in grouped.items()}

    @staticmethod
    def _extract_question_language(query_row: dict) -> str | None:
        """Extract language from a query row using known key variants."""
        for key in ("language", "lang", "query_language"):
            value = query_row.get(key)
            if value is not None and str(value).strip():
                raw = str(value).strip().lower()
                return VidoreV3.LANGUAGE_ALIASES.get(raw, raw)
        return None

    @classmethod
    def _normalize_requested_languages(cls, question_languages: set[str] | None) -> set[str]:
        """Validate and normalize requested language set."""
        if question_languages is None:
            return {"english"}

        normalized: set[str] = set()
        for lang in question_languages:
            token = str(lang).strip().lower()
            mapped = cls.LANGUAGE_ALIASES.get(token, token)
            if mapped not in cls.SUPPORTED_LANGUAGES:
                raise ValueError(
                    f"Unsupported language '{lang}'. Supported languages: {sorted(cls.SUPPORTED_LANGUAGES)}"
                )
            normalized.add(mapped)

        if not normalized:
            raise ValueError("question_languages cannot be empty.")
        return normalized

    @staticmethod
    def _parse_dataset_lang_metadata(raw_lang: str) -> set[str]:
        """Parse dataset lang metadata from comma-separated string."""
        if not raw_lang:
            return set()
        parsed: set[str] = set()
        for part in raw_lang.split(","):
            token = part.strip().lower()
            if not token:
                continue
            parsed.add(VidoreV3.LANGUAGE_ALIASES.get(token, token))
        return parsed

    @classmethod
    def _filter_queries_by_language(cls, queries_rows: list[dict], question_languages: set[str]) -> list[dict]:
        """Filter queries by a set of allowed languages.

        If a query does not carry explicit language metadata, it is kept.
        """
        normalized = cls._normalize_requested_languages(question_languages)

        filtered: list[dict] = []
        for row in queries_rows:
            detected = cls._extract_question_language(row)
            if detected is None or detected in normalized:
                filtered.append(row)
        return filtered

    @classmethod
    def _build_dataset_json(
        cls,
        dataset_dir: Path,
        queries_rows: list[dict],
        qid_to_labels: dict[int, list[str]],
        question_languages: set[str] | None = None,
    ) -> None:
        """Create `dataset.json` in the format expected by `load_dataset`.

        Args:
            dataset_dir: Local dataset folder.
            queries_rows: Query rows from ViDoRe split.
            qid_to_labels: Mapping from query id to relevant chunk labels.
            question_languages: Allowed languages represented in this export.
        """
        normalized_languages = cls._normalize_requested_languages(question_languages)
        questions: list[dict[str, object]] = []
        for row in queries_rows:
            query_id = int(row["query_id"])
            answer = str(row.get("answer") or "")
            raw_answers = row.get("raw_answers") or []
            context = str(raw_answers[0]) if raw_answers else ""
            questions.append(
                {
                    "id": f"qa_{cls.DATASET_NAME}_{query_id}",
                    "question": str(row["query"]),
                    "answer": answer,
                    "context": context,
                    "relevant_chunks": qid_to_labels.get(query_id, []),
                    "validation_scores": {
                        "overall_quality": -1,
                        "question_clarity": -1,
                        "chunk_relevance": -1,
                        "answer_accuracy": -1,
                        "rationale": "Imported from ViDoRe v3 benchmark.",
                        "reviewed_by_human": False,
                    },
                }
            )

        payload = {
            "dataset_info": {
                "name": cls.DATASET_NAME,
                "description": f"ViDoRe v3 benchmark subset: {cls.DATASET_NAME}.",
                "version": "3.0.0",
                "lang": ",".join(sorted(normalized_languages)),
                "created_at": datetime.now().isoformat(),
                "created_by": "ViDoRe benchmark importer",
                "reviewed_by_human": False,
                "total_questions": len(questions),
            },
            "questions": questions,
        }

        with open(dataset_dir / "dataset.json", "w", encoding="utf-8") as f:
            json.dump(payload, f, ensure_ascii=False, indent=2)


class VidoreV3Hr(VidoreV3):
    DATASET_NAME: ClassVar[str] = "vidore_v3_hr"
    HF_REPO_ID: ClassVar[str] = "vidore/vidore_v3_hr"


class VidoreV3FinanceEn(VidoreV3):
    DATASET_NAME: ClassVar[str] = "vidore_v3_finance_en"
    HF_REPO_ID: ClassVar[str] = "vidore/vidore_v3_finance_en"


class VidoreV3Industrial(VidoreV3):
    DATASET_NAME: ClassVar[str] = "vidore_v3_industrial"
    HF_REPO_ID: ClassVar[str] = "vidore/vidore_v3_industrial"


class VidoreV3Pharmaceuticals(VidoreV3):
    DATASET_NAME: ClassVar[str] = "vidore_v3_pharmaceuticals"
    HF_REPO_ID: ClassVar[str] = "vidore/vidore_v3_pharmaceuticals"


class VidoreV3ComputerScience(VidoreV3):
    DATASET_NAME: ClassVar[str] = "vidore_v3_computer_science"
    HF_REPO_ID: ClassVar[str] = "vidore/vidore_v3_computer_science"


class VidoreV3Energy(VidoreV3):
    DATASET_NAME: ClassVar[str] = "vidore_v3_energy"
    HF_REPO_ID: ClassVar[str] = "vidore/vidore_v3_energy"


class VidoreV3Physics(VidoreV3):
    DATASET_NAME: ClassVar[str] = "vidore_v3_physics"
    HF_REPO_ID: ClassVar[str] = "vidore/vidore_v3_physics"


class VidoreV3FinanceFr(VidoreV3):
    DATASET_NAME: ClassVar[str] = "vidore_v3_finance_fr"
    HF_REPO_ID: ClassVar[str] = "vidore/vidore_v3_finance_fr"
