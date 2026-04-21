#!/usr/bin/env python3
import csv
import json
from pathlib import Path

from tqdm import tqdm

from src.core.models import (
    RagDataset,
    RagDatasetQuestion,
    SourceDocument,
    ValidationScores,
)

DATA_DIR = Path("data")
DATASET_JSON_FILENAME = "dataset.json"


def load_dataset(dataset_name: str, data_dir: Path = DATA_DIR) -> RagDataset | None:
    """Load a dataset from its JSON file.

    Args:
        dataset_name: Name of the dataset to load

    Returns:
        RagDataset object if successful, None otherwise

    Raises:
        FileNotFoundError: If dataset.json file doesn't exist
        ValueError: If dataset name is not valid
        json.JSONDecodeError: If JSON file is malformed

    """
    if not (data_dir / dataset_name).exists():
        raise ValueError(f"Dataset '{dataset_name}' not found in {data_dir}")

    dataset_path = data_dir / dataset_name / DATASET_JSON_FILENAME

    if not dataset_path.exists():
        raise FileNotFoundError(f"Dataset file not found: {dataset_path}")

    try:
        with open(dataset_path, encoding="utf-8") as f:
            dataset_json = json.load(f)

        dataset_info = dataset_json["dataset_info"]
        questions_data = dataset_json["questions"]

        questions = {}
        for question_data in questions_data:
            question = _load_dataset_question(question_data, dataset_name)
            questions[question.id] = question

        dataset = RagDataset(
            dataset_name=dataset_info.get("name", dataset_name),
            version=dataset_info.get("version", "1.0"),
            description=dataset_info.get("description", ""),
            creation_date=dataset_info.get("created_at", ""),
            created_by=dataset_info.get("created_by", "AI"),
            reviewed_by_human=dataset_info.get("reviewed_by_human", False),
            total_questions=len(questions),
            questions=questions,
            lang=dataset_info.get("lang", "en"),
        )

        return dataset

    except json.JSONDecodeError:
        raise
    except KeyError:
        raise
    except Exception:
        raise


def _is_dataset_complete(dataset_name: str) -> bool:
    """Check if a dataset is complete (all files in index.csv exist)."""
    try:
        dataset_dir = DATA_DIR / dataset_name
        index_file = dataset_dir / "index.csv"
        documents_dir = dataset_dir / "documents"

        if not index_file.exists() or not documents_dir.exists():
            return False

        with open(index_file, encoding="utf-8") as f:
            reader = csv.DictReader(f)
            for row in reader:
                filename = row["title"] + row["extension"]
                if not (documents_dir / filename).exists():
                    return False
        return True
    except Exception:
        return False


def _load_validation_scores(validation_data: dict) -> ValidationScores:
    def get_score_or_default(data: dict, key: str, default: int = -1) -> int:
        value = data.get(key, default)
        return default if value is None else value

    return ValidationScores(
        overall_quality=get_score_or_default(validation_data, "overall_quality"),
        question_clarity=get_score_or_default(validation_data, "question_clarity"),
        chunk_relevance=get_score_or_default(validation_data, "chunk_relevance"),
        answer_accuracy=get_score_or_default(validation_data, "answer_accuracy"),
        rationale=validation_data.get("rationale", ""),
        reviewed_by_human=validation_data.get("reviewed_by_human", False),
    )


def _load_dataset_question(question_data: dict, dataset_name: str) -> RagDatasetQuestion:
    return RagDatasetQuestion(
        member_of_dataset=dataset_name,
        id=question_data["id"],
        context=question_data.get("context", ""),
        question=question_data["question"],
        answer=question_data["answer"],
        relevant_chunks=question_data.get("relevant_chunks", []),
        validation_scores=_load_validation_scores(question_data.get("validation_scores", {})),
    )


def _dump_docs_to_cache(docs: list[SourceDocument], cache_path: Path) -> None:
    try:
        print("Saving documents to cache for future reuse...")
        cache = {
            "documents": [doc.model_dump() for doc in docs],
        }
        with open(cache_path, "w", encoding="utf-8") as f:
            json.dump(cache, f)
    except Exception:
        raise ValueError("Failed to save documents cache.")


def _load_cache(
    cache_path: Path,
) -> list[SourceDocument] | None:
    try:
        with open(cache_path, encoding="utf-8") as f:
            cache = json.load(f)
        cached_docs = cache.get("documents", [])
        return [SourceDocument(**doc) for doc in cached_docs]
    except Exception:
        raise ValueError("Failed to load documents cache.")


def load_documents_from_dataset(
    dataset_name: str,
    refresh_cache: bool = False,
    use_legacy_pdf_parser: bool = False,
    verbose: bool = True,
    target_files: set[str] | None = None,
) -> list[SourceDocument]:
    """Load documents from a dataset's index.csv and process them."""

    assert target_files is None, (
        "Targeted files loading is not supported by new updates. Please set target_files to None."
    )

    if not refresh_cache:
        print(
            "WARNING: Using cached documents if available. "
            "To force reprocessing, set refresh_cache=True."
        )

    if not (DATA_DIR / dataset_name).exists():
        raise ValueError(f"Dataset '{dataset_name}' not found in {DATA_DIR}")

    dataset_dir = DATA_DIR / dataset_name
    documents_dir = dataset_dir / "documents"
    index_file = dataset_dir / "index.csv"

    if not dataset_dir.exists():
        raise FileNotFoundError(f"Dataset directory does not exist: {dataset_dir}")

    if not documents_dir.exists():
        raise FileNotFoundError(f"Documents directory does not exist: {documents_dir}")

    if not index_file.exists():
        raise FileNotFoundError(f"Index file does not exist: {index_file}")

    cache_path = dataset_dir / "documents_cache.json"

    if refresh_cache:
        print("Refresh cache requested. Reprocessing documents...")
        return _load_and_cache_documents_from_dataset(
            dataset_name, verbose=verbose, target_files=target_files, use_legacy_pdf_parser=use_legacy_pdf_parser
        )

    get_cached_docs = _load_cache(cache_path) if cache_path.exists() else None
    if get_cached_docs is not None:
        print("Cache is valid. Loading documents from cache...")
        return get_cached_docs

    print("Cache not found or invalid. Loading and processing documents...")
    return _load_and_cache_documents_from_dataset(
        dataset_name, verbose=verbose, target_files=target_files, use_legacy_pdf_parser=use_legacy_pdf_parser
    )


def _load_and_cache_documents_from_dataset(
    dataset_name: str,
    verbose: bool = True,
    target_files: set[str] | None = None,
    use_legacy_pdf_parser: bool = False,
) -> list[SourceDocument]:
    """Load documents from a dataset's index.csv and process them."""
    if not (DATA_DIR / dataset_name).exists():
        raise ValueError(f"Dataset '{dataset_name}' not found in {DATA_DIR}")

    dataset_dir = DATA_DIR / dataset_name
    documents_dir = dataset_dir / "documents"
    index_file = dataset_dir / "index.csv"

    if not dataset_dir.exists():
        raise FileNotFoundError(f"Dataset directory does not exist: {dataset_dir}")

    if not documents_dir.exists():
        raise FileNotFoundError(f"Documents directory does not exist: {documents_dir}")

    if not index_file.exists():
        raise FileNotFoundError(f"Index file does not exist: {index_file}")

    cache_path = dataset_dir / "documents_cache.json"

    doc_entries = []
    try:
        with open(index_file, encoding="utf-8") as f:
            reader = csv.DictReader(f)
            for row in reader:
                doc_entries.append(
                    {
                        "id": int(row["id"]),
                        "title": row["title"],
                        "extension": row["extension"],
                    }
                )
    except Exception:
        return []

    if target_files is not None:
        doc_entries = [entry for entry in doc_entries if entry["title"] in target_files]

    docs = []
    pbar = tqdm(
        doc_entries,
        desc="Processing files",
        unit="file",
        disable=not verbose,
        dynamic_ncols=True,
    )
    for entry in pbar:
        doc_id: int = int(entry["id"])
        title: str = entry["title"]
        extension: str = entry["extension"]
        filename: str = title + extension
        fpath = documents_dir / filename
        pbar.set_postfix_str(f"Current: {filename}")

        if not fpath.exists():
            continue

        try:
            if extension.lower() == ".txt":
                with open(fpath, encoding="utf-8") as f:
                    content = f.read()
                doc = SourceDocument(
                    id=doc_id,
                    title=title,
                    extension=extension,
                    complete_content=content,
                    description="",
                    labels=[],
                    pages_content=[content],
                )
                docs.append(doc)
            elif extension.lower() == ".md":
                with open(fpath, encoding="utf-8") as f:
                    content = f.read()
                doc = SourceDocument(
                    id=doc_id,
                    title=title,
                    extension=extension,
                    complete_content=content,
                    description="",
                    labels=[],
                    pages_content=[content],
                )
                docs.append(doc)
            elif extension.lower() == ".pdf" and not use_legacy_pdf_parser:
                import pymupdf

                complete_text = ""
                pages_content = []

                with pymupdf.open(fpath) as pdf:
                    pbar = tqdm(
                        pdf,  # type: ignore
                        total=pdf.page_count,
                        desc=f"Parsing {title}",
                        unit="page",
                        leave=False,
                        disable=not verbose,
                        dynamic_ncols=True,
                    )
                    for page in pbar:
                        text = page.get_text("text")
                        page_text = (text or "") + "\n"
                        pages_content.append(page_text)
                        complete_text += page_text

                doc = SourceDocument(
                    id=doc_id,
                    title=title,
                    extension=extension,
                    complete_content=complete_text.strip(),
                    pages_content=pages_content,
                    description="",
                    labels=[],
                )
                docs.append(doc)
            elif extension.lower() == ".pdf" and use_legacy_pdf_parser:
                import pdfplumber

                complete_text = ""
                pages_content = []
                page_numbers = []

                with pdfplumber.open(fpath) as pdf:
                    pbar = tqdm(
                        pdf.pages,
                        desc=f"Parsing {title}",
                        unit="page",
                        leave=False,
                        disable=not verbose,
                        dynamic_ncols=True,
                    )
                    for i, page in enumerate(pbar, 1):
                        text = page.extract_text()
                        page_number = i
                        i += 1
                        page_text = (text or "") + "\n"
                        page_numbers.append(page_number)
                        pages_content.append(page_text)
                        complete_text += page_text

                doc = SourceDocument(
                    id=doc_id,
                    title=title,
                    extension=extension,
                    complete_content=complete_text.strip(),
                    pages_content=pages_content,
                    description="",
                    labels=[],
                )
                docs.append(doc)
        except Exception as e:
            raise ValueError(e)

    _dump_docs_to_cache(docs, cache_path)

    return docs
