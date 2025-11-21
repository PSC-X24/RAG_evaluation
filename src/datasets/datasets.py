#!/usr/bin/env python3
import json
import csv
from pathlib import Path
from typing import Dict, List, Optional, Set
from tqdm import tqdm

from src.models import RagDataset, RagDatasetQuestion, ValidationScores, SourceDocument

DATA_DIR = Path("data")
DATASET_JSON_FILENAME = "dataset.json"


def load_dataset(dataset_name: str) -> Optional[RagDataset]:
    """
    Load a dataset from its JSON file.

    Args:
        dataset_name: Name of the dataset to load

    Returns:
        RagDataset object if successful, None otherwise

    Raises:
        FileNotFoundError: If dataset.json file doesn't exist
        ValueError: If dataset name is not valid
        json.JSONDecodeError: If JSON file is malformed
    """
    # Check if dataset directory exists
    if not (DATA_DIR / dataset_name).exists():
        raise ValueError(f"Dataset '{dataset_name}' not found in {DATA_DIR}")

    # Construct path to dataset.json
    dataset_path = DATA_DIR / dataset_name / DATASET_JSON_FILENAME

    if not dataset_path.exists():
        raise FileNotFoundError(f"Dataset file not found: {dataset_path}")

    try:
        with open(dataset_path, "r", encoding="utf-8") as f:
            dataset_json = json.load(f)

        # Extract dataset info
        dataset_info = dataset_json["dataset_info"]
        questions_data = dataset_json["questions"]

        # Load questions
        questions = {}
        for question_data in questions_data:
            question = _load_dataset_question(question_data, dataset_name)
            questions[question.id] = question

        # Create RagDataset object
        dataset = RagDataset(
            dataset_name=dataset_info.get("name", dataset_name),
            version=dataset_info.get("version", "1.0"),
            description=dataset_info.get("description", ""),
            creation_date=dataset_info.get("created_at", ""),
            created_by=dataset_info.get("created_by", "AI"),
            reviewed_by_human=dataset_info.get("reviewed_by_human", False),
            total_questions=len(questions),
            questions=questions,
        )

        return dataset

    except json.JSONDecodeError:
        raise
    except KeyError:
        raise
    except Exception:
        raise


# Available datasets configuration
def _is_dataset_complete(dataset_name: str) -> bool:
    """
    Check if a dataset is complete (all files in index.csv exist).
    """
    try:
        dataset_dir = DATA_DIR / dataset_name
        index_file = dataset_dir / "index.csv"
        documents_dir = dataset_dir / "documents"

        if not index_file.exists() or not documents_dir.exists():
            return False

        with open(index_file, "r", encoding="utf-8") as f:
            reader = csv.DictReader(f)
            for row in reader:
                filename = row["title"] + row["extension"]
                if not (documents_dir / filename).exists():
                    return False
        return True
    except Exception:
        return False


def _load_validation_scores(validation_data: Dict) -> ValidationScores:
    """
    Load validation scores from JSON data.

    Args:
        validation_data: Dictionary containing validation scores

    Returns:
        ValidationScores object
    """

    def get_score_or_default(data: Dict, key: str, default: int = -1) -> int:
        """Get score value, handling None/null values by setting to default."""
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


def _load_dataset_question(
    question_data: Dict, dataset_name: str
) -> RagDatasetQuestion:
    """
    Load a single dataset question from JSON data.

    Args:
        question_data: Dictionary containing question data
        dataset_name: Name of the dataset this question belongs to

    Returns:
        RagDatasetQuestion object
    """
    return RagDatasetQuestion(
        member_of_dataset=dataset_name,
        id=question_data["id"],
        context=question_data.get("context", ""),
        question=question_data["question"],
        answer=question_data["answer"],
        relevant_chunks=question_data.get("relevant_chunks", []),
        validation_scores=_load_validation_scores(
            question_data.get("validation_scores", {})
        ),
    )


def load_documents_from_dataset(
    dataset_name: str,
    verbose: bool = True,
    target_files: Optional[Set[str]] = None,
) -> List[SourceDocument]:
    """
    Load documents from a dataset's index.csv and process them.

    Args:
        dataset_name (str): Name of the dataset to load documents from.
        verbose (bool): Whether to show progress bars.
        target_files (Set[str]): Specific files to load (None = load all).

    Returns:
        List[SourceDocument]: Loaded documents.

    Raises:
        FileNotFoundError: If dataset directory or index.csv doesn't exist.
        ValueError: If dataset name is not valid.
    """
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

    # Load index.csv to get document metadata
    doc_entries = []
    try:
        with open(index_file, "r", encoding="utf-8") as f:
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

    # Filter entries if target_files specified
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
        filename: str = title + extension  # Construct full filename
        fpath = documents_dir / filename
        pbar.set_postfix_str(f"Current: {filename}")

        # Check if file exists
        if not fpath.exists():
            continue

        try:
            if extension.lower() == ".txt":
                with open(fpath, "r", encoding="utf-8") as f:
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
                with open(fpath, "r", encoding="utf-8") as f:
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
            elif extension.lower() == ".pdf":
                import pdfplumber

                complete_text = ""
                pages_content = []
                page_numbers = []  # Track actual page numbers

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
                # Note: page_numbers tracking removed as it's not part of SourceDocument
                docs.append(doc)
        except Exception as e:
            raise ValueError(e)

    return docs
