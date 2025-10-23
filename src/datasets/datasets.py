#!/usr/bin/env python3
import json
import csv
import os
from pathlib import Path
from typing import Dict, List, Optional, Union, Set
from tqdm import tqdm

from src.classes import RagDataset, RagDatasetQuestion, ValidationScores, Document

DATA_DIR = Path("data")
DATASET_JSON_FILENAME = "dataset.json"

# Available datasets configuration
AVAILABLE_DATASETS = {
    "financeQA": {
        "name": "financeQA",
        "description": "Financial documents with Q/A/RC triplets for financial document question answering",
        "huggingface_repo": "laive/financeQA",
        "download": "run command 'hf download laive/financeQA --repo-type=dataset'",
        "requires_hf_token": True,
    },
    "paulgrahamQA": {
        "name": "paulgrahamQA",
        "description": "Paul Graham essay. Not direct question: IT IS TEMPORARY",
        "download": "use the '''create_data''' function from mistralRAG",
    },
    "insuranceQA": {
        "name": "insuranceQA",
        "description": "Insurance-related questions and answers with relevant chunks from insurance documents",
        "huggingface_repo": "laive/insuranceQA",
        "download": "run command 'hf download laive/insuranceQA --repo-type=dataset'",
        "requires_hf_token": True,
    },
}

# Global cache for loaded datasets
_loaded_datasets: Dict[str, RagDataset] = {}


def get_available_datasets() -> Dict[str, Dict]:
    """
    Get information about all available datasets.

    Returns:
        Dict containing dataset information including download commands and descriptions.
    """
    return AVAILABLE_DATASETS.copy()


def get_dataset_download_instructions() -> str:
    """
    Get instructions for downloading datasets from Hugging Face.

    Returns:
        String containing download instructions and requirements.
    """
    instructions = """
# Dataset Download Instructions

## Prerequisites
1. Install Hugging Face CLI: `pip install -U "huggingface_hub[cli]"`
2. Set up your HF_API_KEY in a .env file:
   ```
   HF_API_KEY=your_huggingface_token_here
   ```

## Available Datasets
"""

    for dataset_name, dataset_info in AVAILABLE_DATASETS.items():
        instructions += f"""
### {dataset_info['name']}
- **Description**: {dataset_info['description']}
- **Download**: `{dataset_info['download']}`
- **Repository**: {dataset_info.get('huggingface_repo', None)}
"""

    instructions += """
## Download Process
1. Ensure you have a valid HF_API_KEY in your .env file
2. Run the download command for the desired dataset
3. The dataset will be downloaded to the `data/{dataset_name}/` directory
4. Use `load_dataset()` function to load the dataset into memory
"""

    return instructions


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


def _load_dataset_question(question_data: Dict, dataset_name: str) -> RagDatasetQuestion:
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
        validation_scores=_load_validation_scores(question_data.get("validation_scores", {})),
    )


def load_dataset(dataset_name: str, force_reload: bool = False) -> Optional[RagDataset]:
    """
    Load a dataset from its JSON file.

    Args:
        dataset_name: Name of the dataset to load
        force_reload: If True, reload the dataset even if already cached

    Returns:
        RagDataset object if successful, None otherwise

    Raises:
        FileNotFoundError: If dataset.json file doesn't exist
        ValueError: If dataset name is not valid
        json.JSONDecodeError: If JSON file is malformed
    """
    if dataset_name not in AVAILABLE_DATASETS:
        raise ValueError(f"Dataset '{dataset_name}' is not available. Available datasets: {list(AVAILABLE_DATASETS.keys())}")

    # Check if dataset is already loaded and not forcing reload
    if not force_reload and dataset_name in _loaded_datasets:
        return _loaded_datasets[dataset_name]

    # Load safety configuration
    from src.utils.config import get_config

    config = get_config()
    safety_config = config.get("safety", {})
    enable_safety_limits = safety_config.get("enable_safety_limits", True)
    max_questions = safety_config.get("max_questions_per_dataset", 5)

    # Construct path to dataset.json
    dataset_path = DATA_DIR / dataset_name / DATASET_JSON_FILENAME

    if not dataset_path.exists():
        raise FileNotFoundError(f"Dataset file not found: {dataset_path}\n" f"Please download the dataset first using: {AVAILABLE_DATASETS[dataset_name]['download']}")

    try:

        with open(dataset_path, "r", encoding="utf-8") as f:
            dataset_json = json.load(f)

        # Extract dataset info
        dataset_info = dataset_json["dataset_info"]
        questions_data = dataset_json["questions"]

        # Apply safety limits if enabled
        original_question_count = len(questions_data)
        if enable_safety_limits and len(questions_data) > max_questions:
            questions_data = questions_data[:max_questions]

        # Load questions (limited by safety config)
        questions = {}
        for question_data in questions_data:
            question = _load_dataset_question(question_data, dataset_name)
            questions[question.id] = question

        # Create RagDataset object
        dataset = RagDataset(
            dataset_name=dataset_info["name"],
            version=dataset_info["version"],
            description=dataset_info["description"],
            creation_date=dataset_info["created_at"],
            created_by="AI",  # Default value, could be extracted from metadata if available
            reviewed_by_human=False,  # Default value, could be extracted from metadata if available
            total_questions=len(questions),  # Use actual loaded count, not original total
            questions=questions,
        )

        # Cache the loaded dataset
        _loaded_datasets[dataset_name] = dataset


        return dataset

    except json.JSONDecodeError as e:
        raise
    except KeyError as e:
        raise
    except Exception as e:
        raise


def is_dataset_loaded(dataset_name: str) -> bool:
    """
    Check if a dataset is currently loaded in memory.

    Args:
        dataset_name: Name of the dataset to check

    Returns:
        True if dataset is loaded, False otherwise
    """
    return dataset_name in _loaded_datasets


def get_loaded_datasets() -> List[str]:
    """
    Get list of currently loaded datasets.

    Returns:
        List of dataset names that are currently loaded
    """
    return list(_loaded_datasets.keys())


def unload_dataset(dataset_name: str) -> bool:
    """
    Unload a dataset from memory.

    Args:
        dataset_name: Name of the dataset to unload

    Returns:
        True if dataset was unloaded, False if it wasn't loaded
    """
    if dataset_name in _loaded_datasets:
        del _loaded_datasets[dataset_name]
        return True
    return False


def unload_all_datasets() -> None:
    """
    Unload all datasets from memory.
    """
    global _loaded_datasets
    _loaded_datasets.clear()


def get_dataset_info(dataset_name: str) -> Optional[Dict]:
    """
    Get information about a specific dataset.

    Args:
        dataset_name: Name of the dataset

    Returns:
        Dictionary with dataset information if available, None otherwise
    """
    if dataset_name not in AVAILABLE_DATASETS:
        return None

    info = AVAILABLE_DATASETS[dataset_name].copy()

    # Add loading status
    info["is_loaded"] = is_dataset_loaded(dataset_name)

    # Add file existence status
    dataset_path = DATA_DIR / dataset_name / DATASET_JSON_FILENAME
    info["file_exists"] = dataset_path.exists()

    return info


def validate_dataset_structure(dataset_name: str) -> Dict[str, Union[bool, str]]:
    """
    Validate that a dataset has the correct structure and required files.

    Args:
        dataset_name: Name of the dataset to validate

    Returns:
        Dictionary with validation results
    """
    validation_result = {"is_valid": False, "errors": [], "warnings": []}

    if dataset_name not in AVAILABLE_DATASETS:
        validation_result["errors"].append(f"Dataset '{dataset_name}' is not in available datasets")
        return validation_result

    dataset_dir = DATA_DIR / dataset_name
    dataset_json_path = dataset_dir / DATASET_JSON_FILENAME

    # Check if directory exists
    if not dataset_dir.exists():
        validation_result["errors"].append(f"Dataset directory does not exist: {dataset_dir}")
        return validation_result

    # Check if dataset.json exists
    if not dataset_json_path.exists():
        validation_result["errors"].append(f"Dataset JSON file does not exist: {dataset_json_path}")
        return validation_result

    # Try to load and validate the dataset
    try:
        dataset = load_dataset(dataset_name, force_reload=True)

        # Basic validation checks
        if dataset.total_questions != len(dataset.questions):
            validation_result["warnings"].append(f"Total questions count ({dataset.total_questions}) doesn't match actual questions ({len(dataset.questions)})")

        # Check for questions without validation scores
        questions_without_scores = [q_id for q_id, question in dataset.questions.items() if not question.validation_scores]
        if questions_without_scores:
            validation_result["warnings"].append(f"{len(questions_without_scores)} questions are missing validation scores")

        validation_result["is_valid"] = True

    except Exception as e:
        validation_result["errors"].append(f"Failed to load dataset: {str(e)}")

    return validation_result


def check_dataset_file_consistency(
    dataset_name: str,
) -> Dict[str, Union[bool, List, Dict]]:
    """
    Check consistency between index.csv files and actual files in the documents directory.

    Args:
        dataset_name: Name of the dataset to check

    Returns:
        Dictionary containing consistency check results
    """
    if dataset_name not in AVAILABLE_DATASETS:
        raise ValueError(f"Dataset '{dataset_name}' is not available. Available datasets: {list(AVAILABLE_DATASETS.keys())}")

    dataset_dir = DATA_DIR / dataset_name
    index_file = dataset_dir / "index.csv"
    documents_dir = dataset_dir / "documents"

    if not dataset_dir.exists():
        raise FileNotFoundError(f"Dataset directory does not exist: {dataset_dir}")

    if not index_file.exists():
        raise FileNotFoundError(f"Index file does not exist: {index_file}")

    if not documents_dir.exists():
        raise FileNotFoundError(f"Documents directory does not exist: {documents_dir}")

    # Read index.csv
    index_files = {}
    try:
        with open(index_file, "r", encoding="utf-8") as f:
            reader = csv.DictReader(f)
            for row in reader:
                file_id = row["id"]
                title = row["title"]
                extension = row["extension"]
                filename = f"{title}{extension}"
                index_files[file_id] = {
                    "title": title,
                    "extension": extension,
                    "filename": filename,
                }
    except Exception as e:
        raise ValueError(f"Failed to read index file: {e}")

    # Get actual files in documents directory
    actual_files = set()
    for file_path in documents_dir.iterdir():
        if file_path.is_file():
            actual_files.add(file_path.name)

    # Compare files
    missing_from_dir = []
    missing_from_index = []
    present_files = []

    # Check files in index against directory
    for file_id, file_info in index_files.items():
        filename = file_info["filename"]
        if filename in actual_files:
            present_files.append((file_id, filename, filename))
        else:
            missing_from_dir.append((file_id, filename, "MISSING"))

    # Check files in directory against index
    index_filenames = {info["filename"] for info in index_files.values()}
    for filename in actual_files:
        if filename not in index_filenames:
            missing_from_index.append(("_", "MISSING", filename))

    return {
        "is_consistent": len(missing_from_dir) == 0 and len(missing_from_index) == 0,
        "total_index_files": len(index_files),
        "total_actual_files": len(actual_files),
        "present_files": present_files,
        "missing_from_directory": missing_from_dir,
        "missing_from_index": missing_from_index,
    }




def get_dataset_file_statistics(dataset_name: str) -> Dict[str, Union[int, bool, List]]:
    """
    Get statistics about dataset files.

    Args:
        dataset_name: Name of the dataset

    Returns:
        Dictionary containing file statistics
    """
    try:
        results = check_dataset_file_consistency(dataset_name)
        return {
            "dataset_name": dataset_name,
            "is_consistent": results["is_consistent"],
            "total_index_files": results["total_index_files"],
            "total_actual_files": results["total_actual_files"],
            "present_files_count": len(results["present_files"]),
            "missing_from_directory_count": len(results["missing_from_directory"]),
            "missing_from_index_count": len(results["missing_from_index"]),
            "consistency_percentage": (len(results["present_files"]) / max(results["total_index_files"], 1)) * 100,
        }
    except Exception as e:
        return {
            "dataset_name": dataset_name,
            "error": str(e),
            "is_consistent": False,
            "total_index_files": 0,
            "total_actual_files": 0,
            "present_files_count": 0,
            "missing_from_directory_count": 0,
            "missing_from_index_count": 0,
            "consistency_percentage": 0,
        }


def load_documents_from_dataset(
    dataset_name: str,
    verbose: bool = True,
    target_files: Optional[Set[str]] = None,
) -> List[Document]:
    """
    Load documents from a dataset's index.csv and process them.

    Args:
        dataset_name (str): Name of the dataset to load documents from.
        verbose (bool): Whether to show progress bars.
        target_files (Set[str]): Specific files to load (None = load all).

    Returns:
        List[Document]: Loaded documents.

    Raises:
        FileNotFoundError: If dataset directory or index.csv doesn't exist.
        ValueError: If dataset name is not valid.
    """
    if dataset_name not in AVAILABLE_DATASETS:
        raise ValueError(f"Dataset '{dataset_name}' is not available. Available datasets: {list(AVAILABLE_DATASETS.keys())}")

    # Load safety configuration
    from src.utils.config import get_config

    config = get_config()
    safety_config = config.get("safety", {})
    enable_safety_limits = safety_config.get("enable_safety_limits", True)
    max_documents = safety_config.get("max_documents_per_dataset", 5)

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
    except Exception as e:
        return []

    # Filter entries if target_files specified
    if target_files is not None:
        doc_entries = [entry for entry in doc_entries if entry["title"] in target_files]

    # Apply safety limits if enabled
    original_doc_count = len(doc_entries)
    if enable_safety_limits and len(doc_entries) > max_documents:
        doc_entries = doc_entries[:max_documents]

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
                doc = Document(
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
                doc = Document(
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

                doc = Document(
                    id=doc_id,
                    title=title,
                    extension=extension,
                    complete_content=complete_text.strip(),
                    pages_content=pages_content,
                    description="",
                    labels=[],
                )
                doc._page_numbers = page_numbers  # Attach actual page numbers
                docs.append(doc)
        except Exception as e:
            raise ValueError(e)
            
    if enable_safety_limits and original_doc_count > max_documents:
        pass

    return docs
