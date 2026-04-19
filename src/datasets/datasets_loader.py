#!/usr/bin/env python3
import csv
import json
from pathlib import Path
from typing import TYPE_CHECKING

from tqdm import tqdm

from src.components.chunking import BaselineChunker
from src.core.models import (
    RagDataset,
    RagDatasetQuestion,
    SourceDocument,
    ValidationScores,
)

if TYPE_CHECKING:
    from src.components.augmentation.propositions import PropositionExtractor
    from src.components.augmentation.reference_resolver import ReferenceResolver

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
    # Check if dataset directory exists
    if not (data_dir / dataset_name).exists():
        raise ValueError(f"Dataset '{dataset_name}' not found in {data_dir}")

    # Construct path to dataset.json
    dataset_path = data_dir / dataset_name / DATASET_JSON_FILENAME

    if not dataset_path.exists():
        raise FileNotFoundError(f"Dataset file not found: {dataset_path}")

    try:
        with open(dataset_path, encoding="utf-8") as f:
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
            lang=dataset_info.get("lang", "en"),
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
    """Load validation scores from JSON data.

    Args:
        validation_data: Dictionary containing validation scores

    Returns:
        ValidationScores object

    """

    def get_score_or_default(data: dict, key: str, default: int = -1) -> int:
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


def _load_dataset_question(question_data: dict, dataset_name: str) -> RagDatasetQuestion:
    """Load a single dataset question from JSON data.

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


def _resolve_document_content(
    doc: SourceDocument,
    reference_resolver: "ReferenceResolver | None",
) -> SourceDocument:
    """Resolve pronouns and references in a document using full document context.

    Args:
        doc: The source document to resolve.
        reference_resolver: Optional resolver to apply. If None, doc is returned unchanged.

    Returns:
        The resolved document with complete_content updated. Original page boundaries
        are preserved to maintain document structure.

    """
    if reference_resolver is None:
        return doc

    # Resolve the complete_content with full document context
    # This ensures pronouns and references are resolved correctly across the entire document

    chunks_no_overlap = [
        text_chunk.content
        for text_chunk in BaselineChunker(chunk_size=1024, overlap_size=0, use_page_breaks=False)._chunk_text(
            doc.complete_content
        )
    ]

    # Build sliding windows that join up to 5 previous chunks (at most)
    prev_n = 5
    chunks_for_resolution: list[list[str]] = []
    for i, chunk in enumerate(chunks_no_overlap):
        if not chunk.strip():
            continue
        start = max(0, i - prev_n)
        context = " ".join(chunks_no_overlap[start:i]).strip()
        if context:
            chunks_for_resolution.append([chunk, context])

    # Extract texts and contexts for batch processing
    texts = [chunk[0] for chunk in chunks_for_resolution]
    contexts = [chunk[1] for chunk in chunks_for_resolution]

    # Resolve all chunks via batch API for efficiency
    print(f"Resolving {len(texts)} chunks via batch processing...")
    resolved_chunks = reference_resolver.resolve_references_batch(texts, contexts)

    # Validate resolved chunks are not empty (graceful degradation from LLM errors)
    if not resolved_chunks:
        print("Warning: Reference resolution returned empty list, returning original document.")
        return doc

    # Reconstruct the document with resolved chunks
    resolved_doc = SourceDocument(
        id=doc.id,
        title=doc.title,  # Preserve original title
        complete_content="\n".join(resolved_chunks),
        extension=doc.extension,  # Preserve original extension
        description=doc.description
        + "\n\nDocument content with pronouns and references resolved for better context-independence.",
        labels=doc.labels + ["reference_resolved"],
        pages_content=doc.pages_content,  # Preserve original page boundaries
    )

    return resolved_doc


def _dump_docs_to_cache(docs: list[SourceDocument], cache_path: Path) -> None:
    """Dump processed documents to a cache file for future reuse."""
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
    reference_resolver: "ReferenceResolver | None",
    proposition_extractor: "PropositionExtractor | None",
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
            "WARNING: Using cached documents if available. If cache is available but for different settings, it will still be loaded. To change the reference resolver or proposition extractor, or to force reprocessing, set refresh_cache=True."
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

    if proposition_extractor is not None:
        cache_dir = dataset_dir / "cache_reference_resolver"
        cache_dir.mkdir(parents=True, exist_ok=True)
        cache_path = cache_dir / "documents_in_propositions_cache.json"
        if cache_path.exists() and not refresh_cache:
            print("Cache with propositions is valid. Loading documents from cache...")
            docs = _load_cache(cache_path)
            if docs is not None:
                print("Documents loaded from propositions cache successfully.")
                return docs
            else:
                print("Failed to load documents from propositions cache. Proceeding to load and process documents.")
        print("Loading and processing documents with proposition extraction...")
        docs = load_documents_from_dataset(
            dataset_name,
            refresh_cache=refresh_cache,
            reference_resolver=reference_resolver,
            proposition_extractor=None,
            use_legacy_pdf_parser=use_legacy_pdf_parser,
            verbose=verbose,
            target_files=target_files,
        )
        for doc in tqdm(docs, desc="Extracting propositions", unit="document", disable=not verbose, dynamic_ncols=True):
            propositions = proposition_extractor.extract_propositions_from_full_text(doc.complete_content)
            doc.complete_content = "\n".join(propositions)
            doc.pages_content = None
        _dump_docs_to_cache(docs, cache_path)
        return docs

    if reference_resolver is None:
        cache_path = dataset_dir / "documents_cache.json"

        if refresh_cache:
            print("Refresh cache requested. Reprocessing documents...")
            # caches inside the function
            return _load_and_cache_documents_from_dataset(
                dataset_name, verbose=verbose, target_files=target_files, use_legacy_pdf_parser=use_legacy_pdf_parser
            )

        get_cached_docs = _load_cache(cache_path) if cache_path.exists() else None
        if get_cached_docs is not None:
            print("Cache is valid. Loading documents from cache...")
            return get_cached_docs

        print("Cache not found or invalid. Loading and processing documents...")
        # caches inside the function
        return _load_and_cache_documents_from_dataset(
            dataset_name, verbose=verbose, target_files=target_files, use_legacy_pdf_parser=use_legacy_pdf_parser
        )

    else:
        cache_dir = dataset_dir / "cache_reference_resolver"
        cache_dir.mkdir(parents=True, exist_ok=True)
        cache_path = cache_dir / "documents_cache.json"

        if refresh_cache:
            print("Refresh cache requested. Reprocessing documents with reference resolution...")
            not_referenced_docs = _load_and_cache_documents_from_dataset(
                dataset_name, verbose=verbose, target_files=target_files, use_legacy_pdf_parser=use_legacy_pdf_parser
            )
            referenced_docs = [_resolve_document_content(doc, reference_resolver) for doc in not_referenced_docs]
            _dump_docs_to_cache(referenced_docs, cache_path)
            return referenced_docs

        get_cached_docs = _load_cache(cache_path) if cache_path.exists() else None
        if get_cached_docs is not None:
            print("Cache with reference resolution is valid. Loading documents from cache...")
            return get_cached_docs

        print(
            "Cache with reference resolution not found or invalid. Loading and processing documents with reference resolution..."
        )
        not_referenced_docs = _load_and_cache_documents_from_dataset(
            dataset_name, verbose=verbose, target_files=target_files, use_legacy_pdf_parser=use_legacy_pdf_parser
        )
        referenced_docs = [_resolve_document_content(doc, reference_resolver) for doc in not_referenced_docs]
        _dump_docs_to_cache(referenced_docs, cache_path)
        return referenced_docs


def _load_and_cache_documents_from_dataset(
    dataset_name: str,
    verbose: bool = True,
    target_files: set[str] | None = None,
    use_legacy_pdf_parser: bool = False,
) -> list[SourceDocument]:
    """Load documents from a dataset's index.csv and process them.

    Args:
        dataset_name (str): Name of the dataset to load documents from.
        verbose (bool): Whether to show progress bars.
        target_files (Set[str]): Specific files to load (None = load all).
        use_cache (bool): Whether to reuse a cached parse of the documents.
        reference_resolver (ReferenceResolver | None): Optional resolver to resolve pronouns
            and references in loaded documents. If provided, resolution is applied during loading.

    Returns:
        List[SourceDocument]: Loaded documents, with references resolved if resolver provided.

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

    cache_path = dataset_dir / "documents_cache.json"

    # Load index.csv to get document metadata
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
                    )  # type: ignore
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
                # Note: page_numbers tracking removed as it's not part of SourceDocument
                docs.append(doc)
            elif extension.lower() == ".pdf" and use_legacy_pdf_parser:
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

    _dump_docs_to_cache(docs, cache_path)

    return docs
