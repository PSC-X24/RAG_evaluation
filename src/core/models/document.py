from __future__ import annotations

from dataclasses import dataclass, field

import langchain_core.documents
from pydantic import BaseModel


##################################################
# Chunk Object
##################################################
@dataclass
class Chunk:
    """Represents a chunk from a document.

    Chunks are the result of chunking a SourceDocument. The chunk type is determined
    by which concrete Chunk class it represents (TextChunk, ImageChunk, TableChunk),
    not by a separate 'type' field.

    Attributes:
        content: The content of the chunk.
        metadata: Additional metadata dictionary.
        document_id: Optional document ID (for evaluation).
        document_title: Optional document title (for evaluation).
        page_span: Optional list of page numbers this chunk covers (for evaluation).

    """

    content: str
    metadata: dict = field(default_factory=dict)
    document_id: int | None = None  # For evaluation
    document_title: str | None = None  # For evaluation
    page_span: list[int] | None = None  # For evaluation

    def get_content(self) -> str:
        """Return the content of the chunk."""
        return self.content

    def get_labels(self) -> list[str]:
        """Return the labels of a chunk: list containing document_id.page_number.

        Used for evaluation. Example: ["1.2", "1.3"] for multi-page chunks,
        or ["5.0"] if no page number.
        """
        if self.document_id is None:
            return []
        if self.page_span:
            return [f"{self.document_id}.{page_nb}" for page_nb in sorted(self.page_span)]
        return [f"{self.document_id}.0"]  # page 0 by default, representing the whole document

    def to_dict(self) -> dict:
        """Convert the chunk to a dictionary format."""
        return {
            "content": self.content,
            "metadata": self.metadata,
            "document_id": self.document_id,
            "document_title": self.document_title,
            "page_span": self.page_span,
        }


@dataclass
class TextChunk(Chunk):
    """Concrete implementation of Chunk for text content."""

    pass


@dataclass
class ImageChunk(Chunk):
    """Concrete implementation of Chunk for image content."""

    pass


@dataclass
class TableChunk(Chunk):
    """Concrete implementation of Chunk for table content."""

    pass


######################################################
# Source Documents and Chunked Documents
######################################################


class SourceDocument(BaseModel):
    """Represents a source document with metadata and content.

    This is the original document before chunking. It contains the full
    content and metadata from the source file. SourceDocument serves as
    both the document representation and the DataFile interface.
    """

    id: int  # Document ID from index.csv
    title: str  # Document title/filename from index.csv
    complete_content: str  # Full content of the document
    extension: str  # File extension from index.csv
    description: str  # Description of the document
    labels: list[str]  # List of labels contained in the document
    pages_content: list[str] = []  # List of the content of a given page

    @property
    def filename(self) -> str:
        """The filename of the document (maps to title)."""
        return self.title

    @property
    def metadata(self) -> dict:
        """Metadata associated with the document."""
        return {
            "id": self.id,
            "extension": self.extension,
            "description": self.description,
            "labels": self.labels,
        }

    def cast_to_langchain(self):
        """Casts a SourceDocument into a langchain.Document object."""
        document = langchain_core.documents.Document(
            page_content=self.complete_content,
            metadata={"id": self.id, "context": self.description, "title": self.title},
        )
        return document


@dataclass
class ChunkedDocument:
    """Document that has been chunked.

    Contains a collection of Chunks (TextChunk, ImageChunk, TableChunk)
    resulting from chunking a SourceDocument.
    """

    chunks: list[Chunk]
    metadata: dict = field(default_factory=dict)
