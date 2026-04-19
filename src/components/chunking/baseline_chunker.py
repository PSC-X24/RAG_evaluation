"""Baseline chunker implementation for Mistral RAG.

This adapts logic from the legacy `mistralRAG.old.py` where documents
were split either by pages (if provided) or by fixed-size character windows.

Takes a list of SourceDocument objects and returns a list of ChunkedDocument objects.
"""

from __future__ import annotations

from collections.abc import Sequence

from src.core.architecture.chunking import Chunker
from src.core.models import ChunkedDocument, SourceDocument, TextChunk


class BaselineChunker(Chunker):
    """Concrete chunker using fixed-size character windows.

    - If a document has `pages_content`, each page is chunked separately.
    - Otherwise, the full `complete_content` is chunked.
    - Returns a list of ChunkedDocument objects, each containing TextChunk objects.
    """

    def __init__(self, chunk_size: int = 1024, overlap_size: int | None = None, use_page_breaks: bool = False):
        """Initialize the baseline chunker.

        Args:
                chunk_size: Size of each chunk in characters.
                overlap_size: Size of the overlap between chunks.
                use_page_breaks: Whether to chunk per page when pages_content is available. Average good value is 128-512 token so around 4x that in characters: 512-2048.

        """
        self.chunk_size = chunk_size
        if overlap_size is not None:
            self.overlap_size = overlap_size
        else:
            self.overlap_size = chunk_size // 10  # 10% overlap to preserve context across chunk boundaries
        self.use_page_breaks = use_page_breaks

    def overlap(self) -> int:
        """Return the overlap size in characters."""
        return self.overlap_size

    def _chunk_text(
        self,
        text: str,
        base_meta: dict | None = None,
        document_id: int | None = None,
        document_title: str | None = None,
        page_span: list[int] | None = None,
        page_boundaries: list[tuple[int, int, int]] | None = None,
    ) -> list[TextChunk]:
        """Chunk text into fixed-size TextChunk objects.

        Args:
                text: Text content to chunk.
                base_meta: Base metadata to include in each chunk.
                document_id: Optional document ID for evaluation.
                document_title: Optional document title for evaluation.
                page_span: Optional page span for evaluation.

        Returns:
                List of TextChunk objects.

        """
        chunks: list[TextChunk] = []
        for i in range(0, len(text), self.chunk_size):
            part = text[
                i : i + self.chunk_size + self.overlap_size
            ]  # overlap with next chunk to preserve context across boundaries
            if part.strip():
                chunk_meta = dict(base_meta) if base_meta is not None else {}
                chunk_meta["offset_start"] = i
                chunk_meta["offset_end"] = i + len(part)
                chunk_meta["overlap"] = self.overlap_size  # for evaluation purposes
                chunk_page_span = page_span
                if chunk_page_span is None and page_boundaries:
                    chunk_end = i + len(part)
                    chunk_page_span = self._pages_for_char_span(i, chunk_end, page_boundaries)
                chunks.append(
                    TextChunk(
                        content=part,
                        metadata=chunk_meta,
                        document_id=document_id,
                        document_title=document_title,
                        page_span=chunk_page_span,
                    )
                )
        return chunks

    @staticmethod
    def _pages_for_char_span(
        span_start: int,
        span_end: int,
        page_boundaries: list[tuple[int, int, int]],
    ) -> list[int]:
        """Return page numbers intersecting [span_start, span_end)."""
        pages: list[int] = []
        for page_start, page_end, page_number in page_boundaries:
            if span_start < page_end and page_start < span_end:
                pages.append(page_number)
        return pages

    @staticmethod
    def _build_page_boundaries(pages_content: list[str]) -> list[tuple[int, int, int]]:
        """Build (start, end, page_number) boundaries for concatenated pages text."""
        boundaries: list[tuple[int, int, int]] = []
        cursor = 0
        for page_number, page_text in enumerate(pages_content, start=1):
            page_len = len(page_text)
            boundaries.append((cursor, cursor + page_len, page_number))
            cursor += page_len
        return boundaries

    def _chunk_datafile(self, data_file: SourceDocument) -> ChunkedDocument:
        """Chunk a single SourceDocument into a ChunkedDocument.

        Args:
                data_file: The SourceDocument to chunk.

        Returns:
                ChunkedDocument containing all chunks from the SourceDocument.

        """
        chunks: Sequence[TextChunk] = []

        if isinstance(data_file, SourceDocument):
            base_meta: dict[str, str | int] = {"title": data_file.title}
            base_meta.update(data_file.metadata)

            if data_file.pages_content and self.use_page_breaks:
                # Chunk each page separately
                for page_idx, page_text in enumerate(data_file.pages_content):
                    page_meta = dict(base_meta)
                    page_meta["page_number"] = page_idx + 1
                    page_chunks = self._chunk_text(
                        page_text,
                        page_meta,
                        document_id=data_file.id,
                        document_title=data_file.title,
                        page_span=[page_idx + 1],
                    )
                    chunks.extend(page_chunks)
            else:
                # Chunk full content while keeping page-span labels when pages are available.
                content = data_file.complete_content
                page_boundaries: list[tuple[int, int, int]] | None = None
                if data_file.pages_content:
                    # Use the exact pages concatenation so character offsets and page boundaries align.
                    content = "".join(data_file.pages_content).strip()
                    page_boundaries = self._build_page_boundaries(data_file.pages_content)
                elif not content:
                    content = "\n\n".join(data_file.pages_content)
                content_chunks = self._chunk_text(
                    content,
                    base_meta,
                    document_id=data_file.id,
                    document_title=data_file.title,
                    page_boundaries=page_boundaries,
                )
                chunks.extend(content_chunks)
        else:
            # Fallback: attempt generic attribute access
            content = getattr(data_file, "complete_content", getattr(data_file, "content", ""))
            meta = getattr(data_file, "metadata", {})
            # Try to extract document_id and document_title from fallback object
            document_id = getattr(data_file, "id", None)
            document_title = getattr(data_file, "title", getattr(data_file, "filename", None))
            if content:
                chunks = self._chunk_text(
                    content,
                    meta,
                    document_id=document_id,
                    document_title=document_title,
                )

        document_metadata = getattr(data_file, "metadata", {})
        return ChunkedDocument(chunks=chunks, metadata=document_metadata)  # type: ignore

    def chunk(self, data: list[SourceDocument]) -> list[ChunkedDocument]:
        """Chunk a list of SourceDocument objects into a list of ChunkedDocument objects.

        Args:
                data: List of SourceDocument objects to chunk (can be a single element).

        Returns:
                List of ChunkedDocument objects, each containing chunks from one SourceDocument.

        """
        return [self._chunk_datafile(data_file) for data_file in data]


__all__ = [
    "BaselineChunker",
]
