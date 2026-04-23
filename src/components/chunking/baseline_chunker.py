"""Chunker strategies for text documents in the RAG pipeline.

The historical `BaselineChunker` behavior is now named `fixed_length`.
This module also provides sentence-level, paragraph-level, semantic, and
hybrid chunking while preserving the original public class name for
backward compatibility.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
import re

import numpy as np

from src.components.embedding.embedding_client import EmbeddingClient, get_embedder
from src.core.architecture.chunking import Chunker
from src.core.models import ChunkedDocument, SourceDocument, TextChunk

_SENTENCE_SPLIT_PATTERN = re.compile(r".+?(?:[.!?](?=\s|$)|$)", re.DOTALL)
_PARAGRAPH_SPLIT_PATTERN = re.compile(r"\n\s*\n+")
_SUPPORTED_STRATEGIES = {"fixed_length", "sentence", "paragraph", "semantic", "hybrid"}


@dataclass
class _SpanSegment:
    """Internal text segment that retains source offsets."""

    text: str
    start: int
    end: int


class BaselineChunker(Chunker):
    """Chunk documents with one of the supported strategies.

    Args:
        chunk_size: Max chunk size in characters for all size-bounded strategies.
        overlap_size: Character overlap used by fixed-length and hybrid sliding windows.
        use_page_breaks: Whether to process each page independently when available.
        strategy: Chunking strategy. One of `fixed_length`, `sentence`, `paragraph`,
            `semantic`, `hybrid`.
        semantic_similarity_threshold: Similarity threshold used by semantic grouping.
        semantic_batch_size: Embedding batch size for semantic/hybrid chunking.
        semantic_chunk_size: Maximum size allowed for one semantically merged chunk.
        hybrid_chunk_size: Maximum output chunk size in hybrid mode after semantic grouping.
        embedder: Optional pre-built embedding client. If omitted, the shared embedder
            router from `src.components.embedding` is used.
    """

    def __init__(
        self,
        chunk_size: int = 1024,
        overlap_size: int | None = None,
        use_page_breaks: bool = False,
        *,
        strategy: str = "fixed_length",
        semantic_similarity_threshold: float = 0.75,
        semantic_batch_size: int = 64,
        semantic_chunk_size: int | None = None,
        hybrid_chunk_size: int | None = None,
        embedder: EmbeddingClient | None = None,
    ) -> None:
        self.chunk_size = chunk_size
        self.overlap_size = overlap_size if overlap_size is not None else max(chunk_size // 10, 0)
        self.use_page_breaks = use_page_breaks
        self.strategy = strategy.strip().lower()
        if self.strategy not in _SUPPORTED_STRATEGIES:
            supported = ", ".join(sorted(_SUPPORTED_STRATEGIES))
            raise ValueError(f"Unsupported chunking strategy '{strategy}'. Supported strategies: {supported}.")

        self.semantic_similarity_threshold = semantic_similarity_threshold
        self.semantic_batch_size = semantic_batch_size
        self.semantic_chunk_size = semantic_chunk_size or chunk_size
        self.hybrid_chunk_size = hybrid_chunk_size or chunk_size
        self._embedder = embedder

    def overlap(self) -> int:
        """Return the overlap size in characters."""
        return self.overlap_size

    def _get_embedder(self) -> EmbeddingClient:
        """Lazily initialize and return the configured embedding client."""
        if self._embedder is None:
            self._embedder = get_embedder()
        return self._embedder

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

    @staticmethod
    def _trimmed_segment(text: str, start: int, end: int) -> _SpanSegment | None:
        """Return a segment with surrounding whitespace removed."""
        if start >= end:
            return None
        raw = text[start:end]
        trimmed = raw.strip()
        if not trimmed:
            return None
        left_shift = len(raw) - len(raw.lstrip())
        cleaned_start = start + left_shift
        cleaned_end = cleaned_start + len(trimmed)
        return _SpanSegment(text=trimmed, start=cleaned_start, end=cleaned_end)

    def _split_sentence_segments(self, text: str) -> list[_SpanSegment]:
        """Split text into sentence-like segments with offsets."""
        segments: list[_SpanSegment] = []
        for match in _SENTENCE_SPLIT_PATTERN.finditer(text):
            candidate = self._trimmed_segment(text, match.start(), match.end())
            if candidate is not None:
                segments.append(candidate)
        if segments:
            return segments
        candidate = self._trimmed_segment(text, 0, len(text))
        return [candidate] if candidate is not None else []

    def _split_paragraph_segments(self, text: str) -> list[_SpanSegment]:
        """Split text by blank-line paragraph boundaries with offsets."""
        segments: list[_SpanSegment] = []
        cursor = 0
        for match in _PARAGRAPH_SPLIT_PATTERN.finditer(text):
            candidate = self._trimmed_segment(text, cursor, match.start())
            if candidate is not None:
                segments.append(candidate)
            cursor = match.end()
        candidate = self._trimmed_segment(text, cursor, len(text))
        if candidate is not None:
            segments.append(candidate)
        return segments

    def _make_chunk(
        self,
        content: str,
        start: int,
        end: int,
        base_meta: dict | None = None,
        document_id: int | None = None,
        document_title: str | None = None,
        page_span: list[int] | None = None,
        page_boundaries: list[tuple[int, int, int]] | None = None,
    ) -> TextChunk:
        """Build one TextChunk with aligned metadata and page span."""
        chunk_meta = dict(base_meta) if base_meta is not None else {}
        chunk_meta["offset_start"] = start
        chunk_meta["offset_end"] = end
        chunk_meta["overlap"] = self.overlap_size
        chunk_meta["chunking_strategy"] = self.strategy
        resolved_page_span = page_span
        if resolved_page_span is None and page_boundaries:
            resolved_page_span = self._pages_for_char_span(start, end, page_boundaries)
        return TextChunk(
            content=content,
            metadata=chunk_meta,
            document_id=document_id,
            document_title=document_title,
            page_span=resolved_page_span,
        )

    def _chunk_fixed_length(
        self,
        text: str,
        base_meta: dict | None = None,
        document_id: int | None = None,
        document_title: str | None = None,
        page_span: list[int] | None = None,
        page_boundaries: list[tuple[int, int, int]] | None = None,
    ) -> list[TextChunk]:
        """Chunk text into fixed-size windows with optional overlap."""
        if not text:
            return []
        chunks: list[TextChunk] = []
        step = max(self.chunk_size, 1)
        for start in range(0, len(text), step):
            end = min(start + self.chunk_size + self.overlap_size, len(text))
            segment = self._trimmed_segment(text, start, end)
            if segment is None:
                continue
            chunks.append(
                self._make_chunk(
                    content=segment.text,
                    start=segment.start,
                    end=segment.end,
                    base_meta=base_meta,
                    document_id=document_id,
                    document_title=document_title,
                    page_span=page_span,
                    page_boundaries=page_boundaries,
                )
            )
        return chunks

    def _chunk_sentence_level(
        self,
        text: str,
        base_meta: dict | None = None,
        document_id: int | None = None,
        document_title: str | None = None,
        page_span: list[int] | None = None,
        page_boundaries: list[tuple[int, int, int]] | None = None,
    ) -> list[TextChunk]:
        """Chunk text by sentence groups bounded by `chunk_size`."""
        sentence_segments = self._split_sentence_segments(text)
        if not sentence_segments:
            return []
        grouped: list[_SpanSegment] = []
        current_texts: list[str] = []
        current_start = sentence_segments[0].start
        current_end = sentence_segments[0].start
        for segment in sentence_segments:
            merged_text = " ".join(current_texts + [segment.text]).strip()
            if current_texts and len(merged_text) > self.chunk_size:
                grouped.append(_SpanSegment(text=" ".join(current_texts), start=current_start, end=current_end))
                current_texts = [segment.text]
                current_start = segment.start
                current_end = segment.end
            else:
                current_texts.append(segment.text)
                current_end = segment.end
        if current_texts:
            grouped.append(_SpanSegment(text=" ".join(current_texts), start=current_start, end=current_end))
        return [
            self._make_chunk(
                content=segment.text,
                start=segment.start,
                end=segment.end,
                base_meta=base_meta,
                document_id=document_id,
                document_title=document_title,
                page_span=page_span,
                page_boundaries=page_boundaries,
            )
            for segment in grouped
        ]

    def _chunk_paragraph_level(
        self,
        text: str,
        base_meta: dict | None = None,
        document_id: int | None = None,
        document_title: str | None = None,
        page_span: list[int] | None = None,
        page_boundaries: list[tuple[int, int, int]] | None = None,
    ) -> list[TextChunk]:
        """Chunk text by paragraph boundaries and size-bound merge."""
        paragraph_segments = self._split_paragraph_segments(text)
        if not paragraph_segments:
            return []
        grouped: list[_SpanSegment] = []
        current_texts: list[str] = []
        current_start = paragraph_segments[0].start
        current_end = paragraph_segments[0].start
        for segment in paragraph_segments:
            merged_text = "\n\n".join(current_texts + [segment.text]).strip()
            if current_texts and len(merged_text) > self.chunk_size:
                grouped.append(_SpanSegment(text="\n\n".join(current_texts), start=current_start, end=current_end))
                current_texts = [segment.text]
                current_start = segment.start
                current_end = segment.end
            else:
                current_texts.append(segment.text)
                current_end = segment.end
        if current_texts:
            grouped.append(_SpanSegment(text="\n\n".join(current_texts), start=current_start, end=current_end))
        return [
            self._make_chunk(
                content=segment.text,
                start=segment.start,
                end=segment.end,
                base_meta=base_meta,
                document_id=document_id,
                document_title=document_title,
                page_span=page_span,
                page_boundaries=page_boundaries,
            )
            for segment in grouped
        ]

    @staticmethod
    def _cosine_similarity(left_vector: np.ndarray, right_vector: np.ndarray) -> float:
        """Compute cosine similarity between two vectors."""
        left_norm = float(np.linalg.norm(left_vector))
        right_norm = float(np.linalg.norm(right_vector))
        if left_norm == 0.0 or right_norm == 0.0:
            return 0.0
        return float(np.dot(left_vector, right_vector) / (left_norm * right_norm))

    def _semantic_group_segments(
        self,
        segments: list[_SpanSegment],
        *,
        max_chunk_size: int,
    ) -> list[_SpanSegment]:
        """Merge adjacent segments when semantic similarity is above threshold."""
        if not segments:
            return []
        if len(segments) == 1:
            return segments

        embedder = self._get_embedder()
        vectors = np.array(
            embedder.embed_batch(
                [segment.text for segment in segments],
                batch_size=self.semantic_batch_size,
                input_type="search_document",
            ),
            dtype=np.float32,
        )

        grouped: list[_SpanSegment] = [segments[0]]
        grouped_vectors: list[np.ndarray] = [vectors[0]]
        group_counts: list[int] = [1]

        for index in range(1, len(segments)):
            candidate_segment = segments[index]
            candidate_vector = vectors[index]
            previous_segment = grouped[-1]
            similarity = self._cosine_similarity(grouped_vectors[-1], candidate_vector)
            merged_size = len(previous_segment.text) + 2 + len(candidate_segment.text)
            if similarity >= self.semantic_similarity_threshold and merged_size <= max_chunk_size:
                grouped[-1] = _SpanSegment(
                    text=f"{previous_segment.text}\n\n{candidate_segment.text}",
                    start=previous_segment.start,
                    end=candidate_segment.end,
                )
                count = group_counts[-1]
                grouped_vectors[-1] = ((grouped_vectors[-1] * count) + candidate_vector) / (count + 1)
                group_counts[-1] = count + 1
            else:
                grouped.append(candidate_segment)
                grouped_vectors.append(candidate_vector)
                group_counts.append(1)
        return grouped

    def _chunk_semantic(
        self,
        text: str,
        base_meta: dict | None = None,
        document_id: int | None = None,
        document_title: str | None = None,
        page_span: list[int] | None = None,
        page_boundaries: list[tuple[int, int, int]] | None = None,
    ) -> list[TextChunk]:
        """Chunk text by semantic grouping of sentence-level pre-chunks."""
        sentence_segments = self._split_sentence_segments(text)
        grouped_segments = self._semantic_group_segments(
            sentence_segments,
            max_chunk_size=max(self.semantic_chunk_size, 1),
        )
        return [
            self._make_chunk(
                content=segment.text,
                start=segment.start,
                end=segment.end,
                base_meta=base_meta,
                document_id=document_id,
                document_title=document_title,
                page_span=page_span,
                page_boundaries=page_boundaries,
            )
            for segment in grouped_segments
        ]

    def _chunk_hybrid(
        self,
        text: str,
        base_meta: dict | None = None,
        document_id: int | None = None,
        document_title: str | None = None,
        page_span: list[int] | None = None,
        page_boundaries: list[tuple[int, int, int]] | None = None,
    ) -> list[TextChunk]:
        """Semantic grouping followed by fixed-length sliding windows when needed."""
        sentence_segments = self._split_sentence_segments(text)
        semantic_segments = self._semantic_group_segments(
            sentence_segments,
            max_chunk_size=max(self.semantic_chunk_size, 1),
        )
        chunks: list[TextChunk] = []
        for segment in semantic_segments:
            if len(segment.text) <= self.hybrid_chunk_size:
                chunks.append(
                    self._make_chunk(
                        content=segment.text,
                        start=segment.start,
                        end=segment.end,
                        base_meta=base_meta,
                        document_id=document_id,
                        document_title=document_title,
                        page_span=page_span,
                        page_boundaries=page_boundaries,
                    )
                )
                continue

            local_offset = 0
            step = max(self.hybrid_chunk_size - self.overlap_size, 1)
            while local_offset < len(segment.text):
                local_end = min(local_offset + self.hybrid_chunk_size, len(segment.text))
                part = self._trimmed_segment(segment.text, local_offset, local_end)
                if part is not None:
                    absolute_start = segment.start + part.start
                    absolute_end = segment.start + part.end
                    chunks.append(
                        self._make_chunk(
                            content=part.text,
                            start=absolute_start,
                            end=absolute_end,
                            base_meta=base_meta,
                            document_id=document_id,
                            document_title=document_title,
                            page_span=page_span,
                            page_boundaries=page_boundaries,
                        )
                    )
                local_offset += step
        return chunks

    def _chunk_text(
        self,
        text: str,
        base_meta: dict | None = None,
        document_id: int | None = None,
        document_title: str | None = None,
        page_span: list[int] | None = None,
        page_boundaries: list[tuple[int, int, int]] | None = None,
    ) -> list[TextChunk]:
        """Dispatch chunking to the selected strategy."""
        if self.strategy == "fixed_length":
            return self._chunk_fixed_length(
                text,
                base_meta,
                document_id,
                document_title,
                page_span,
                page_boundaries,
            )
        if self.strategy == "sentence":
            return self._chunk_sentence_level(
                text,
                base_meta,
                document_id,
                document_title,
                page_span,
                page_boundaries,
            )
        if self.strategy == "paragraph":
            return self._chunk_paragraph_level(
                text,
                base_meta,
                document_id,
                document_title,
                page_span,
                page_boundaries,
            )
        if self.strategy == "semantic":
            return self._chunk_semantic(
                text,
                base_meta,
                document_id,
                document_title,
                page_span,
                page_boundaries,
            )
        return self._chunk_hybrid(
            text,
            base_meta,
            document_id,
            document_title,
            page_span,
            page_boundaries,
        )

    def _chunk_datafile(self, data_file: SourceDocument) -> ChunkedDocument:
        """Chunk one source document into one chunked document."""
        chunks: Sequence[TextChunk] = []

        if isinstance(data_file, SourceDocument):
            base_meta: dict[str, str | int] = {"title": data_file.title}
            base_meta.update(data_file.metadata)
            base_meta["chunking_strategy"] = self.strategy

            if data_file.pages_content and self.use_page_breaks:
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
                content = data_file.complete_content
                page_boundaries: list[tuple[int, int, int]] | None = None
                if data_file.pages_content:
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
            content = getattr(data_file, "complete_content", getattr(data_file, "content", ""))
            meta = getattr(data_file, "metadata", {})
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
        """Chunk a list of source documents."""
        return [self._chunk_datafile(data_file) for data_file in data]


class FixedLengthChunker(BaselineChunker):
    """Backward-compatible name for the former baseline fixed-length strategy."""

    def __init__(
        self,
        chunk_size: int = 1024,
        overlap_size: int | None = None,
        use_page_breaks: bool = False,
        **kwargs: object,
    ) -> None:
        super().__init__(
            chunk_size=chunk_size,
            overlap_size=overlap_size,
            use_page_breaks=use_page_breaks,
            strategy="fixed_length",
            **kwargs,
        )


class SentenceLevelChunker(BaselineChunker):
    """Chunker that groups text at sentence boundaries."""

    def __init__(
        self,
        chunk_size: int = 1024,
        overlap_size: int | None = None,
        use_page_breaks: bool = False,
        **kwargs: object,
    ) -> None:
        super().__init__(
            chunk_size=chunk_size,
            overlap_size=overlap_size,
            use_page_breaks=use_page_breaks,
            strategy="sentence",
            **kwargs,
        )


class ParagraphLevelChunker(BaselineChunker):
    """Chunker that groups text at paragraph boundaries."""

    def __init__(
        self,
        chunk_size: int = 1024,
        overlap_size: int | None = None,
        use_page_breaks: bool = False,
        **kwargs: object,
    ) -> None:
        super().__init__(
            chunk_size=chunk_size,
            overlap_size=overlap_size,
            use_page_breaks=use_page_breaks,
            strategy="paragraph",
            **kwargs,
        )


class SemanticChunker(BaselineChunker):
    """Chunker that semantically merges adjacent sentence-level chunks."""

    def __init__(
        self,
        chunk_size: int = 1024,
        overlap_size: int | None = None,
        use_page_breaks: bool = False,
        **kwargs: object,
    ) -> None:
        super().__init__(
            chunk_size=chunk_size,
            overlap_size=overlap_size,
            use_page_breaks=use_page_breaks,
            strategy="semantic",
            **kwargs,
        )


class HybridChunker(BaselineChunker):
    """Chunker that combines semantic grouping with sliding windows."""

    def __init__(
        self,
        chunk_size: int = 1024,
        overlap_size: int | None = None,
        use_page_breaks: bool = False,
        **kwargs: object,
    ) -> None:
        super().__init__(
            chunk_size=chunk_size,
            overlap_size=overlap_size,
            use_page_breaks=use_page_breaks,
            strategy="hybrid",
            **kwargs,
        )


__all__ = [
    "BaselineChunker",
    "FixedLengthChunker",
    "SentenceLevelChunker",
    "ParagraphLevelChunker",
    "PragraphLevelChunker",
    "SemanticChunker",
    "HybridChunker",
]
