"""Proposition chunker implementation.

Splits each document into chunks by newline, so a document with
"P1\nP2\nP3" yields three chunks: "P1", "P2", "P3".
"""

from __future__ import annotations

from src.architecture.Chunking import Chunker
from src.document_models.document import ChunkedDocument, SourceDocument, TextChunk


class PropositionChunker(Chunker):
    """Chunker that splits documents into newline-delimited propositions."""

    def overlap(self) -> int:
        """No overlap between proposition chunks."""
        return 0

    def _chunk_doc(self, data_file: SourceDocument) -> ChunkedDocument:
        content = data_file.complete_content
        if not content:
            raise ValueError(f"Document {data_file.id} has no content to chunk.")

        base_meta: dict[str, str | int] = {"title": data_file.title}
        base_meta.update(data_file.metadata)

        chunks = [
            TextChunk(
                content=line,
                metadata=base_meta,
                document_id=data_file.id,
                document_title=data_file.title,
            )
            for line in content.splitlines()
            if line.strip()
        ]

        return ChunkedDocument(chunks=chunks, metadata=data_file.metadata)

    def chunk(self, data: list[SourceDocument]) -> list[ChunkedDocument]:
        """Chunk documents by newline into proposition chunks."""
        return [self._chunk_doc(data_file) for data_file in data]
