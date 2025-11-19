"""Baseline chunker implementation for Mistral RAG.

This adapts logic from the legacy `mistralRAG.old.py` where documents
were split either by pages (if provided) or by fixed-size character windows.

We map existing `Document` objects (from `src.classes`) into the
architecture abstraction `DataFile`/`Chunk` to keep the layering clean.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import List

from src.architecture.Chunking import Chunker, DataFile, Chunk
from src.classes import Document


@dataclass
class TextDataFile(DataFile):
	filename: str
	metadata: dict
	content: str


@dataclass
class TextChunk(Chunk):
	content: str
	metadata: dict


class BaselineChunker(Chunker):
	"""Concrete chunker using fixed-size character windows.

	- If a document has `pages_content`, each page is chunked separately.
	- Otherwise, the full `complete_content` is chunked.
	"""

	def __init__(self, chunk_size: int = 2048):
		self.chunk_size = chunk_size

	def _chunk_text(self, text: str, base_meta: dict) -> List[TextChunk]:
		chunks: List[TextChunk] = []
		for i in range(0, len(text), self.chunk_size):
			part = text[i : i + self.chunk_size]
			if part.strip():
				chunk_meta = dict(base_meta)
				chunk_meta["offset_start"] = i
				chunk_meta["offset_end"] = i + len(part)
				chunks.append(TextChunk(content=part, metadata=chunk_meta))
		return chunks

	def chunk(self, data: list[DataFile]) -> list[Chunk]:  # type: ignore[override]
		out: List[Chunk] = []
		for df in data:
			# Accept already wrapped TextDataFile or wrap a Document
			if isinstance(df, TextDataFile):
				out.extend(self._chunk_text(df.content, df.metadata))
			elif isinstance(df, Document):  # direct Document usage
				base_meta = {"document_id": df.id, "title": df.title}
				if df.pages_content:
					for page_idx, page_text in enumerate(df.pages_content):
						page_meta = dict(base_meta)
						page_meta["page_number"] = page_idx + 1
						out.extend(self._chunk_text(page_text, page_meta))
				else:
					out.extend(self._chunk_text(df.complete_content, base_meta))
			else:
				# Fallback: attempt generic attribute access
				content = getattr(df, "content", "")
				meta = getattr(df, "metadata", {})
				if content:
					out.extend(self._chunk_text(content, meta))
		return out

__all__ = [
	"BaselineChunker",
	"TextDataFile",
	"TextChunk",
]
