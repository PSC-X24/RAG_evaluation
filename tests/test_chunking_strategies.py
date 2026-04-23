from __future__ import annotations

import numpy as np

from src.components.chunking import BaselineChunker, FixedLengthChunker
from src.core.models import SourceDocument


class _DeterministicEmbedder:
    """Tiny deterministic embedder for chunking tests."""

    def embed_batch(
        self,
        texts: list[str],
        batch_size: int = 32,
        input_type: str = "search_document",
    ) -> list[list[float]]:
        _ = (batch_size, input_type)
        embeddings: list[list[float]] = []
        for text in texts:
            normalized = text.lower()
            semantics = np.array(
                [
                    float(normalized.count("apple")),
                    float(normalized.count("banana")),
                    float(normalized.count("car")),
                ],
                dtype=np.float32,
            )
            if float(np.linalg.norm(semantics)) == 0.0:
                semantics = np.array([1.0, 0.0, 0.0], dtype=np.float32)
            embeddings.append(semantics.tolist())
        return embeddings


def _make_document(content: str) -> SourceDocument:
    """Create a minimal source document for tests."""
    return SourceDocument(
        id=1,
        title="demo",
        extension=".txt",
        complete_content=content,
        description="",
        labels=[],
        pages_content=[],
    )


def test_fixed_length_chunker_alias_matches_baseline_default() -> None:
    """FixedLengthChunker should produce the same chunks as baseline default mode."""
    document = _make_document("a" * 80)
    baseline_chunks = BaselineChunker(chunk_size=40).chunk([document])[0].chunks
    fixed_chunks = FixedLengthChunker(chunk_size=40).chunk([document])[0].chunks
    assert [chunk.content for chunk in baseline_chunks] == [chunk.content for chunk in fixed_chunks]


def test_sentence_strategy_preserves_sentence_boundaries() -> None:
    """Sentence strategy should not merge all sentences into one giant chunk."""
    content = "First sentence. Second sentence. Third sentence."
    chunker = BaselineChunker(chunk_size=24, strategy="sentence")
    chunks = chunker.chunk([_make_document(content)])[0].chunks
    assert len(chunks) >= 2
    assert all("." in chunk.content or "sentence" in chunk.content for chunk in chunks)


def test_paragraph_strategy_splits_on_blank_lines() -> None:
    """Paragraph strategy should split around blank lines."""
    content = "Paragraph one.\nStill one.\n\nParagraph two.\n\nParagraph three."
    chunker = BaselineChunker(chunk_size=50, strategy="paragraph")
    chunks = chunker.chunk([_make_document(content)])[0].chunks
    assert len(chunks) >= 2
    assert "Paragraph one." in chunks[0].content


def test_semantic_strategy_merges_adjacent_similar_sentences() -> None:
    """Semantic strategy should merge related adjacent content."""
    content = "Apple profit increased. Apple revenue expanded. Car engine failed."
    chunker = BaselineChunker(
        chunk_size=90,
        strategy="semantic",
        semantic_similarity_threshold=0.6,
        embedder=_DeterministicEmbedder(),  # type: ignore[arg-type]
    )
    chunks = chunker.chunk([_make_document(content)])[0].chunks
    assert len(chunks) == 2
    assert "Apple profit increased." in chunks[0].content
    assert "Apple revenue expanded." in chunks[0].content


def test_hybrid_strategy_splits_large_semantic_groups_with_overlap() -> None:
    """Hybrid mode should apply semantic grouping then sliding split on large groups."""
    content = "Apple alpha. Apple beta. Apple gamma. Apple delta."
    chunker = BaselineChunker(
        chunk_size=60,
        strategy="hybrid",
        overlap_size=10,
        semantic_similarity_threshold=0.6,
        semantic_chunk_size=200,
        hybrid_chunk_size=25,
        embedder=_DeterministicEmbedder(),  # type: ignore[arg-type]
    )
    chunks = chunker.chunk([_make_document(content)])[0].chunks
    assert len(chunks) >= 2
    assert chunks[0].metadata.get("chunking_strategy") == "hybrid"
