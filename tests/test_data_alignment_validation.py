"""Tests for RagDatasetAnswer data alignment validation.

Tests verify that retrieved_chunks and retrieved_chunks_content maintain 1:1 alignment,
with proper handling of backward compatibility for old JSON format without content capture.
"""

import pytest

from src.core.models.dataset import RagDatasetAnswer
from src.core.models.scores import Scores


class TestDataAlignmentValidation:
    """Tests for 1:1 alignment between retrieved_chunks and retrieved_chunks_content."""

    def test_aligned_chunks_and_content(self):
        """Happy path: both lists have same length."""
        answer = RagDatasetAnswer(
            member_of_dataset="test_dataset",
            question_id="q1",
            answer="test answer",
            retrieved_chunks=["chunk1", "chunk2"],
            retrieved_chunks_content=["content1", "content2"],
        )
        assert answer.retrieved_chunks == ["chunk1", "chunk2"]
        assert answer.retrieved_chunks_content == ["content1", "content2"]

    def test_empty_both_lists(self):
        """Edge case: both lists empty (allowed for stub evaluation)."""
        answer = RagDatasetAnswer(
            member_of_dataset="test_dataset",
            question_id="q1",
            answer="test answer",
            retrieved_chunks=[],
            retrieved_chunks_content=[],
        )
        assert answer.retrieved_chunks == []
        assert answer.retrieved_chunks_content == []

    def test_mismatched_lengths_raises_error(self):
        """Error case: retrieved_chunks and retrieved_chunks_content have different lengths."""
        with pytest.raises(ValueError, match="Alignment mismatch"):
            RagDatasetAnswer(
                member_of_dataset="test_dataset",
                question_id="q1",
                answer="test answer",
                retrieved_chunks=["chunk1", "chunk2"],
                retrieved_chunks_content=["content1"],  # Only 1, but 2 chunks
            )

    def test_chunks_only_raises_error(self):
        """Data loss prevention: chunks exist but content empty (raises error)."""
        with pytest.raises(ValueError, match="retrieved_chunks_content is empty but retrieved_chunks has"):
            RagDatasetAnswer(
                member_of_dataset="test_dataset",
                question_id="q1",
                answer="test answer",
                retrieved_chunks=["chunk1", "chunk2"],
                retrieved_chunks_content=[],  # Empty content - now raises error
            )

    def test_from_json_with_alignment(self):
        """Loading from JSON with proper alignment."""
        data = {
            "member_of_dataset": "test_dataset",
            "question_id": "q1",
            "answer": "test answer",
            "retrieved_chunks": ["chunk1", "chunk2"],
            "retrieved_chunks_content": ["content1", "content2"],
            "relevant_chunks": ["expected1"],
            "k": 2,
            "scores": None,
        }
        answer = RagDatasetAnswer.from_json(data)
        assert answer.retrieved_chunks == ["chunk1", "chunk2"]
        assert answer.retrieved_chunks_content == ["content1", "content2"]

    def test_from_json_backward_compat_no_content_raises_error(self):
        """Loading old JSON format without content now raises error (data loss prevention)."""
        data = {
            "member_of_dataset": "test_dataset",
            "question_id": "q1",
            "answer": "test answer",
            "retrieved_chunks": ["chunk1", "chunk2"],
            # Missing retrieved_chunks_content (old format)
            "relevant_chunks": [],
            "k": 2,
            "scores": None,
        }
        with pytest.raises(ValueError, match="retrieved_chunks_content is empty but retrieved_chunks has"):
            RagDatasetAnswer.from_json(data)

    def test_from_json_mismatched_content_raises_error(self):
        """Loading JSON with mismatched lengths raises error."""
        data = {
            "member_of_dataset": "test_dataset",
            "question_id": "q1",
            "answer": "test answer",
            "retrieved_chunks": ["chunk1", "chunk2", "chunk3"],
            "retrieved_chunks_content": ["content1"],  # Mismatch
            "relevant_chunks": [],
            "k": 3,
            "scores": None,
        }
        with pytest.raises(ValueError, match="Alignment mismatch"):
            RagDatasetAnswer.from_json(data)

    def test_with_scores(self):
        """Alignment validation works alongside scores."""
        scores = Scores(precision=0.8)
        answer = RagDatasetAnswer(
            member_of_dataset="test_dataset",
            question_id="q1",
            answer="test answer",
            retrieved_chunks=["chunk1"],
            retrieved_chunks_content=["content1"],
            scores=scores,
        )
        assert answer.scores.precision == 0.8
        assert len(answer.retrieved_chunks) == len(answer.retrieved_chunks_content)


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
