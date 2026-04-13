"""Tests for LLM-as-judge batch methods."""

from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest

from src.evaluation.llm_as_judge import (
    _parse_batch_yes_no_scores,
    binary_score_batch,
    per_chunk_hit_score_batch,
)


class TestParseBatchYesNoScores:
    """Test batch response parsing."""

    def test_basic_numbered_format(self):
        """Test 'N: YES/NO' format."""
        text = """1: YES
2: NO
3: YES"""
        result = _parse_batch_yes_no_scores(text, expected_count=3)
        assert result == [1.0, 0.0, 1.0]

    def test_parentheses_format(self):
        """Test 'N) YES/NO' format."""
        text = """1) YES
2) NO
3) YES"""
        result = _parse_batch_yes_no_scores(text, expected_count=3)
        assert result == [1.0, 0.0, 1.0]

    def test_dot_format(self):
        """Test 'N. YES/NO' format."""
        text = """1. YES
2. NO
3. YES"""
        result = _parse_batch_yes_no_scores(text, expected_count=3)
        assert result == [1.0, 0.0, 1.0]

    def test_mixed_whitespace(self):
        """Test with variable whitespace."""
        text = """1:   YES
2  :  NO
3    :    YES"""
        result = _parse_batch_yes_no_scores(text, expected_count=3)
        assert result == [1.0, 0.0, 1.0]

    def test_case_insensitive(self):
        """Test case-insensitive parsing."""
        text = """1: yes
2: no
3: Yes
4: NO"""
        result = _parse_batch_yes_no_scores(text, expected_count=4)
        assert result == [1.0, 0.0, 1.0, 0.0]

    def test_count_mismatch(self):
        """Test mismatch detection."""
        text = """1: YES
2: NO"""
        result = _parse_batch_yes_no_scores(text, expected_count=3)
        assert result is None

    def test_empty_input(self):
        """Test empty input handling."""
        result = _parse_batch_yes_no_scores("", expected_count=1)
        assert result is None

    def test_incomplete_format(self):
        """Test with lines missing or malformed."""
        text = """1: YES
invalid line
3: YES"""
        result = _parse_batch_yes_no_scores(text, expected_count=3)
        assert result is None

    def test_extra_lines_ignored(self):
        """Test that extra non-matching lines are ignored but count is strict."""
        text = """Item 1: YES
1: YES
Item 2: NO
2: NO
Item 3: YES
3: YES"""
        result = _parse_batch_yes_no_scores(text, expected_count=3)
        assert result == [1.0, 0.0, 1.0]

    def test_single_item(self):
        """Test single item parsing."""
        result = _parse_batch_yes_no_scores("1: YES", expected_count=1)
        assert result == [1.0]

    def test_many_items(self):
        """Test with many items."""
        lines = [f"{i}: {'YES' if i % 2 == 0 else 'NO'}" for i in range(1, 11)]
        text = "\n".join(lines)
        result = _parse_batch_yes_no_scores(text, expected_count=10)
        expected = [1.0 if i % 2 == 0 else 0.0 for i in range(1, 11)]
        assert result == expected


class TestBinaryScoreBatch:
    """Test batch binary scoring."""

    def test_batch_score_basic(self):
        """Test basic batch scoring with mock LLM."""
        # Setup mock LLM
        mock_llm = MagicMock()
        mock_response = MagicMock()
        mock_response.choices[0].message.content = "1: YES\n2: NO\n3: YES"
        mock_llm.chat.complete.return_value = mock_response

        queries = ["Q1", "Q2", "Q3"]
        answers = ["A1", "A2", "A3"]
        chunks_list = [["C1", "C2"], ["C3", "C4"], ["C5", "C6"]]

        scores = binary_score_batch(
            queries=queries,
            answers=answers,
            chunks_list=chunks_list,
            llm=mock_llm,
        )

        assert scores == [1.0, 0.0, 1.0]
        assert mock_llm.chat.complete.call_count == 1  # Single batch call

    def test_batch_score_multiple_batches(self):
        """Test batch scoring with multiple batches processing correctly."""
        mock_llm = MagicMock()
        # Provide more responses than needed to avoid side_effect exhaustion
        mock_llm.chat.complete.return_value = MagicMock(
            choices=[MagicMock(message=MagicMock(content="1: YES"))]
        )

        queries = ["Q1", "Q2"]
        answers = ["A1", "A2"]
        chunks_list = [["C1"], ["C2"]]

        scores = binary_score_batch(
            queries=queries,
            answers=answers,
            chunks_list=chunks_list,
            llm=mock_llm,
            batch_size=1,  # One item per batch to force multiple calls
        )

        assert len(scores) == 2
        assert mock_llm.chat.complete.call_count >= 2  # At least 2 batches

    def test_batch_score_input_mismatch(self):
        """Test error on mismatched inputs."""
        mock_llm = MagicMock()

        with pytest.raises(ValueError, match="Length mismatch"):
            binary_score_batch(
                queries=["Q1", "Q2"],
                answers=["A1"],  # Wrong length
                chunks_list=[["C1"], ["C2"]],
                llm=mock_llm,
            )

    def test_batch_score_empty_input(self):
        """Test empty input handling."""
        mock_llm = MagicMock()

        scores = binary_score_batch(
            queries=[],
            answers=[],
            chunks_list=[],
            llm=mock_llm,
        )

        assert scores == []
        assert mock_llm.chat.complete.call_count == 0

    def test_batch_score_missing_llm(self):
        """Test error when LLM is None."""
        with pytest.raises(ValueError, match="llm is required"):
            binary_score_batch(
                queries=["Q1"],
                answers=["A1"],
                chunks_list=[["C1"]],
                llm=None,
            )

    def test_batch_score_use_llm_false(self):
        """Test error when use_llm is False."""
        mock_llm = MagicMock()

        with pytest.raises(ValueError, match="use_llm must be True"):
            binary_score_batch(
                queries=["Q1"],
                answers=["A1"],
                chunks_list=[["C1"]],
                llm=mock_llm,
                use_llm=False,
            )


class TestPerChunkHitScoreBatch:
    """Test batch per-chunk hit scoring."""

    @patch("src.evaluation.llm_as_judge.per_chunk_hit_score")
    def test_per_chunk_hit_score_batch_basic(self, mock_per_chunk):
        """Test basic per-chunk batch scoring."""
        mock_per_chunk.side_effect = [0.75, 0.5, 1.0]

        queries = ["Q1", "Q2", "Q3"]
        answers = ["A1", "A2", "A3"]
        chunks_list = [["C1", "C2"], ["C3", "C4"], ["C5"]]

        mock_llm = MagicMock()
        scores = per_chunk_hit_score_batch(
            queries=queries,
            answers=answers,
            chunks_list=chunks_list,
            llm=mock_llm,
        )

        assert scores == [0.75, 0.5, 1.0]
        assert mock_per_chunk.call_count == 3

    def test_per_chunk_hit_score_batch_input_mismatch(self):
        """Test error on mismatched inputs."""
        mock_llm = MagicMock()

        with pytest.raises(ValueError, match="Length mismatch"):
            per_chunk_hit_score_batch(
                queries=["Q1"],
                answers=["A1", "A2"],  # Wrong length
                chunks_list=[["C1"]],
                llm=mock_llm,
            )

    @patch("src.evaluation.llm_as_judge.per_chunk_hit_score")
    def test_per_chunk_hit_score_batch_empty(self, mock_per_chunk):
        """Test empty input handling."""
        mock_llm = MagicMock()

        scores = per_chunk_hit_score_batch(
            queries=[],
            answers=[],
            chunks_list=[],
            llm=mock_llm,
        )

        assert scores == []
        assert mock_per_chunk.call_count == 0

    @patch("src.evaluation.llm_as_judge.per_chunk_hit_score")
    def test_per_chunk_hit_score_batch_maintains_order(self, mock_per_chunk):
        """Test that output order matches input order."""
        mock_per_chunk.side_effect = [0.1, 0.9, 0.5, 0.75]

        queries = ["Q1", "Q2", "Q3", "Q4"]
        answers = ["A1", "A2", "A3", "A4"]
        chunks_list = [["C1"], ["C2"], ["C3"], ["C4"]]

        mock_llm = MagicMock()
        scores = per_chunk_hit_score_batch(
            queries=queries,
            answers=answers,
            chunks_list=chunks_list,
            llm=mock_llm,
        )

        assert scores == [0.1, 0.9, 0.5, 0.75]


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
