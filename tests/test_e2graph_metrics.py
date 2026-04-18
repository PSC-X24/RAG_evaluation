"""Tests for E2GraphRAG metrics: Context Relevance, Faithfulness, Answer Correctness."""

from __future__ import annotations

from unittest.mock import MagicMock

import pytest

from src.core.models import TextChunk
from src.evaluation.llm_as_judge import (
    answer_correctness_score,
    context_relevance_score,
    faithfulness_score,
)


def _mock_llm(content: str | None) -> MagicMock:
    """Create mock LLM with specified response content."""
    llm = MagicMock()
    choice = MagicMock()
    choice.message.content = content
    llm.chat.complete.return_value = MagicMock(choices=[choice])
    return llm


class TestContextRelevanceScore:
    """Tests for context_relevance_score metric."""

    def test_relevant_context_returns_one(self) -> None:
        """Context relevant to query should return 1.0."""
        llm = _mock_llm("YES")
        chunks = [TextChunk(content="Paris is the capital of France.")]
        result = context_relevance_score(
            "What is the capital of France?",
            chunks,
            llm,
            use_llm=True,
            model="mistral-medium",
        )
        assert result == 1.0
        llm.chat.complete.assert_called_once()

    def test_irrelevant_context_returns_zero(self) -> None:
        """Context irrelevant to query should return 0.0."""
        llm = _mock_llm("NO")
        chunks = [TextChunk(content="The best pizza recipe uses fresh tomatoes.")]
        result = context_relevance_score(
            "What is the capital of France?",
            chunks,
            llm,
            use_llm=True,
            model="mistral-medium",
        )
        assert result == 0.0

    def test_ambiguous_response_returns_zero(self) -> None:
        """Ambiguous response should default to 0.0."""
        llm = _mock_llm("MAYBE_RELEVANT")
        chunks = [TextChunk(content="Some text.")]
        result = context_relevance_score(
            "Query?",
            chunks,
            llm,
            use_llm=True,
            model="mistral-medium",
        )
        assert result == 0.0

    def test_none_response_returns_zero(self) -> None:
        """None response should return 0.0."""
        llm = _mock_llm(None)
        chunks = [TextChunk(content="Text")]
        result = context_relevance_score(
            "Q?",
            chunks,
            llm,
            use_llm=True,
            model="mistral-medium",
        )
        assert result == 0.0

    def test_stub_without_llm_warns_and_returns_one(self) -> None:
        """Without use_llm=True, should warn and return 1.0."""
        chunks = [TextChunk(content="Text")]
        with pytest.warns(UserWarning, match="stub"):
            result = context_relevance_score(
                "Q?", chunks, None, use_llm=False
            )
            assert result == 1.0

    def test_requires_llm_when_use_llm_true(self) -> None:
        """Should raise ValueError if llm is None when use_llm=True."""
        chunks = [TextChunk(content="Text")]
        with pytest.raises(ValueError, match="llm is required"):
            context_relevance_score(
                "Q?", chunks, None, use_llm=True
            )


class TestFaithfulnessScore:
    """Tests for faithfulness_score metric (Likert-5)."""

    def test_fully_supported_answer_returns_five(self) -> None:
        """Fully supported answer should return 5.0."""
        llm = _mock_llm("The answer is fully supported by the context.\nScore: 5")
        chunks = [TextChunk(content="Paris is the capital of France.")]
        result = faithfulness_score(
            "What is the capital of France?",
            "Paris",
            chunks,
            llm,
            use_llm=True,
            model="mistral-medium",
        )
        assert result == 5.0

    def test_contradictory_answer_returns_one(self) -> None:
        """Contradictory answer should return 1.0."""
        llm = _mock_llm("The answer contradicts the context.\nRating: 1")
        chunks = [TextChunk(content="Paris is the capital of France.")]
        result = faithfulness_score(
            "What is the capital of France?",
            "London",
            chunks,
            llm,
            use_llm=True,
            model="mistral-medium",
        )
        assert result == 1.0

    def test_partial_support_returns_intermediate_score(self) -> None:
        """Partially supported answer should return intermediate score."""
        llm = _mock_llm("The answer is somewhat supported. Score: 3")
        chunks = [TextChunk(content="Mixed context.")]
        result = faithfulness_score(
            "Q?",
            "A",
            chunks,
            llm,
            use_llm=True,
            model="mistral-medium",
        )
        assert result == 3.0

    def test_empty_context_returns_zero(self) -> None:
        """Empty context should return 0.0."""
        llm = _mock_llm("No context provided.")
        result = faithfulness_score(
            "Q?",
            "A",
            [],
            llm,
            use_llm=True,
            model="mistral-medium",
        )
        assert result == 0.0

    def test_none_response_returns_zero(self) -> None:
        """None response should return 0.0."""
        llm = _mock_llm(None)
        chunks = [TextChunk(content="Text")]
        result = faithfulness_score(
            "Q?",
            "A",
            chunks,
            llm,
            use_llm=True,
            model="mistral-medium",
        )
        assert result == 0.0

    def test_stub_without_llm_warns_and_returns_three(self) -> None:
        """Without use_llm=True, should warn and return 3.0."""
        chunks = [TextChunk(content="Text")]
        with pytest.warns(UserWarning, match="stub"):
            result = faithfulness_score(
                "Q?", "A", chunks, None, use_llm=False
            )
            assert result == 3.0

    def test_requires_llm_when_use_llm_true(self) -> None:
        """Should raise ValueError if llm is None when use_llm=True."""
        chunks = [TextChunk(content="Text")]
        with pytest.raises(ValueError, match="llm is required"):
            faithfulness_score(
                "Q?", "A", chunks, None, use_llm=True
            )


class TestAnswerCorrectnessScore:
    """Tests for answer_correctness_score metric."""

    def test_correct_answer_returns_one(self) -> None:
        """Correct answer should return 1.0."""
        llm = _mock_llm("YES")
        result = answer_correctness_score(
            "What is 2+2?",
            "4",
            "4",
            llm,
            use_llm=True,
            model="mistral-medium",
        )
        assert result == 1.0
        llm.chat.complete.assert_called_once()

    def test_incorrect_answer_returns_zero(self) -> None:
        """Incorrect answer should return 0.0."""
        llm = _mock_llm("NO")
        result = answer_correctness_score(
            "What is 2+2?",
            "5",
            "4",
            llm,
            use_llm=True,
            model="mistral-medium",
        )
        assert result == 0.0

    def test_ambiguous_response_returns_zero(self) -> None:
        """Ambiguous response should default to 0.0."""
        llm = _mock_llm("SOMEWHAT_CORRECT")
        result = answer_correctness_score(
            "Q?",
            "Generated",
            "Expected",
            llm,
            use_llm=True,
            model="mistral-medium",
        )
        assert result == 0.0

    def test_none_response_returns_zero(self) -> None:
        """None response should return 0.0."""
        llm = _mock_llm(None)
        result = answer_correctness_score(
            "Q?",
            "A",
            "B",
            llm,
            use_llm=True,
            model="mistral-medium",
        )
        assert result == 0.0

    def test_stub_without_llm_warns_and_returns_one(self) -> None:
        """Without use_llm=True, should warn and return 1.0."""
        with pytest.warns(UserWarning, match="stub"):
            result = answer_correctness_score(
                "Q?", "A", "B", None, use_llm=False
            )
            assert result == 1.0

    def test_requires_llm_when_use_llm_true(self) -> None:
        """Should raise ValueError if llm is None when use_llm=True."""
        with pytest.raises(ValueError, match="llm is required"):
            answer_correctness_score(
                "Q?", "A", "B", None, use_llm=True
            )
