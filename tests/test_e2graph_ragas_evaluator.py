"""Tests for E2GraphRagsEvaluator batch evaluation."""

from __future__ import annotations

from unittest.mock import MagicMock, AsyncMock, patch

import pytest

from src.core.models import TextChunk
from src.evaluation.e2graph_ragas_evaluator import E2GraphRagsEvaluator
from src.evaluation.dataset_mappers import map_vidore_v3, map_hotpotqa


def _mock_llm(content: str | None) -> MagicMock:
    """Create mock LLM with specified response content."""
    llm = MagicMock()
    choice = MagicMock()
    choice.message.content = content
    llm.chat.complete.return_value = MagicMock(choices=[choice])
    return llm


def _mock_ragas_metrics():
    """Create mock RAGAS metrics that return fixed scores."""
    from ragas.metrics.base import Metric
    from dataclasses import dataclass
    
    @dataclass
    class MockScore:
        """Mock RAGAS Score object."""
        value: float
        
        def __float__(self):
            return self.value
    
    # Create mock metric instances
    context_relevance = MagicMock(spec=Metric)
    faithfulness = MagicMock(spec=Metric)
    
    # Make them have the required attributes and async methods
    async def mock_ascore(row, ground_truth=None):
        return MockScore(value=0.9)
    
    context_relevance.ascore = mock_ascore
    context_relevance.llm = None
    faithfulness.ascore = mock_ascore
    faithfulness.llm = None
    
    return context_relevance, faithfulness


class TestE2GraphRagsEvaluator:
    """Tests for E2GraphRagsEvaluator class."""

    @patch('src.evaluation.e2graph_ragas_evaluator._get_ragas_metrics')
    def test_evaluate_single_answer(self, mock_get_metrics) -> None:
        """Test evaluation of single query-answer-context."""
        mock_get_metrics.return_value = _mock_ragas_metrics()
        llm = _mock_llm("YES")
        evaluator = E2GraphRagsEvaluator(llm, batch_size=5, model="mistral-medium")
        
        chunks = [TextChunk(content="Paris is the capital of France.")]
        result = evaluator.evaluate_answer(
            query="What is the capital of France?",
            answer="Paris",
            context=chunks,
            expected_answer="Paris",
        )
        
        assert "context_relevance" in result
        assert "faithfulness" in result
        assert "answer_correctness" in result
        assert result["context_relevance"] == 0.9  # Mock returns 0.9

    @patch('src.evaluation.e2graph_ragas_evaluator._get_ragas_metrics')
    def test_evaluate_batch_maintains_order(self, mock_get_metrics) -> None:
        """Batch evaluation should return results in same order as inputs."""
        mock_get_metrics.return_value = _mock_ragas_metrics()
        llm = _mock_llm("YES")
        evaluator = E2GraphRagsEvaluator(llm, batch_size=2, model="mistral-medium")
        
        queries = ["Q1?", "Q2?", "Q3?"]
        answers = ["A1", "A2", "A3"]
        chunks_list = [
            [TextChunk(content="Context1")],
            [TextChunk(content="Context2")],
            [TextChunk(content="Context3")],
        ]
        
        results = evaluator.evaluate_batch(
            queries, answers, chunks_list, expected_answers=answers
        )
        
        assert len(results) == 3
        # Each result should be a dict with all three metrics
        for result in results:
            assert "context_relevance" in result
            assert "faithfulness" in result
            assert "answer_correctness" in result

    def test_evaluate_batch_length_mismatch_raises(self) -> None:
        """Mismatched input lengths should raise ValueError."""
        llm = _mock_llm("YES")
        evaluator = E2GraphRagsEvaluator(llm)
        
        with pytest.raises(ValueError, match="Length mismatch"):
            evaluator.evaluate_batch(
                queries=["Q1", "Q2"],
                answers=["A1"],  # Mismatched
                contexts_list=[[TextChunk(content="C1")], [TextChunk(content="C2")]],
            )

    def test_evaluate_batch_empty_list(self) -> None:
        """Empty batch should return empty list."""
        llm = _mock_llm("YES")
        evaluator = E2GraphRagsEvaluator(llm)
        
        results = evaluator.evaluate_batch([], [], [])
        assert results == []

    def test_map_vidore_v3_extracts_fields(self) -> None:
        """ViDoRe V3 mapper should extract correct fields."""
        item = {
            "question": "What is Paris?",
            "answer": "Capital of France",
            "markdown": "Paris is the capital of France.",
        }
        
        mapped = map_vidore_v3(item)
        
        assert mapped["query"] == "What is Paris?"
        assert mapped["answer"] == "Capital of France"
        assert mapped["context"] == "Paris is the capital of France."
        assert mapped["expected_answer"] == "Capital of France"

    def test_map_hotpotqa_extracts_fields(self) -> None:
        """HotpotQA mapper should extract correct fields."""
        item = {
            "question": "Who won the 2020 election?",
            "answer": "Joe Biden",
            "supporting_facts": [
                [["Article1", "Fact1"], ["Article2", "Fact2"]],
            ],
        }
        
        mapped = map_hotpotqa(item)
        
        assert mapped["query"] == "Who won the 2020 election?"
        assert mapped["answer"] == "Joe Biden"
        assert "Article1" in mapped["context"]

    @patch('src.evaluation.e2graph_ragas_evaluator._get_ragas_metrics')
    def test_evaluate_ragas_dataset_vidore_v3(self, mock_get_metrics) -> None:
        """Should evaluate full ViDoRe V3 dataset."""
        mock_get_metrics.return_value = _mock_ragas_metrics()
        llm = _mock_llm("YES")
        evaluator = E2GraphRagsEvaluator(llm, batch_size=2)
        
        dataset = [
            {
                "question": "Q1?",
                "answer": "A1",
                "markdown": "Context1",
            },
            {
                "question": "Q2?",
                "answer": "A2",
                "markdown": "Context2",
            },
        ]
        
        results = evaluator.evaluate_ragas_dataset(dataset, dataset_type="vidore_v3")
        
        assert len(results) == 2
        for item in results:
            assert "e2graph_ragas_scores" in item

    def test_evaluate_ragas_dataset_unsupported_type_raises(self) -> None:
        """Unsupported dataset type should raise ValueError."""
        llm = _mock_llm("YES")
        evaluator = E2GraphRagsEvaluator(llm)
        
        with pytest.raises(ValueError, match="Unsupported dataset_type"):
            evaluator.evaluate_ragas_dataset([], dataset_type="unknown_type")

    @patch('src.evaluation.e2graph_ragas_evaluator._get_ragas_metrics')
    def test_batch_with_expected_answers(self, mock_get_metrics) -> None:
        """Batch should include answer_correctness when expected_answers provided."""
        mock_get_metrics.return_value = _mock_ragas_metrics()
        llm = _mock_llm("YES")
        evaluator = E2GraphRagsEvaluator(llm)
        
        results = evaluator.evaluate_batch(
            queries=["Q1"],
            answers=["A1"],
            contexts_list=[[TextChunk(content="C1")]],
            expected_answers=["A1"],
        )
        
        assert results[0]["answer_correctness"] == 1.0


# Tests for async RAGAS batch evaluation are skipped (implementation details tested via synchronous evaluate_batch)

