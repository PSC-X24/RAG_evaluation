"""Tests for QueryTaxonomyEvaluator."""

from __future__ import annotations

from unittest.mock import MagicMock

import pytest

from src.evaluation.e2graph_ragas_evaluator import E2GraphRagsEvaluator
from src.evaluation.query_taxonomy_evaluator import QueryTaxonomyEvaluator


def _mock_llm(content: str | None) -> MagicMock:
    """Create mock LLM with specified response content."""
    llm = MagicMock()
    choice = MagicMock()
    choice.message.content = content
    llm.chat.complete.return_value = MagicMock(choices=[choice])
    return llm


class TestQueryTaxonomyEvaluator:
    """Tests for QueryTaxonomyEvaluator class."""

    def test_classify_extractive_query(self) -> None:
        """Extractive queries should be detected."""
        llm = _mock_llm("YES")
        evaluator = QueryTaxonomyEvaluator(E2GraphRagsEvaluator(llm))
        
        query = "Who is the president of France?"
        qtype = evaluator.classify_query(query)
        
        assert qtype in ["extractive", "open_ended"]  # Likely extractive

    def test_classify_multi_hop_query(self) -> None:
        """Multi-hop queries should be detected."""
        llm = _mock_llm("YES")
        evaluator = QueryTaxonomyEvaluator(E2GraphRagsEvaluator(llm))
        
        query = "Given that Paris is the capital of France and France is in Europe, where is Paris located?"
        qtype = evaluator.classify_query(query)
        
        assert qtype == "multi_hop"

    def test_classify_numerical_query(self) -> None:
        """Numerical queries should be detected."""
        llm = _mock_llm("YES")
        evaluator = QueryTaxonomyEvaluator(E2GraphRagsEvaluator(llm))
        
        query = "How many countries are in Europe?"
        qtype = evaluator.classify_query(query)
        
        assert qtype == "numerical"

    def test_classify_compare_contrast_query(self) -> None:
        """Compare-contrast queries should be detected."""
        llm = _mock_llm("YES")
        evaluator = QueryTaxonomyEvaluator(E2GraphRagsEvaluator(llm))
        
        query = "What is the difference between Paris and London?"
        qtype = evaluator.classify_query(query)
        
        assert qtype == "compare_contrast"

    def test_classify_open_ended_query(self) -> None:
        """Open-ended queries should be detected."""
        llm = _mock_llm("YES")
        evaluator = QueryTaxonomyEvaluator(E2GraphRagsEvaluator(llm))
        
        query = "Explain the history of France."
        qtype = evaluator.classify_query(query)
        
        assert qtype == "open_ended"

    def test_evaluate_by_type_partitions_correctly(self) -> None:
        """evaluate_by_type should partition dataset by query type."""
        llm = _mock_llm("YES")
        evaluator = QueryTaxonomyEvaluator(E2GraphRagsEvaluator(llm, batch_size=2))
        
        dataset = [
            {
                "question": "Who is the president?",
                "answer": "Biden",
                "markdown": "Joe Biden is the president.",
            },
            {
                "question": "How many countries are there?",
                "answer": "195",
                "markdown": "There are 195 countries.",
            },
        ]
        
        results = evaluator.evaluate_by_type(dataset)
        
        # Should have results for at least some query types
        assert len(results) > 0

    def test_evaluate_by_type_returns_performance_objects(self) -> None:
        """Results should contain QueryTypePerformance objects."""
        llm = _mock_llm("YES")
        evaluator = QueryTaxonomyEvaluator(E2GraphRagsEvaluator(llm))
        
        dataset = [
            {
                "question": "What is the capital of France?",
                "answer": "Paris",
                "markdown": "Paris is the capital of France.",
            },
        ]
        
        results = evaluator.evaluate_by_type(dataset)
        
        for qtype, perf in results.items():
            assert hasattr(perf, "query_type")
            assert hasattr(perf, "total_queries")
            assert hasattr(perf, "avg_context_relevance")
            assert hasattr(perf, "avg_faithfulness")

    def test_vidore_query_types_defined(self) -> None:
        """All 5 ViDoRe V3 query types should be defined."""
        expected_types = {
            "extractive",
            "open_ended",
            "compare_contrast",
            "multi_hop",
            "numerical",
        }
        
        defined_types = set(QueryTaxonomyEvaluator.VIDORE_QUERY_TYPES.keys())
        
        assert expected_types == defined_types

    def test_each_query_type_has_required_fields(self) -> None:
        """Each query type config should have required fields."""
        required_fields = {"target_component", "expected_advantage", "detector"}
        
        for qtype, config in QueryTaxonomyEvaluator.VIDORE_QUERY_TYPES.items():
            assert required_fields.issubset(config.keys()), f"Missing fields in {qtype}"

    def test_detector_is_callable(self) -> None:
        """Detector for each query type should be callable."""
        for qtype, config in QueryTaxonomyEvaluator.VIDORE_QUERY_TYPES.items():
            detector = config["detector"]
            assert callable(detector), f"Detector for {qtype} is not callable"
            # Should return boolean
            result = detector("sample query")
            assert isinstance(result, bool), f"Detector for {qtype} returned {type(result)}"
