"""Tests for E2GraphRagsEvaluator batch evaluation."""

from __future__ import annotations

import asyncio
import os
from unittest.mock import MagicMock, patch

import pytest
from dotenv import load_dotenv

from src.core.models import TextChunk
from src.evaluation.dataset_mappers import map_hotpotqa, map_vidore_v3
from src.evaluation.e2graph_ragas_evaluator import E2GraphRagsEvaluator

load_dotenv()


def _mock_llm(content: str | None) -> MagicMock:
    """Create mock LLM with specified response content."""
    llm = MagicMock()
    choice = MagicMock()
    choice.message.content = content
    llm.chat.complete.return_value = MagicMock(choices=[choice])
    return llm


class TestE2GraphRagsEvaluator:
    """Tests for E2GraphRagsEvaluator class."""

    def test_evaluate_single_answer(self) -> None:
        """Test evaluation of single query-answer-context."""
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
        assert result["context_relevance"] == 1.0  # mock LLM returns "YES" → 1.0
        assert result["answer_correctness"] == 1.0  # mock LLM returns "YES" → 1.0

    def test_evaluate_batch_maintains_order(self) -> None:
        """Batch evaluation should return results in same order as inputs."""
        llm = _mock_llm("YES")
        evaluator = E2GraphRagsEvaluator(llm, batch_size=2, model="mistral-medium")

        queries = ["Q1?", "Q2?", "Q3?"]
        answers = ["A1", "A2", "A3"]
        chunks_list = [
            [TextChunk(content="Context1")],
            [TextChunk(content="Context2")],
            [TextChunk(content="Context3")],
        ]

        results = evaluator.evaluate_batch(queries, answers, chunks_list, expected_answers=answers)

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

    def test_evaluate_ragas_dataset_vidore_v3(self) -> None:
        """Should evaluate full ViDoRe V3 dataset."""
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

    def test_batch_with_expected_answers(self) -> None:
        """Batch should include answer_correctness when expected_answers provided."""
        llm = _mock_llm("YES")
        evaluator = E2GraphRagsEvaluator(llm)

        results = evaluator.evaluate_batch(
            queries=["Q1"],
            answers=["A1"],
            contexts_list=[[TextChunk(content="C1")]],
            expected_answers=["A1"],
        )

        assert results[0]["answer_correctness"] == 1.0

    def test_faithfulness_likert_normalization(self) -> None:
        """Faithfulness score of 4 on Likert 1-5 should normalize to 0.75."""
        llm = _mock_llm("The answer is well-supported. Rating: 4")
        evaluator = E2GraphRagsEvaluator(llm, batch_size=1)

        result = evaluator.evaluate_answer(
            query="What is the capital of France?",
            answer="Paris",
            context=[TextChunk(content="Paris is the capital of France.")],
        )

        assert result["faithfulness"] == pytest.approx(0.75)

    def test_faithfulness_no_likert_digit_returns_nan(self) -> None:
        """LLM returning no Likert digit should produce nan (unscoreable, not 0.0)."""
        import math

        llm = _mock_llm("YES")  # no digit 1-5 → _parse_likert_score returns nan
        evaluator = E2GraphRagsEvaluator(llm, batch_size=1)

        result = evaluator.evaluate_answer(
            query="Q?",
            answer="A",
            context=[TextChunk(content="Context.")],
        )

        assert math.isnan(result["faithfulness"])

    def test_max_calls_per_second_accepted(self) -> None:
        """E2GraphRagsEvaluator should accept max_calls_per_second without error."""
        llm = _mock_llm("YES")
        evaluator = E2GraphRagsEvaluator(llm, batch_size=1, max_calls_per_second=2.0)
        assert evaluator._relevance_limiter.max_calls_per_second == 2.0
        assert evaluator._faithfulness_limiter.max_calls_per_second == 2.0
        assert evaluator._correctness_limiter.max_calls_per_second == 2.0

    def test_max_calls_per_second_invalid_raises(self) -> None:
        """Non-positive max_calls_per_second should raise ValueError."""
        llm = _mock_llm("YES")
        with pytest.raises(ValueError, match="max_calls_per_second"):
            E2GraphRagsEvaluator(llm, max_calls_per_second=0.0)

    def test_context_relevance_exception_returns_nan(self) -> None:
        """LLM exception during ctx_relevance scoring should produce nan."""
        import math

        llm = MagicMock()
        llm.chat.complete.side_effect = RuntimeError("503 Service Unavailable")
        evaluator = E2GraphRagsEvaluator(llm, batch_size=1)

        result = evaluator.evaluate_answer(
            query="Q?", answer="A", context=[TextChunk(content="C.")]
        )

        assert math.isnan(result["context_relevance"])

    def test_faithfulness_exception_returns_nan(self) -> None:
        """LLM exception during faithfulness scoring should produce nan."""
        import math

        llm = MagicMock()
        llm.chat.complete.side_effect = RuntimeError("503 Service Unavailable")
        evaluator = E2GraphRagsEvaluator(llm, batch_size=1)

        result = evaluator.evaluate_answer(
            query="Q?", answer="A", context=[TextChunk(content="C.")]
        )

        assert math.isnan(result["faithfulness"])

    def test_faithfulness_last_digit_not_first(self) -> None:
        """Faithfulness regex should use the LAST 1-5 digit, not the first incidental one."""
        # Response mentions "2 context chunks" early but scores at end as 4
        llm = _mock_llm("Based on 2 context chunks, the answer is well-supported. Rating: 4")
        evaluator = E2GraphRagsEvaluator(llm, batch_size=1)

        result = evaluator.evaluate_answer(
            query="Q?",
            answer="A",
            context=[TextChunk(content="Context.")],
        )

        assert result["faithfulness"] == pytest.approx(0.75)  # (4-1)/4 = 0.75, not (2-1)/4 = 0.25


# Tests for async RAGAS batch evaluation are skipped (implementation details tested via synchronous evaluate_batch)


_has_azure_llm = bool(os.getenv("AZURE_MISTRALAI_API_ENDPOINT") and os.getenv("AZURE_MISTRALAI_API_KEY"))


@pytest.mark.skipif(not _has_azure_llm, reason="Azure Mistral credentials not set")
def test_e2graph_azure_smoke() -> None:
    """Real Azure API smoke test — verifies evaluator fires all three metrics end-to-end."""
    from src.components.inference.llm_client import get_llm_client

    with patch.dict(os.environ, {"LLM_PROVIDER": "azure"}, clear=False):
        llm = get_llm_client()

    model = os.getenv("AZURE_MISTRALAI_MODEL") or "mistral-medium"
    evaluator = E2GraphRagsEvaluator(llm, batch_size=1, model=model, max_calls_per_second=0.7)

    result = evaluator.evaluate_answer(
        query="What is the capital of France?",
        answer="Paris",
        context=[TextChunk(content="Paris is the capital of France and a major European city.")],
        expected_answer="Paris",
    )

    assert set(result.keys()) == {"context_relevance", "faithfulness", "answer_correctness"}
    for key, val in result.items():
        assert isinstance(val, float), f"{key} must be float, got {type(val)}"
        assert 0.0 <= val <= 1.0, f"{key}={val} out of [0, 1]"


# ---------------------------------------------------------------------------
# Notebook-condition tests: evaluate_batch called from a running event loop
# (simulates a Jupyter cell — _run_coroutine must use ThreadPoolExecutor path)
# ---------------------------------------------------------------------------


def test_notebook_condition_mock_llm() -> None:
    """evaluate_batch from a running event loop (Jupyter path) must complete without error."""
    llm = _mock_llm("YES")
    evaluator = E2GraphRagsEvaluator(llm, batch_size=2)

    queries = ["Q1?", "Q2?", "Q3?"]
    answers = ["A1", "A2", "A3"]
    chunks = [[TextChunk(content=f"C{i}")] for i in range(3)]
    expected = ["A1", "A2", "A3"]

    async def _in_running_loop():
        # asyncio.get_running_loop() succeeds here → _run_coroutine uses ThreadPoolExecutor
        return evaluator.evaluate_batch(queries, answers, chunks, expected_answers=expected)

    results = asyncio.run(_in_running_loop())

    assert len(results) == 3
    for r in results:
        assert set(r.keys()) == {"context_relevance", "faithfulness", "answer_correctness"}
        assert r["context_relevance"] == 1.0
        assert r["answer_correctness"] == 1.0


def test_notebook_condition_none_answers() -> None:
    """None answers in a running-loop call must produce NaN rows, not exceptions."""
    llm = _mock_llm("YES")
    evaluator = E2GraphRagsEvaluator(llm, batch_size=2)

    queries = ["Q1?", "Q2?"]
    answers = [None, "A2"]
    chunks = [[TextChunk(content="C1")], [TextChunk(content="C2")]]

    async def _in_running_loop():
        return evaluator.evaluate_batch(queries, answers, chunks)

    results = asyncio.run(_in_running_loop())

    import math
    assert len(results) == 2
    assert math.isnan(results[0]["context_relevance"])
    assert results[1]["context_relevance"] == 1.0


@pytest.mark.skipif(not _has_azure_llm, reason="Azure Mistral credentials not set")
def test_e2graph_azure_notebook_condition() -> None:
    """Real Azure smoke test called from a running event loop (true notebook condition)."""
    from src.components.inference.llm_client import get_llm_client

    with patch.dict(os.environ, {"LLM_PROVIDER": "azure"}, clear=False):
        llm = get_llm_client()

    model = os.getenv("AZURE_MISTRALAI_MODEL") or "mistral-medium"
    evaluator = E2GraphRagsEvaluator(llm, batch_size=1, model=model, max_calls_per_second=0.7)

    async def _in_running_loop():
        return evaluator.evaluate_batch(
            queries=["What is the capital of France?"],
            answers=["Paris"],
            contexts_list=[[TextChunk(content="Paris is the capital of France and a major European city.")]],
            expected_answers=["Paris"],
        )

    results = asyncio.run(_in_running_loop())

    assert len(results) == 1
    result = results[0]
    assert set(result.keys()) == {"context_relevance", "faithfulness", "answer_correctness"}
    for key, val in result.items():
        assert isinstance(val, float), f"{key} must be float, got {type(val)}"
        assert 0.0 <= val <= 1.0, f"{key}={val} out of [0, 1]"
