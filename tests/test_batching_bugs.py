"""Test to identify bugs in the API-level parallel batching implementation."""

import threading
import time
from pathlib import Path
from unittest.mock import MagicMock

import pytest

from src.evaluation.llm_as_judge import binary_score_batch, per_chunk_hit_score_batch
from src.utils.inference import RateLimiter


def test_binary_score_batch_index_tracking():
    """Verify that results maintain input order despite async execution.

    Uses a side_effect function keyed on the query text embedded in the prompt
    messages, so the mock returns a deterministic answer regardless of the order
    in which threads call complete().  Odd-numbered queries (Q2, Q4) get "NO",
    even-numbered queries (Q1, Q3, Q5) get "YES".
    """
    llm_client = MagicMock()

    # Map query marker → YES/NO so the result is independent of call order.
    # The query text is forwarded unchanged into the messages list by binary_score,
    # so we can inspect the keyword argument 'messages' to identify which item
    # is being scored.
    _query_to_answer = {"Q1": "YES", "Q2": "NO", "Q3": "YES", "Q4": "NO", "Q5": "YES"}

    def _complete_side_effect(**kwargs):
        messages = kwargs.get("messages", [])
        # Find the user message that contains the query marker
        answer_text = "YES"  # safe default
        for msg in messages:
            content = (
                msg.content if hasattr(msg, "content") else (msg.get("content", "") if isinstance(msg, dict) else "")
            )
            for marker, ans in _query_to_answer.items():
                if marker in content:
                    answer_text = ans
                    break
        resp = MagicMock()
        resp.choices[0].message.content = answer_text
        return resp

    llm_client.chat.complete.side_effect = _complete_side_effect

    queries = ["Q1", "Q2", "Q3", "Q4", "Q5"]
    answers = ["A1", "A2", "A3", "A4", "A5"]
    chunks_list = [["C1"], ["C2"], ["C3"], ["C4"], ["C5"]]

    prompt_path = Path(__file__).parent.parent / "src" / "evaluation" / "prompt" / "en.json"

    result = binary_score_batch(
        queries, answers, chunks_list, llm_client, batch_size=2, model="mistral-medium", prompt_path=prompt_path
    )

    # Verify length
    assert len(result) == 5, f"Expected 5 results, got {len(result)}"

    # Verify all values are floats
    assert all(isinstance(s, float) for s in result), f"Expected all floats, got {result}"

    # Verify correct values in input order (Q1→YES=1.0, Q2→NO=0.0, …)
    expected = [1.0, 0.0, 1.0, 0.0, 1.0]
    for i, (got, exp) in enumerate(zip(result, expected)):
        assert got == exp, f"At index {i}: expected {exp}, got {got}"

    print("✓ Index tracking test PASSED")


def test_per_chunk_hit_score_batch_order():
    """Verify per_chunk_hit_score_batch maintains order with async execution.

    Uses a side_effect function keyed on query text so the mock returns the
    same per-chunk response regardless of which order threads call complete().
    Q1 → 2/3 YES, Q2 → 1/3 YES, Q3 → 3/3 YES.
    """
    llm_client = MagicMock()

    # Map query marker → numbered YES/NO string (3 chunks each)
    _query_to_response = {
        "Q1": "1: YES\n2: NO\n3: YES",  # 2/3
        "Q2": "1: NO\n2: YES\n3: NO",  # 1/3
        "Q3": "1: YES\n2: YES\n3: YES",  # 3/3
    }

    def _complete_side_effect(**kwargs):
        messages = kwargs.get("messages", [])
        response_text = "1: YES\n2: YES\n3: YES"  # safe default
        for msg in messages:
            content = (
                msg.content if hasattr(msg, "content") else (msg.get("content", "") if isinstance(msg, dict) else "")
            )
            for marker, resp_text in _query_to_response.items():
                if marker in content:
                    response_text = resp_text
                    break
        resp = MagicMock()
        resp.choices[0].message.content = response_text
        return resp

    llm_client.chat.complete.side_effect = _complete_side_effect

    queries = ["Q1", "Q2", "Q3"]
    answers = ["A1", "A2", "A3"]
    chunks_list = [["C1", "C2", "C3"], ["C1", "C2", "C3"], ["C1", "C2", "C3"]]

    prompt_path = Path(__file__).parent.parent / "src" / "evaluation" / "prompt" / "en.json"

    result = per_chunk_hit_score_batch(
        queries, answers, chunks_list, llm_client, batch_size=2, model="mistral-medium", prompt_path=prompt_path
    )

    assert len(result) == 3, f"Expected 3 results, got {len(result)}"

    # Verify all values are floats
    assert all(isinstance(s, float) for s in result), f"Expected all floats, got {result}"

    # Q1 → 2/3, Q2 → 1/3, Q3 → 3/3 — verified in input order
    expected = [2 / 3, 1 / 3, 1.0]
    for i, (got, exp) in enumerate(zip(result, expected)):
        assert abs(got - exp) < 0.01, f"At index {i}: expected {exp:.4f}, got {got:.4f}"

    print("✓ Per-chunk order test PASSED")


def test_concurrent_execution_safety():
    """Test that concurrent execution doesn't cause index conflicts."""
    llm_client = MagicMock()

    # Simulate responses that complete in random order
    responses = []
    for i in range(10):
        resp = MagicMock()
        resp.choices[0].message.content = "YES"
        responses.append(resp)

    llm_client.chat.complete.side_effect = responses

    queries = [f"Q{i}" for i in range(10)]
    answers = [f"A{i}" for i in range(10)]
    chunks_list = [[f"C{i}"] for i in range(10)]

    prompt_path = Path(__file__).parent.parent / "src" / "evaluation" / "prompt" / "en.json"

    result = binary_score_batch(
        queries,
        answers,
        chunks_list,
        llm_client,
        batch_size=5,  # 5 concurrent calls
        model="mistral-medium",
        prompt_path=prompt_path,
    )

    # All should be 1.0 (YES)
    assert len(result) == 10
    assert all(s == 1.0 for s in result), f"Expected all 1.0, got {result}"

    print("✓ Concurrent execution safety test PASSED")


class _RateLimitedMockLLM:
    """Mock LLM that raises 429-like errors when too many requests run concurrently."""

    def __init__(self, max_in_flight: int = 3, latency_s: float = 0.02) -> None:
        self.max_in_flight = max_in_flight
        self.latency_s = latency_s
        self._lock = threading.Lock()
        self._in_flight = 0

        class _Chat:
            def __init__(self, outer):
                self.outer = outer

            def complete(self, **kwargs):
                _ = kwargs
                with self.outer._lock:
                    self.outer._in_flight += 1
                    current = self.outer._in_flight
                try:
                    if current > self.outer.max_in_flight:
                        raise RuntimeError(
                            "Azure chat completion failed after 3 attempts: 429 Client Error: Too Many Requests"
                        )
                    time.sleep(self.outer.latency_s)
                    resp = MagicMock()
                    resp.choices[0].message.content = "1: YES"
                    return resp
                finally:
                    with self.outer._lock:
                        self.outer._in_flight -= 1

        self.chat = _Chat(self)


def test_per_chunk_hit_score_batch_respects_concurrency_limit():
    """batch_size should not exceed the API's concurrency limit to avoid 429s.

    With batch_size == max_in_flight, no burst occurs and all scores succeed.
    Using batch_size > max_in_flight would exhaust retries and produce 0.0 defaults.
    """
    llm_client = _RateLimitedMockLLM(max_in_flight=3, latency_s=0.02)
    queries = [f"Q{i}" for i in range(12)]
    answers = [f"A{i}" for i in range(12)]
    chunks_list = [["chunk"]] * 12

    limiter = RateLimiter(max_calls_per_second=10.0)
    result = per_chunk_hit_score_batch(
        queries,
        answers,
        chunks_list,
        llm_client,
        batch_size=3,  # matches mock's max_in_flight — no burst
        model="mistral-medium",
        rate_limiter=limiter,
    )

    assert len(result) == 12
    assert all(score == 1.0 for score in result), f"Expected all 1.0 scores, got {result}"


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
