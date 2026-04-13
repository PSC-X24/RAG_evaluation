"""Test to identify bugs in the API-level parallel batching implementation."""

import pytest
from unittest.mock import MagicMock, patch
from src.evaluation.llm_as_judge import binary_score_batch, per_chunk_hit_score_batch
from pathlib import Path


def test_binary_score_batch_index_tracking():
    """Verify that results maintain input order despite async execution."""
    # Mock LLM client that returns different scores
    llm_client = MagicMock()
    
    # Create responses that will be returned in sequence
    # But due to async, they may complete out of order
    responses = []
    for i in range(5):
        resp = MagicMock()
        resp.choices[0].message.content = "YES" if i % 2 == 0 else "NO"
        responses.append(resp)
    
    llm_client.chat.complete.side_effect = responses
    
    queries = ["Q1", "Q2", "Q3", "Q4", "Q5"]
    answers = ["A1", "A2", "A3", "A4", "A5"]
    chunks_list = [["C1"], ["C2"], ["C3"], ["C4"], ["C5"]]
    
    # Get a dummy prompt path
    prompt_path = Path(__file__).parent.parent / "src" / "evaluation" / "prompt" / "en.json"
    
    result = binary_score_batch(
        queries, answers, chunks_list, llm_client,
        batch_size=2,
        model="mistral-medium",
        prompt_path=prompt_path
    )
    
    # Verify length
    assert len(result) == 5, f"Expected 5 results, got {len(result)}"
    
    # Verify order (first should be YES=1.0, second should be NO=0.0, etc)
    expected = [1.0, 0.0, 1.0, 0.0, 1.0]
    for i, (got, exp) in enumerate(zip(result, expected)):
        assert got == exp, f"At index {i}: expected {exp}, got {got}"
    
    print("✓ Index tracking test PASSED")


def test_per_chunk_hit_score_batch_order():
    """Verify per_chunk_hit_score_batch maintains order with async execution."""
    llm_client = MagicMock()
    
    # Create responses with numbered format
    responses = []
    for i in range(3):
        resp = MagicMock()
        # Return numbered YES/NO responses
        resp.choices[0].message.content = f"1: YES\n2: NO\n3: YES" if i == 0 else f"1: NO\n2: YES\n3: NO" if i == 1 else f"1: YES\n2: YES\n3: YES"
        responses.append(resp)
    
    llm_client.chat.complete.side_effect = responses
    
    queries = ["Q1", "Q2", "Q3"]
    answers = ["A1", "A2", "A3"]
    chunks_list = [["C1", "C2", "C3"], ["C1", "C2", "C3"], ["C1", "C2", "C3"]]
    
    prompt_path = Path(__file__).parent.parent / "src" / "evaluation" / "prompt" / "en.json"
    
    result = per_chunk_hit_score_batch(
        queries, answers, chunks_list, llm_client,
        batch_size=2,
        model="mistral-medium",
        prompt_path=prompt_path
    )
    
    assert len(result) == 3, f"Expected 3 results, got {len(result)}"
    
    # First should be 2/3 (YES, NO, YES = 2 YES out of 3)
    # Second should be 1/3 (NO, YES, NO = 1 YES out of 3)
    # Third should be 3/3 (YES, YES, YES = 3 YES out of 3)
    expected = [2/3, 1/3, 1.0]
    for i, (got, exp) in enumerate(zip(result, expected)):
        assert abs(got - exp) < 0.01, f"At index {i}: expected {exp}, got {got}"
    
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
        queries, answers, chunks_list, llm_client,
        batch_size=5,  # 5 concurrent calls
        model="mistral-medium",
        prompt_path=prompt_path
    )
    
    # All should be 1.0 (YES)
    assert len(result) == 10
    assert all(s == 1.0 for s in result), f"Expected all 1.0, got {result}"
    
    print("✓ Concurrent execution safety test PASSED")


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
