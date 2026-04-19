#!/usr/bin/env python3
"""Quick integration test to verify content capture works correctly."""

from src.core.models.dataset import RagDatasetAnswer
from src.core.models.scores import Scores

def test_retrieved_chunks_content_field_exists():
    """Test that RagDatasetAnswer has the new content field."""
    answer = RagDatasetAnswer(
        member_of_dataset="test_dataset",
        question_id="q1",
        answer="Test answer",
        retrieved_chunks=["1.1", "1.2"],
        retrieved_chunks_content=["chunk 1 content", "chunk 2 content"],
        relevant_chunks=["1.1"],
        k=2,
        scores=None,
    )
    
    assert answer.retrieved_chunks_content == ["chunk 1 content", "chunk 2 content"]
    print("✓ Test 1: Field exists and stores content correctly")


def test_backward_compatibility_old_json():
    """Test that old JSON without content field still deserializes."""
    old_json = {
        "member_of_dataset": "old_dataset",
        "question_id": "q1",
        "answer": "Test answer",
        "retrieved_chunks": ["1.1", "1.2"],
        "relevant_chunks": ["1.1"],
        "k": 2,
        "scores": None,
    }
    
    answer = RagDatasetAnswer.from_json(old_json)
    assert answer.retrieved_chunks_content == []  # Should default to empty list
    assert answer.retrieved_chunks == ["1.1", "1.2"]
    print("✓ Test 2: Backward compatibility - old JSON deserializes with empty content")


def test_new_json_serialization():
    """Test that new JSON includes content field."""
    answer = RagDatasetAnswer(
        member_of_dataset="test_dataset",
        question_id="q1",
        answer="Test answer",
        retrieved_chunks=["1.1"],
        retrieved_chunks_content=["chunk content"],
        relevant_chunks=["1.1"],
        k=1,
        scores=None,
    )
    
    json_data = answer.to_json()
    assert "retrieved_chunks_content" in json_data
    assert json_data["retrieved_chunks_content"] == ["chunk content"]
    print("✓ Test 3: New JSON serialization includes content field")


def test_roundtrip_json():
    """Test that JSON roundtrip preserves content."""
    original = RagDatasetAnswer(
        member_of_dataset="test_dataset",
        question_id="q1",
        answer="Test answer",
        retrieved_chunks=["1.1", "1.2"],
        retrieved_chunks_content=["content 1", "content 2"],
        relevant_chunks=["1.1"],
        k=2,
        scores=None,
    )
    
    json_data = original.to_json()
    restored = RagDatasetAnswer.from_json(json_data)
    
    assert restored.retrieved_chunks_content == ["content 1", "content 2"]
    assert restored.retrieved_chunks == ["1.1", "1.2"]
    print("✓ Test 4: JSON roundtrip preserves content correctly")


def test_1_to_1_alignment():
    """Test that chunks and content are 1:1 aligned (as per our implementation)."""
    answer = RagDatasetAnswer(
        member_of_dataset="test_dataset",
        question_id="q1",
        answer="Test answer",
        retrieved_chunks=["1.1", "1.2", "1.3"],
        retrieved_chunks_content=["content 1", "content 2", "content 3"],
        relevant_chunks=["1.1"],
        k=3,
        scores=None,
    )
    
    # Verify 1:1 alignment
    assert len(answer.retrieved_chunks) == len(answer.retrieved_chunks_content)
    assert len(answer.retrieved_chunks) == 3
    print("✓ Test 5: 1:1 alignment between labels and content verified")


if __name__ == "__main__":
    test_retrieved_chunks_content_field_exists()
    test_backward_compatibility_old_json()
    test_new_json_serialization()
    test_roundtrip_json()
    test_1_to_1_alignment()
    print("\n✅ All integration tests passed!")
