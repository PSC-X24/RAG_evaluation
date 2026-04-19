#!/usr/bin/env python3
"""
Comprehensive test for Phase 1: Critical Data Loss Bugs

Tests:
1. Content capture is working (Rule #3)
2. Backward compatibility works for old JSON (Rule #2)
3. Key name consistency prevents silent 0.0 data loss (Rule #4)
"""

import json
from src.core.models.dataset import RagDatasetAnswer, RagDatasetAnswers, RagDataset, RagDatasetQuestion
from src.core.models.scores import Scores, ValidationScores
from src.core.models.question_answer import RagAnswer


def test_content_capture():
    """Test that content is captured alongside labels (Rule #3)."""
    print("=" * 70)
    print("Test 1: Content Capture (Rule #3)")
    print("=" * 70)
    
    # Create answer with content captured
    answer = RagDatasetAnswer(
        member_of_dataset="test",
        question_id="q1",
        answer="Test answer",
        retrieved_chunks=["1.2", "1.3"],
        retrieved_chunks_content=["chunk 1 content", "chunk 2 content"],
        relevant_chunks=["1.2"],
        k=2,
    )
    
    # Verify 1:1 alignment
    assert len(answer.retrieved_chunks) == len(answer.retrieved_chunks_content), \
        "[FAIL] Alignment broken!"
    assert answer.retrieved_chunks_content == ["chunk 1 content", "chunk 2 content"], \
        "[FAIL] Content not captured!"
    
    print("[PASS] Content captured in 1:1 alignment with labels")
    print(f"  - Labels: {answer.retrieved_chunks}")
    print(f"  - Content: {answer.retrieved_chunks_content}")


def test_backward_compatibility_without_content():
    """Test that old JSON without content field deserializes correctly (Rule #2)."""
    print("\n" + "=" * 70)
    print("Test 2: Backward Compatibility - Old JSON (Rule #2)")
    print("=" * 70)
    
    # Simulate old JSON (without retrieved_chunks_content field)
    old_json = {
        "member_of_dataset": "old_dataset",
        "question_id": "q1",
        "answer": "Test answer",
        "retrieved_chunks": ["1.1", "1.2"],
        "relevant_chunks": ["1.1"],
        "k": 2,
        "scores": None,
        # Note: retrieved_chunks_content is MISSING
    }
    
    try:
        answer = RagDatasetAnswer.from_json(old_json)
        assert answer.retrieved_chunks_content == [], \
            "[FAIL] Should default to empty list"
        print("[PASS] Old JSON deserializes without error")
        print(f"  - Retrieved chunks: {answer.retrieved_chunks}")
        print(f"  - Content field: {answer.retrieved_chunks_content} (defaulted to [])")
    except KeyError as e:
        raise AssertionError(f"[FAIL] KeyError on missing field: {e}")


def test_backward_compatibility_without_optional_fields():
    """Test that old JSON without optional fields deserializes correctly."""
    print("\n" + "=" * 70)
    print("Test 3: Backward Compatibility - Missing Optional Fields")
    print("=" * 70)
    
    # Simulate old JSON (missing optional fields)
    minimal_json = {
        "member_of_dataset": "minimal",
        "question_id": "q1",
        "answer": "Test",
        "retrieved_chunks": ["1.1"],
        # Missing: retrieved_chunks_content, relevant_chunks, k
    }
    
    try:
        answer = RagDatasetAnswer.from_json(minimal_json)
        assert answer.retrieved_chunks_content == []
        assert answer.relevant_chunks == []
        assert answer.k is None
        print("[PASS] Minimal JSON deserializes with defaults")
        print(f"  - retrieved_chunks_content: {answer.retrieved_chunks_content}")
        print(f"  - relevant_chunks: {answer.relevant_chunks}")
        print(f"  - k: {answer.k}")
    except KeyError as e:
        raise AssertionError(f"[FAIL] KeyError on missing field: {e}")


def test_round_trip_serialization():
    """Test that serialization and deserialization preserve all data."""
    print("\n" + "=" * 70)
    print("Test 4: Round-Trip Serialization")
    print("=" * 70)
    
    original = RagDatasetAnswer(
        member_of_dataset="test",
        question_id="q1",
        answer="Test answer",
        retrieved_chunks=["1.1", "1.2"],
        retrieved_chunks_content=["content 1", "content 2"],
        relevant_chunks=["1.1"],
        k=2,
    )
    
    # Serialize and deserialize
    json_dict = original.to_json()
    restored = RagDatasetAnswer.from_json(json_dict)
    
    # Verify all fields match
    assert restored.question_id == original.question_id
    assert restored.answer == original.answer
    assert restored.retrieved_chunks == original.retrieved_chunks
    assert restored.retrieved_chunks_content == original.retrieved_chunks_content
    assert restored.relevant_chunks == original.relevant_chunks
    assert restored.k == original.k
    
    print("[PASS] Round-trip serialization preserves all data")
    print(f"  - Original: {original.question_id}")
    print(f"  - Restored: {restored.question_id}")


def test_key_name_consistency():
    """Test that key names are consistent between write and read (Rule #4)."""
    print("\n" + "=" * 70)
    print("Test 5: Key Name Consistency (Rule #4)")
    print("=" * 70)
    
    answer = RagDatasetAnswer(
        member_of_dataset="test",
        question_id="q1",
        answer="Test answer",
        retrieved_chunks=["1.1"],
        retrieved_chunks_content=["content"],
        relevant_chunks=["1.1"],
        k=2,
    )
    
    # Serialize to JSON
    json_dict = answer.to_json()
    
    # Check that expected keys are present
    expected_keys = [
        "member_of_dataset",
        "question_id",
        "answer",
        "retrieved_chunks",
        "retrieved_chunks_content",
        "relevant_chunks",
        "k",
    ]
    
    missing_keys = [k for k in expected_keys if k not in json_dict]
    assert not missing_keys, f"[FAIL] Missing keys in JSON: {missing_keys}"
    
    # Verify deserializing the JSON produces the same object
    restored = RagDatasetAnswer.from_json(json_dict)
    assert restored.answer == answer.answer
    
    print("[PASS] Key names consistent between write and read")
    print(f"  - Keys in JSON: {list(json_dict.keys())}")


def test_raganswer_backward_compat():
    """Test RagAnswer backward compatibility."""
    print("\n" + "=" * 70)
    print("Test 6: RagAnswer Backward Compatibility")
    print("=" * 70)
    
    old_json = {
        "answer": "Test answer",
        "retrieved_chunks": ["1.1"],
        # Missing: k field (was added later)
    }
    
    try:
        answer = RagAnswer.from_json(old_json)
        assert answer.k is None
        print("[PASS] RagAnswer handles missing k field")
    except KeyError as e:
        raise AssertionError(f"[FAIL] KeyError: {e}")


def test_dataset_round_trip():
    """Test RagDatasetQuestion round-trip serialization."""
    print("\n" + "=" * 70)
    print("Test 7: RagDatasetQuestion Round-Trip")
    print("=" * 70)
    
    question = RagDatasetQuestion(
        member_of_dataset="test",
        question_id="q1",
        question="What is X?",
        answer="X is Y",
    )
    
    # Serialize and deserialize
    json_dict = question.to_json()
    restored = RagDatasetQuestion.from_json(json_dict)
    
    assert restored.question == question.question
    assert restored.answer == question.answer
    print("[PASS] RagDatasetQuestion round-trips correctly")


def test_dataset_answers_bulk():
    """Test RagDatasetAnswers preserves all answers."""
    print("\n" + "=" * 70)
    print("Test 8: RagDatasetAnswers Bulk Operations")
    print("=" * 70)
    
    dataset_answers = RagDatasetAnswers(
        member_of_dataset="test",
        answers={
            "q0": RagDatasetAnswer(
                member_of_dataset="test",
                question_id="q0",
                answer="Answer 0",
                retrieved_chunks=["1.0"],
                retrieved_chunks_content=["content 0"],
            ),
            "q1": RagDatasetAnswer(
                member_of_dataset="test",
                question_id="q1",
                answer="Answer 1",
                retrieved_chunks=["1.1", "1.2"],
                retrieved_chunks_content=["content 1", "content 2"],
            ),
            "q2": RagDatasetAnswer(
                member_of_dataset="test",
                question_id="q2",
                answer="Answer 2",
                retrieved_chunks=["1.2"],
            ),
        },
    )
    
    # Serialize and deserialize
    json_dict = dataset_answers.to_json()
    restored = RagDatasetAnswers.from_json(json_dict)
    
    assert len(restored.answers) == 3
    assert restored.answers["q0"].answer == "Answer 0"
    assert restored.answers["q1"].retrieved_chunks_content == ["content 1", "content 2"]
    
    print("[PASS] RagDatasetAnswers preserves all answers")
    print(f"  - Number of answers: {len(restored.answers)}")


def run_all_tests():
    """Run all Phase 1 tests."""
    tests = [
        test_content_capture,
        test_backward_compatibility_without_content,
        test_backward_compatibility_without_optional_fields,
        test_round_trip_serialization,
        test_key_name_consistency,
        test_raganswer_backward_compat,
        test_dataset_round_trip,
        test_dataset_answers_bulk,
    ]
    
    failed_tests = []
    for test in tests:
        try:
            test()
        except Exception as e:
            print(f"[EXCEPTION] in {test.__name__}: {e}")
            import traceback
            traceback.print_exc()
            failed_tests.append(test.__name__)
    
    # Summary
    print("\n" + "=" * 70)
    print("SUMMARY")
    print("=" * 70)
    total = len(tests)
    passed = total - len(failed_tests)
    print(f"Passed: {passed}/{total}")
    
    if not failed_tests:
        print("\n[SUCCESS] PHASE 1: All critical data loss bugs verified/fixed!")
    else:
        print(f"\n[FAIL] PHASE 1: {len(failed_tests)} test(s) failed: {failed_tests}")
    
    assert not failed_tests, f"Tests failed: {failed_tests}"


if __name__ == "__main__":
    run_all_tests()
#!/usr/bin/env python3
"""
Comprehensive test for Phase 1: Critical Data Loss Bugs

Tests:
1. Content capture is working (Rule #3)
2. Backward compatibility works for old JSON (Rule #2)
3. Key name consistency prevents silent 0.0 data loss (Rule #4)
"""

import json
from src.core.models.dataset import RagDatasetAnswer, RagDatasetAnswers, RagDataset, RagDatasetQuestion
from src.core.models.scores import Scores, ValidationScores
from src.core.models.question_answer import RagAnswer


def test_content_capture():
    """Test that content is captured alongside labels (Rule #3)."""
    print("=" * 70)
    print("Test 1: Content Capture (Rule #3)")
    print("=" * 70)
    
    # Create answer with content captured
    answer = RagDatasetAnswer(
        member_of_dataset="test",
        question_id="q1",
        answer="Test answer",
        retrieved_chunks=["1.2", "1.3"],
        retrieved_chunks_content=["chunk 1 content", "chunk 2 content"],
        relevant_chunks=["1.2"],
        k=2,
    )
    
    # Verify 1:1 alignment
    assert len(answer.retrieved_chunks) == len(answer.retrieved_chunks_content), \
        "❌ FAIL: Alignment broken!"
    assert answer.retrieved_chunks_content == ["chunk 1 content", "chunk 2 content"], \
        "❌ FAIL: Content not captured!"
    
    print("✓ PASS: Content captured in 1:1 alignment with labels")
    print(f"  - Labels: {answer.retrieved_chunks}")
    print(f"  - Content: {answer.retrieved_chunks_content}")


def test_backward_compatibility_without_content():
    """Test that old JSON without content field deserializes correctly (Rule #2)."""
    print("\n" + "=" * 70)
    print("Test 2: Backward Compatibility - Old JSON (Rule #2)")
    print("=" * 70)
    
    # Simulate old JSON (without retrieved_chunks_content field)
    old_json = {
        "member_of_dataset": "old_dataset",
        "question_id": "q1",
        "answer": "Test answer",
        "retrieved_chunks": ["1.1", "1.2"],
        "relevant_chunks": ["1.1"],
        "k": 2,
        "scores": None,
        # Note: retrieved_chunks_content is MISSING
    }
    
    try:
        answer = RagDatasetAnswer.from_json(old_json)
        assert answer.retrieved_chunks_content == [], \
            "❌ FAIL: Should default to empty list"
        print("✓ PASS: Old JSON deserializes without error")
        print(f"  - Retrieved chunks: {answer.retrieved_chunks}")
        print(f"  - Content field: {answer.retrieved_chunks_content} (defaulted to [])")
    except KeyError as e:
        raise AssertionError(f"❌ FAIL: KeyError on missing field: {e}")


def test_backward_compatibility_without_optional_fields():
    """Test that old JSON without optional fields deserializes correctly."""
    print("\n" + "=" * 70)
    print("Test 3: Backward Compatibility - Missing Optional Fields")
    print("=" * 70)
    
    # Simulate old JSON (missing optional fields)
    minimal_json = {
        "member_of_dataset": "minimal",
        "question_id": "q1",
        "answer": "Test",
        "retrieved_chunks": ["1.1"],
        # Missing: retrieved_chunks_content, relevant_chunks, k
    }
    
    try:
        answer = RagDatasetAnswer.from_json(minimal_json)
        assert answer.retrieved_chunks_content == []
        assert answer.relevant_chunks == []
        assert answer.k is None
        print("✓ PASS: Minimal JSON deserializes with defaults")
        print(f"  - retrieved_chunks_content: {answer.retrieved_chunks_content}")
        print(f"  - relevant_chunks: {answer.relevant_chunks}")
        print(f"  - k: {answer.k}")
    except KeyError as e:
        raise AssertionError(f"❌ FAIL: KeyError on missing field: {e}")


def test_round_trip_serialization():
    """Test that round-trip serialization preserves data."""
    print("\n" + "=" * 70)
    print("Test 4: Round-Trip Serialization")
    print("=" * 70)
    
    # Create answer
    original = RagDatasetAnswer(
        member_of_dataset="test",
        question_id="q1",
        answer="Test answer",
        retrieved_chunks=["1.2", "1.3"],
        retrieved_chunks_content=["content1", "content2"],
        relevant_chunks=["1.2"],
        k=2,
        scores=Scores(precision=0.5, recall=1.0, f1=0.667),
    )
    
    # Serialize to JSON
    json_data = original.to_json()
    
    # Deserialize back
    restored = RagDatasetAnswer.from_json(json_data)
    
    # Verify all fields match
    assert restored.question_id == original.question_id
    assert restored.answer == original.answer
    assert restored.retrieved_chunks == original.retrieved_chunks
    assert restored.retrieved_chunks_content == original.retrieved_chunks_content
    assert restored.relevant_chunks == original.relevant_chunks
    assert restored.k == original.k
    
    print("✓ PASS: Round-trip serialization preserves all data")
    print(f"  - Original: {original.question_id}")
    print(f"  - Restored: {restored.question_id}")


def test_key_name_consistency():
    """Test that key names are consistent between storage and access."""
    print("\n" + "=" * 70)
    print("Test 5: Key Name Consistency (Rule #4)")
    print("=" * 70)
    
    # Create answer
    answer = RagDatasetAnswer(
        member_of_dataset="test",
        question_id="q1",
        answer="Test",
        retrieved_chunks=["1.2"],
        retrieved_chunks_content=["content"],
        relevant_chunks=["1.2"],
        k=1,
    )
    
    # Serialize
    json_dict = answer.to_json()
    
    # Check all expected keys are present
    expected_keys = [
        "member_of_dataset",
        "question_id", 
        "answer",
        "retrieved_chunks",
        "retrieved_chunks_content",
        "relevant_chunks",
        "k",
        "scores",
    ]
    
    missing_keys = [k for k in expected_keys if k not in json_dict]
    assert not missing_keys, f"❌ FAIL: Missing keys in JSON: {missing_keys}"
    
    # Verify deserializing the JSON produces the same object
    restored = RagDatasetAnswer.from_json(json_dict)
    assert restored.answer == answer.answer
    
    print("✓ PASS: Key names consistent between write and read")
    print(f"  - Keys in JSON: {list(json_dict.keys())}")


def test_raganswer_backward_compat():
    """Test backward compatibility for parent RagAnswer class."""
    print("\n" + "=" * 70)
    print("Test 6: RagAnswer Backward Compatibility")
    print("=" * 70)
    
    # Old JSON without k field
    old_json = {
        "answer": "Test",
        "retrieved_chunks": ["1.1"],
        # Missing: k
    }
    
    try:
        answer = RagAnswer.from_json(old_json)
        assert answer.k is None
        print("✓ PASS: RagAnswer handles missing k field")
    except KeyError as e:
        raise AssertionError(f"❌ FAIL: KeyError: {e}")


def test_dataset_round_trip():
    """Test that RagDataset with questions round-trips correctly."""
    print("\n" + "=" * 70)
    print("Test 7: RagDataset Round-Trip")
    print("=" * 70)
    
    # Create a minimal question
    question = RagDatasetQuestion(
        member_of_dataset="test",
        id="q1",
        context="Test context",
        question="What is this?",
        answer="A test",
        relevant_chunks=["1.1"],
        validation_scores=ValidationScores(
            overall_quality=8,
            question_clarity=9,
            chunk_relevance=8,
            answer_accuracy=8,
            rationale="Good",
            reviewed_by_human=False,
        ),
    )
    
    # Serialize and deserialize
    json_dict = question.to_json()
    restored = RagDatasetQuestion.from_json(json_dict)
    
    assert restored.question == question.question
    assert restored.answer == question.answer
    print("✓ PASS: RagDatasetQuestion round-trips correctly")


def test_dataset_answers_bulk():
    """Test RagDatasetAnswers with multiple answers."""
    print("\n" + "=" * 70)
    print("Test 8: RagDatasetAnswers Bulk Operations")
    print("=" * 70)
    
    # Create multiple answers
    answers_dict = {}
    for i in range(3):
        answer = RagDatasetAnswer(
            member_of_dataset="test",
            question_id=f"q{i}",
            answer=f"Answer {i}",
            retrieved_chunks=[f"1.{i}", f"1.{i+1}"],
            retrieved_chunks_content=[f"content {i}", f"content {i+1}"],
            relevant_chunks=[f"1.{i}"],
            k=2,
        )
        answers_dict[f"q{i}"] = answer
    
    dataset_answers = RagDatasetAnswers(
        dataset_name="test",
        timestamp="2024-01-01T00:00:00",
        answers=answers_dict,
    )
    
    # Serialize and deserialize
    json_dict = dataset_answers.to_json()
    restored = RagDatasetAnswers.from_json(json_dict)
    
    assert len(restored.answers) == 3
    assert restored.answers["q0"].answer == "Answer 0"
    assert restored.answers["q1"].retrieved_chunks_content == ["content 1", "content 2"]
    
    print("✓ PASS: RagDatasetAnswers preserves all answers")
    print(f"  - Number of answers: {len(restored.answers)}")


def run_all_tests():
    """Run all Phase 1 verification tests."""
    print("\n" + "🔍 PHASE 1: CRITICAL DATA LOSS BUGS - VERIFICATION TESTS")
    print("=" * 70 + "\n")
    
    tests = [
        test_content_capture,
        test_backward_compatibility_without_content,
        test_backward_compatibility_without_optional_fields,
        test_round_trip_serialization,
        test_key_name_consistency,
        test_raganswer_backward_compat,
        test_dataset_round_trip,
        test_dataset_answers_bulk,
    ]
    
    failed_tests = []
    for test in tests:
        try:
            test()
        except Exception as e:
            print(f"❌ EXCEPTION in {test.__name__}: {e}")
            import traceback
            traceback.print_exc()
            failed_tests.append(test.__name__)
    
    # Summary
    print("\n" + "=" * 70)
    print("SUMMARY")
    print("=" * 70)
    total = len(tests)
    passed = total - len(failed_tests)
    print(f"Passed: {passed}/{total}")
    
    if not failed_tests:
        print("\n✓ PHASE 1 SUCCESS: All critical data loss bugs verified/fixed!")
    else:
        print(f"\n❌ PHASE 1 NEEDS WORK: {len(failed_tests)} test(s) failed: {failed_tests}")
    
    assert not failed_tests, f"Tests failed: {failed_tests}"


if __name__ == "__main__":
    success = run_all_tests()
    exit(0 if success else 1)
