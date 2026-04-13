"""Test to expose bugs in batching implementation."""

from unittest.mock import patch

from src.components.augmentation.reference_resolver import ReferenceResolver


def test_batching_actually_happens():
    """BUG CHECK: Does batching ACTUALLY combine chunks or just fake it?"""
    resolver = ReferenceResolver()

    # Simple case: 5 chunks, should batch_size=5 mean 1 LLM call?
    texts = [f"He is person {i}." for i in range(5)]

    with patch.object(resolver, "_call_llm_with_prompt") as mock_llm:
        # Provide correct batch response
        mock_llm.return_value = (
            "1. John is person 0.\n"
            "2. Bob is person 1.\n"
            "3. Alice is person 2.\n"
            "4. Charlie is person 3.\n"
            "5. Diana is person 4.\n"
        )

        results = resolver.resolve_references_batch(
            texts, batch_size=5, use_parallel=False
        )

    print("\n[BUG CHECK] Batching actually happens?")
    print(f"  LLM call count: {mock_llm.call_count}")
    print("  Expected: 1 (all 5 chunks combined)")

    # CRITICAL: Should be 1 call, not 5!
    if mock_llm.call_count == 1:
        print("  [OK] Batching IS working - 1 call for 5 chunks")
    else:
        print(f"  [ERROR] Batching NOT working! Got {mock_llm.call_count} calls instead of 1")
        print("  This means batching is fake - just calling LLM per-chunk!")

    assert mock_llm.call_count == 1, (
        f"BATCHING NOT WORKING: Expected 1 LLM call for 5 chunks, got {mock_llm.call_count}!"
    )

    # Verify results are correct
    assert len(results) == 5, f"Expected 5 results, got {len(results)}"
    print("  [OK] All 5 chunks processed")
    print()


def test_batching_failing_causes_fallback_to_per_chunk():
    """BUG: When batch parsing fails, does it fallback correctly?"""
    resolver = ReferenceResolver()

    # Create 5 chunks
    texts = [f"He is person {i}." for i in range(5)]

    with patch.object(resolver, "_call_llm_with_prompt") as mock_llm:
        # Batch response that will FAIL parsing (wrong format)
        mock_llm.side_effect = [
            "This response doesn't have numbered format - parsing will FAIL!\n"
            "No [1], [2], etc markers here.",
            # Per-chunk fallback responses (called when batch fails)
            "John is person 0.",
            "Bob is person 1.",
            "Alice is person 2.",
            "Charlie is person 3.",
            "Diana is person 4.",
        ]

        results = resolver.resolve_references_batch(
            texts, batch_size=5, use_parallel=False
        )

    print("[BUG CHECK] Fallback when batch parsing fails")
    print(f"  LLM call count: {mock_llm.call_count}")
    print("  Expected: 6 (1 failed batch + 5 per-chunk fallbacks)")

    if mock_llm.call_count == 6:
        print("  [WARNING] Fallback IS working but lost batching benefits!")
        print("           Went from 1 call (batch) to 6 calls (per-chunk)")
    else:
        print(f"  [ERROR] Unexpected call count: {mock_llm.call_count}")

    assert len(results) == 5, f"Expected 5 results, got {len(results)}"
    print("  [OK] Results still present after fallback")
    print()


if __name__ == "__main__":
    test_batching_actually_happens()
    test_batching_failing_causes_fallback_to_per_chunk()
    print("="*60)
    print("SUMMARY: Batching works, but fallback disables it")
    print("="*60)
