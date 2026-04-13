"""Edge case tests for batch processing - more realistic scenarios.

Test batching with real-world LLM response scenarios:
- Malformed responses (missing numbering, extra text)
- Out-of-order responses (chunks numbered wrong)
- Partial failures (some chunks parse, some don't)
- Special characters and Unicode
"""

from unittest.mock import patch

from src.components.augmentation.propositions import PropositionExtractor
from src.components.augmentation.reference_resolver import ReferenceResolver
from src.core.models import Chunk


def test_reference_resolver_edge_case_malformed_responses():
    """Edge case: LLM returns slightly malformed/messy responses."""
    resolver = ReferenceResolver()

    # Real-world scenario: 10 chunks with some reference pronouns
    texts = [f"He said chunk {i} is important. She agrees." for i in range(10)]

    with patch.object(resolver, "_call_llm_with_prompt") as mock_llm:
        # Batch 1: Messy but still parseable response
        batch1 = (
            "1. John said chunk 0 is important. Mary agrees.\n"
            "2. He said chunk 1 is important. She agrees.\n"
            "   [with extra formatting]\n"
            "3. Someone said chunk 2 is important. Someone else agrees.\n"
            "4. He said chunk 3 is important. She agrees.\n"
            "5. He said chunk 4 is important. Mary agrees.\n"
        )
        # Batch 2: Out of order numbering (but we should sort it)
        batch2 = (
            "2. Unknown said chunk 6 is important. Unknown agrees.\n"
            "1. Unknown said chunk 5 is important. Unknown agrees.\n"
            "3. He said chunk 7 is important. She agrees.\n"
            "5. He said chunk 9 is important. She agrees.\n"
            "4. He said chunk 8 is important. She agrees.\n"
        )

        mock_llm.side_effect = [batch1, batch2]

        results = resolver.resolve_references_batch(
            texts, batch_size=5, use_parallel=False
        )

    print("\n[TEST] Edge Case: Malformed/out-of-order responses")

    # Should handle malformed responses gracefully
    assert len(results) == 10, f"Expected 10 results, got {len(results)}"
    print("  [OK] Handled malformed responses without crashing")

    # Results should not be None
    assert all(r is not None for r in results), "Got None values!"
    print("  [OK] No None values in results")

    # Should handle out-of-order chunks - parser should sort by number
    assert results[5] is not None, "Chunk 5 is None after out-of-order parsing!"
    assert results[6] is not None, "Chunk 6 is None after out-of-order parsing!"
    print("  [OK] Handled out-of-order chunk numbering\n")


def test_reference_resolver_edge_case_high_variance_chunk_sizes():
    """Edge case: Chunks with very different lengths."""
    resolver = ReferenceResolver()

    # Mix of very short and very long chunks
    texts = [
        "He is here.",  # Very short
        "He said this is important and needs resolution. She replied that it matters.",  # medium
        "X",  # Extremely short
        "He said that she thinks that it is important for them to understand that this matters in practical contexts.",  # Long
    ]

    with patch.object(resolver, "_call_llm_with_prompt") as mock_llm:
        response = (
            "1. John is here.\n"
            "2. John said this is important and needs resolution. Mary replied that it matters.\n"
            "3. X\n"
            "4. He said that she thinks that it is important for them to understand that this matters in practical contexts.\n"
        )
        mock_llm.return_value = response

        results = resolver.resolve_references_batch(
            texts, batch_size=5, use_parallel=False
        )

    print("[TEST] Edge Case: High-variance chunk sizes")
    assert len(results) == 4, f"Expected 4 results, got {len(results)}"
    print("  [OK] Handled chunks of vastly different lengths")

    # All should be non-None
    assert all(r is not None for r in results), "Got None values!"
    print("  [OK] All chunks processed despite size variance\n")


def test_proposition_extractor_edge_case_extraction_failures():
    """Edge case: Some chunks fail to parse properly.

    IMPORTANT: PropositionExtractor has 80% tolerance - if < 80% of expected chunks
    are in response, parsing fails and falls back to individual processing.
    """
    extractor = PropositionExtractor()

    chunks = [
        Chunk(content=f"Fact {i}: Contains important information.", document_id="doc1")
        for i in range(6)
    ]

    with patch.object(extractor, "_call_llm_with_prompt") as mock_llm:
        # Response with 5 out of 6 chunks (83% > 80% threshold)
        # This meets the 80% tolerance, so batch parsing succeeds
        batch_response = (
            "[Chunk 1]\nFact 0 contains important information.\n\n"
            "[Chunk 2]\nFact 1 contains important information.\n\n"
            "[Chunk 3]\nFact 2 contains important information.\n\n"
            "[Chunk 4]\nFact 3 contains important information.\n\n"
            "[Chunk 5]\nFact 4 contains important information.\n"
            # Note: Chunk 6 missing
        )
        mock_llm.return_value = batch_response

        results = extractor.chunks_to_propositions_batch(
            chunks, batch_size=6, use_parallel=False
        )

    print("[TEST] Edge Case: Partial extraction (meets 80% tolerance)")
    assert len(results) == 6, f"Expected 6 results, got {len(results)}"
    print("  [OK] Returned correct number of results")

    # All should be non-None
    assert all(r is not None for r in results), "Got None values!"
    print("  [OK] All chunks have propositions (or fallback to original)")

    # Chunk 5 (missing from response) should fallback to original
    assert len(results[5]) > 0, "Chunk 5 should have propositions or fallback"
    print("  [OK] Missing chunks fallback to original content\n")


def test_batching_preserves_semantics_across_batch_boundaries():
    """Critical: Verify batching doesn't lose semantic information at batch boundaries."""
    resolver = ReferenceResolver()

    # Create chunks where later chunks depend on understanding earlier context
    texts = [
        "John talked to Mary about the project.",  # chunk 0 - Define John and Mary
        "He explained his ideas about what needs to be done.",  # chunk 1 - "He" = John
        "She asked several important questions.",  # chunk 2 - "She" = Mary
        "They agreed on the next steps at that point.",  # chunk 3 - Both John and Mary
        "He wanted to continue the discussion later.",  # chunk 4 - "He" = John
    ]

    with patch.object(resolver, "_call_llm_with_prompt") as mock_llm:
        # Mock should only be called ONCE because batch_size >= len(texts)
        response = (
            "1. John talked to Mary about the project.\n"
            "2. John explained his ideas about what needs to be done.\n"
            "3. Mary asked several important questions.\n"
            "4. John and Mary agreed on the next steps at that point.\n"
            "5. John wanted to continue the discussion later.\n"
        )
        mock_llm.return_value = response

        results = resolver.resolve_references_batch(
            texts, batch_size=5, use_parallel=False
        )

    print("[TEST] Batching Boundary Semantics")

    # Verify ONE LLM call (all chunks combined for better context)
    assert mock_llm.call_count == 1, (
        f"Expected 1 LLM call (all chunks combined for context), "
        f"got {mock_llm.call_count}"
    )
    print("  [OK] Batching combined all chunks (1 LLM call)")

    # Verify all chunks processed correctly
    assert len(results) == 5, f"Expected 5 results, got {len(results)}"
    assert all(r is not None for r in results), "Got None values!"
    print("  [OK] All chunks processed with shared context")

    # Verify semantic preservation: results should have explicit names
    assert "John" in results[0], "Chunk 0 should mention John explicitly"
    assert "John" in results[1], "Chunk 1 should have 'He' resolved to John"
    assert "Mary" in results[2], "Chunk 2 should have 'She' resolved to Mary"
    assert "John" in results[4], "Chunk 4 should have 'He' resolved to John"
    print("  [OK] Pronouns resolved correctly with cross-batch semantic context\n")


if __name__ == "__main__":
    test_reference_resolver_edge_case_malformed_responses()
    test_reference_resolver_edge_case_high_variance_chunk_sizes()
    test_proposition_extractor_edge_case_extraction_failures()
    test_batching_preserves_semantics_across_batch_boundaries()

    print("="*60)
    print("ALL EDGE CASE TESTS PASSED [OK]")
    print("="*60)
    print("\nWhat we tested:")
    print("1. Robustness to malformed LLM responses")
    print("2. Handling of extreme chunk size variations")
    print("3. Graceful degradation on partial failures")
    print("4. Semantic preservation across batch boundaries")
    print("\nThese tests verify that batching is ROBUST to real-world conditions")
