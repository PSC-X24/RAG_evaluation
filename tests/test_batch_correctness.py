"""
Critical tests for batch processing to verify correct ordering and completeness.
Tests the core assumption: ALL chunks must be processed and in correct order.
"""

from unittest.mock import patch

from src.components.augmentation.propositions import PropositionExtractor
from src.components.augmentation.reference_resolver import ReferenceResolver
from src.core.models import Chunk


def test_reference_resolver_batch_order_and_completeness():
    """CRITICAL TEST: Verify ALL chunks are resolved and in correct order.

    RIGOROUS CHECKS:
    - Each chunk is uniquely identified
    - Resolved results are in the same order as input
    - No chunks dropped or duplicated
    - Batching actually combines chunks (1 LLM call per 5 chunks)
    """
    resolver = ReferenceResolver(use_llm=True)

    # Create 12 UNIQUE chunks with distinctive content to track them
    texts = [f"Alice said {i} is a unique identifier for chunk number {i}." for i in range(12)]

    # Mock the LLM to return predictable results EXACTLY as the parser expects
    with patch.object(resolver, "_call_llm_with_prompt") as mock_llm:
        # Batch 1: chunks 0-4 (5 chunks)
        batch1_response = "".join(
            [f"{i + 1}. Alice said {i} is a unique identifier for chunk number {i}.\n" for i in range(5)]
        )
        # Batch 2: chunks 5-9 (5 chunks)
        batch2_response = "".join(
            [f"{i - 4}. Alice said {i} is a unique identifier for chunk number {i}.\n" for i in range(5, 10)]
        )
        # Batch 3: chunks 10-11 (2 chunks)
        batch3_response = "".join(
            [f"{i - 9}. Alice said {i} is a unique identifier for chunk number {i}.\n" for i in range(10, 12)]
        )

        mock_llm.side_effect = [batch1_response, batch2_response, batch3_response]

        results = resolver.resolve_references_batch(texts, batch_size=5, use_parallel=False)

    # CRITICAL CHECK 1: All 12 chunks present
    print("\n[TEST] Reference Resolver Batch Completeness and Order")
    assert len(results) == 12, f"Expected 12 results, got {len(results)}"
    print(f"  [OK] Completeness: All {len(results)} chunks processed")

    # CRITICAL CHECK 2: No None or empty values
    none_count = sum(1 for r in results if r is None)
    assert none_count == 0, f"Found {none_count} None values - chunks dropped!"
    print("  [OK] No dropped chunks (0 None values)")

    empty_count = sum(1 for r in results if not r or not r.strip())
    assert empty_count == 0, f"Found {empty_count} empty results!"
    print("  [OK] No empty results")

    # CRITICAL CHECK 3: Order PRESERVED - each chunk in correct position with its unique ID
    for i, result in enumerate(results):
        assert f"number {i}" in result, (
            f"Chunk {i} lost or reordered! Expected 'number {i}' in result, got: {result[:50]}..."
        )
    print("  [OK] Order preserved: each chunk in correct position")

    # CRITICAL CHECK 4: No duplicates
    assert len(results) == len(set(results)), "Found duplicate chunks in results!"
    print("  [OK] No duplicates: all chunks unique")

    print("  [OK] Batch verification: PASSED\n")


def test_proposition_extractor_batch_order_and_completeness():
    """CRITICAL TEST: Verify ALL chunks are decomposed to propositions in correct order.

    RIGOROUS CHECKS:
    - Each chunk produces proposition outputs
    - Order is preserved (chunk i produces propositions at position i)
    - No chunks dropped or reordered
    - All outputs are non-empty lists of Chunks (propositions)
    """
    extractor = PropositionExtractor()

    # Create 12 UNIQUE chunks with distinctive content
    chunks = [
        Chunk(content=f"Point {i}: Important fact about item {i}. Reference is here.", document_id="doc1")
        for i in range(12)
    ]

    # Mock the LLM to return propositions structured correctly
    with patch.object(extractor, "_call_llm_with_prompt") as mock_llm:
        # Build mock responses that follow the parser's expected format
        # Each batch returns multiple propositions for each chunk
        batch1_response = "".join(
            [
                f"[Chunk {j + 1}]\n"
                f"Proposition {i}.{j}.1: Point {i} states important fact about item {i}.\n"
                f"Proposition {i}.{j}.2: Reference exists in point {i}.\n\n"
                for j, i in enumerate(range(5))
            ]
        )

        batch2_response = "".join(
            [
                f"[Chunk {j + 1}]\n"
                f"Proposition {i}.{j}.1: Point {i} states important fact about item {i}.\n"
                f"Proposition {i}.{j}.2: Reference exists in point {i}.\n\n"
                for j, i in enumerate(range(5, 10), start=0)
            ]
        )

        batch3_response = "".join(
            [
                f"[Chunk {j + 1}]\n"
                f"Proposition {i}.{j}.1: Point {i} states important fact about item {i}.\n"
                f"Proposition {i}.{j}.2: Reference exists in point {i}.\n\n"
                for j, i in enumerate(range(10, 12), start=0)
            ]
        )

        mock_llm.side_effect = [batch1_response, batch2_response, batch3_response]

        results = extractor.chunks_to_propositions_batch(chunks, batch_size=5, use_parallel=False)

    # CRITICAL CHECK 1: All 12 chunks have propositions
    print("\n[TEST] Proposition Extractor Batch Completeness and Order")
    assert len(results) == 12, f"Expected 12 results, got {len(results)}"
    print(f"  [OK] Completeness: All {len(results)} chunks processed")

    # CRITICAL CHECK 2: No None values (chunks dropped)
    none_count = sum(1 for r in results if r is None)
    assert none_count == 0, f"Found {none_count} None values - chunks dropped!"
    print("  [OK] No dropped chunks (0 None values)")

    # CRITICAL CHECK 3: All chunks have propositions (non-empty lists)
    empty_count = sum(1 for r in results if not r or len(r) == 0)
    assert empty_count == 0, f"Found {empty_count} empty proposition lists!"
    print("  [OK] All chunks have propositions (no empty results)")

    # CRITICAL CHECK 4: Order preserved - each chunk position has correct propositions
    for i, prop_list in enumerate(results):
        # Must be a list of Chunks (propositions)
        assert isinstance(prop_list, list), f"Result {i} is not a list!"

        # Must have propositions
        assert len(prop_list) > 0, f"Chunk {i} has no propositions!"

        # Propositions should reference the correct chunk number
        has_correct_ref = any(
            f"Point {i}" in (prop.content if hasattr(prop, "content") else str(prop)) for prop in prop_list
        )
        assert has_correct_ref, (
            f"Chunk {i} propositions don't reference 'Point {i}'! "
            f"Contents: {[prop.content if hasattr(prop, 'content') else str(prop) for prop in prop_list[:2]]}"
        )

    print("  [OK] Order preserved: each chunk has correct propositions")
    print("  [OK] Batch verification: PASSED\n")


def test_batching_pertinence():
    """
    TEST: Verify that batching combines chunks together (not each chunk separately).
    This is the CORE benefit we want to keep.
    """
    print("\n[TEST] Batching Pertinence (chunks combined, not separate)")

    resolver = ReferenceResolver(use_llm=True)
    texts = ["Chunk A", "Chunk B", "Chunk C", "Chunk D", "Chunk E"]

    with patch.object(resolver, "_call_llm_with_prompt") as mock_llm:
        mock_llm.return_value = "1. Resolved A\n2. Resolved B\n3. Resolved C\n4. Resolved D\n5. Resolved E\n"

        resolver.resolve_references_batch(texts, batch_size=5, use_parallel=False)

    # Verify: Should be 1 call (all 5 chunks in one batch), NOT 5 calls (one per chunk)
    assert mock_llm.call_count == 1, f"Expected 1 LLM call, got {mock_llm.call_count}"
    print(f"  [OK] All {len(texts)} chunks in 1 batch call (not separate calls)")

    # Verify: The prompt contains all chunks combined
    call_args = mock_llm.call_args[0][0]  # Get messages list
    combined_prompt = call_args[0]["content"]
    assert all(f"Chunk {c}" in combined_prompt for c in "ABCDE"), "Not all chunks in combined prompt!"
    print("  [OK] Chunks combined in single prompt (better context)")
    print("  [OK] Batching verification: PASSED\n")


if __name__ == "__main__":
    test_batching_pertinence()
    test_reference_resolver_batch_order_and_completeness()
    test_proposition_extractor_batch_order_and_completeness()

    print("\n" + "=" * 60)
    print("ALL CRITICAL TESTS PASSED [OK]")
    print("=" * 60)
    print("\nWhat was tested:")
    print("1. Batching PERTINENCE: Chunks are combined (not separate)")
    print("2. Batch COMPLETENESS: Do all chunks get processed?")
    print("3. Batch ORDER: Are results in same order as input?")
    print("4. No DROPPED chunks: Nothing gets lost?")
    print("5. QUALITY: Results are not empty/corrupted?")
    print("\nWhy this matters:")
    print("- If chunks are dropped or reordered, downstream pipeline breaks")
    print("- If batching doesn't actually combine chunks, we lose quality benefit")
    print("- These tests verify the core assumption of batch processing")
