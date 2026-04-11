#!/usr/bin/env python3
"""
Test extract_propositions_from_full_text() integration with caching and proposition chunker.
Run this to verify the full pipeline works correctly.
"""

import json
import os
import sys
from pathlib import Path
from unittest.mock import MagicMock, patch

from src.components.augmentation.propositions import PropositionExtractor
from src.core.models import SourceDocument
from src.utils.inference import RateLimiter

# Ensure we're running from project root
os.chdir(Path(__file__).parent.parent)
sys.path.insert(0, str(Path(__file__).parent.parent))


def _make_extractor() -> PropositionExtractor:
    """Create an extractor with mocked Mistral client."""
    extractor = PropositionExtractor.__new__(PropositionExtractor)
    extractor.client = MagicMock()
    extractor.model = "mistral-small-latest"
    extractor.max_retries = 3
    extractor.rate_limiter = RateLimiter(max_calls_per_second=100)
    return extractor


def test_extract_and_cache_flow():
    """Test: Extract propositions → cache as single file → rechunk."""
    print("\n" + "=" * 70)
    print("TEST: extract_propositions_from_full_text() + Caching Flow")
    print("=" * 70)

    extractor = _make_extractor()

    # Create a realistic document
    orig_content = """
    Alice founded Acme Corporation in 1990.
    She has led the company for over 30 years.
    Acme specializes in software development.
    Alice is known for her innovation.
    The company has grown to 500 employees.
    """

    # Mock the LLM to return propositions
    llm_responses = [
        "Alice founded Acme Corporation in 1990.",
        "Alice leads Acme Corporation.",
        "Acme specializes in software development.",
        "Acme has 500 employees.",
    ]

    call_count = [0]

    def mock_llm_call(messages: list[dict]) -> str:
        idx = call_count[0] % len(llm_responses)
        call_count[0] += 1
        return llm_responses[idx]

    # 1. Extract propositions from full document
    print("\n1. Extracting propositions from full document...")
    with patch.object(extractor, "_call_llm_with_prompt", side_effect=mock_llm_call):
        propositions = extractor.extract_propositions_from_full_text(orig_content)

    print(f"   ✓ Extracted {len(propositions)} propositions")

    # Validate propositions
    for i, prop in enumerate(propositions, 1):
        assert isinstance(prop, str), f"Proposition {i} is not a string: {type(prop)}"
        assert "\n" not in prop, f"Proposition {i} contains newline: {prop!r}"
        print(f"   - Prop {i}: {prop[:60]}...")

    # 2. Create document and cache it (simulating datasets.py flow)
    print("\n2. Caching propositions as document content...")
    doc = SourceDocument(
        id=1,
        title="TestDoc",
        extension=".txt",
        complete_content="\n".join(propositions),  # Join with newlines
        description="Document with extracted propositions",
        labels=["reference_resolved"],
        pages_content=[],  # Clear pages_content as in datasets.py
    )

    # Verify it can be cached (JSON serializable)
    try:
        cached_json = json.dumps(doc.model_dump())
        print(f"   ✓ Document cached successfully ({len(cached_json)} bytes)")
    except Exception as e:
        print(f"   ✗ FAILED to cache: {e}")
        return False

    # 3. Reconstruct from cache and verify
    print("\n3. Reconstructing document from cache...")
    cached_dict = json.loads(cached_json)
    reconstructed = SourceDocument(**cached_dict)

    assert reconstructed.complete_content == "\n".join(propositions)
    print("   ✓ Document reconstructed successfully")

    # 4. Verify chunking would work on reconstructed document
    print("\n4. Testing rechunking of propositions...")
    from src.components.chunking import BaselineChunker

    chunker = BaselineChunker(chunk_size=500, use_page_breaks=False)
    chunked_docs = chunker.chunk([reconstructed])
    all_chunks = chunked_docs[0].chunks

    print(f"   ✓ Propositions rechunked into {len(all_chunks)} chunks")
    for i, chunk in enumerate(all_chunks[:3], 1):  # Show first 3
        print(f"   - Chunk {i}: {chunk.get_content()[:50]}...")

    print("\n" + "=" * 70)
    print("✅ ALL TESTS PASSED: extract → cache → rechunk works correctly!")
    print("=" * 70)
    return True


def test_propositions_no_newlines():
    """Test: Ensure all propositions are single-line."""
    print("\n" + "=" * 70)
    print("TEST: Propositions must not contain newlines")
    print("=" * 70)

    extractor = _make_extractor()

    # LLM response with embedded newlines (should be cleaned)
    doc = "Some text."
    llm_response = "First proposition.\nSecond with embedded\nnewline.\nThird."

    with patch.object(extractor, "_call_llm_with_prompt", return_value=llm_response):
        result = extractor.extract_propositions_from_full_text(doc)

    print(f"\nExtracted {len(result)} propositions:")
    for i, prop in enumerate(result, 1):
        print(f"  {i}. {prop}")
        assert "\n" not in prop, f"ERROR: Proposition {i} contains newline!"

    print("\n✅ All propositions are single-line")
    return True


if __name__ == "__main__":
    success = True
    success = test_extract_and_cache_flow() and success
    success = test_propositions_no_newlines() and success

    if success:
        print("\n🎉 All integration tests passed!")
        sys.exit(0)
    else:
        print("\n❌ Some tests failed")
        sys.exit(1)
