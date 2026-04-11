#!/usr/bin/env python3
"""Quick test for extract_propositions_from_full_text() implementation."""

import json
import os
import sys
from pathlib import Path
from unittest.mock import MagicMock, patch

from src.components.augmentation.propositions import PropositionExtractor
from src.core.models import SourceDocument
from src.utils.inference import RateLimiter

os.chdir(Path(__file__).parent.parent)
sys.path.insert(0, str(Path(__file__).parent.parent))


def make_extractor():
    """Create extractor with mocked Mistral."""
    ext = PropositionExtractor.__new__(PropositionExtractor)
    ext.client = MagicMock()
    ext.model = "mistral-small"
    ext.max_retries = 3
    ext.rate_limiter = RateLimiter(max_calls_per_second=100)
    return ext


# Test 1: Basic functionality
print("TEST 1: extract_propositions_from_full_text returns list[str]")
ext = make_extractor()
doc = "Short test document."

with patch.object(ext, "_call_llm_with_prompt", return_value="Test proposition."):
    result = ext.extract_propositions_from_full_text(doc)

assert isinstance(result, list), f"Expected list, got {type(result)}"
assert all(isinstance(p, str) for p in result), "All items should be strings"
assert all("\n" not in p for p in result), "No propositions should contain newlines"
print("✓ PASS\n")


# Test 2: No newlines in propositions
print("TEST 2: Propositions with embedded newlines are cleaned")
ext = make_extractor()
doc = "Test document."

with patch.object(ext, "_call_llm_with_prompt", return_value="Line 1\nLine 2\nLine 3"):
    result = ext.extract_propositions_from_full_text(doc)

for prop in result:
    assert "\n" not in prop, f"Found newline in: {prop!r}"
print(f"Extracted {len(result)} propositions, all single-line")
print("✓ PASS\n")


# Test 3: Empty document handling
print("TEST 3: Empty/whitespace documents return empty list")
ext = make_extractor()

result1 = ext.extract_propositions_from_full_text("")
result2 = ext.extract_propositions_from_full_text("   \n\n  ")

assert result1 == [], f"Expected empty list, got {result1}"
assert result2 == [], f"Expected empty list, got {result2}"
print("✓ PASS\n")


# Test 4: Numbering stripped
print("TEST 4: Numbered propositions have numbering stripped")
ext = make_extractor()
doc = "Test."

with patch.object(ext, "_call_llm_with_prompt", return_value="1. First.\n2. Second.\n3. Third."):
    result = ext.extract_propositions_from_full_text(doc)

assert result == ["First.", "Second.", "Third."], f"Got: {result}"
assert not any(p.startswith(("1.", "2.", "3.")) for p in result)
print("✓ PASS\n")


# Test 5: Caching integration
print("TEST 5: Results can be joined and cached as JSON")


ext = make_extractor()
doc_text = "Alice did something. Bob did another thing."

with patch.object(ext, "_call_llm_with_prompt", return_value="Alice did something.\nBob did another thing."):
    props = ext.extract_propositions_from_full_text(doc_text)

# Simulate how datasets.py uses this
doc = SourceDocument(
    id=1,
    title="Test",
    extension=".txt",
    complete_content="\n".join(props),
    description="Test",
    labels=[],
    pages_content=[],
)

try:
    cached = json.dumps(doc.model_dump())
    assert len(cached) > 0
    reconstructed = SourceDocument(**json.loads(cached))
    assert reconstructed.complete_content == "\n".join(props)
    print("Successfully cached and reconstructed document")
    print("✓ PASS\n")
except Exception as e:
    print(f"✗ FAIL: {e}\n")
    sys.exit(1)


print("=" * 70)
print("🎉 All tests passed!")
print("=" * 70)
