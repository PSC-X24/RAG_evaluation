"""Test script for HyDE query augmentation.

This script tests the HyDE implementation by generating hypothetical
documents for sample queries and displaying them.
"""

import sys
from pathlib import Path
from unittest.mock import MagicMock, patch

# Add project root to path
project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root))

from dotenv import load_dotenv  # noqa: E402

from src.components.augmentation.hyde import HyDE  # noqa: E402

# Load environment variables
load_dotenv()


def _make_hyde(num_hypothetical_docs: int = 1) -> HyDE:
    """Construct HyDE with ChatMistralAI patched out (no real API call)."""
    with patch("src.components.augmentation.hyde.hyde.ChatMistralAI"):
        return HyDE(model="mistral-small-latest", num_hypothetical_docs=num_hypothetical_docs)


def test_hyde_returns_original_query_on_llm_failure() -> None:
    """When the chain raises an exception, augment() returns only the original query."""
    hyde = _make_hyde(num_hypothetical_docs=1)
    hyde._chain = MagicMock()
    hyde._chain.invoke.side_effect = RuntimeError("API error")
    result = hyde.augment("test query")
    assert result == ["test query"]


def test_hyde_parallel_generation_returns_n_plus_one() -> None:
    """With num_hypothetical_docs=2 and successful LLM, result has 3 items."""
    hyde = _make_hyde(num_hypothetical_docs=2)
    hyde._chain = MagicMock()
    hyde._chain.invoke.return_value = "hypothetical document"
    result = hyde.augment("test query")
    assert len(result) == 3
    assert result[0] == "test query"
    assert result[1] == "hypothetical document"
    assert result[2] == "hypothetical document"


def test_hyde_filters_empty_generations() -> None:
    """When the chain returns an empty string, augment() returns only the original query."""
    hyde = _make_hyde(num_hypothetical_docs=1)
    hyde._chain = MagicMock()
    hyde._chain.invoke.return_value = ""
    result = hyde.augment("test query")
    assert result == ["test query"]


def test_hyde_generation():
    """Test HyDE generation with sample queries."""
    print("=" * 80)
    print("Testing HyDE Query Augmentation")
    print("=" * 80)
    print()

    # Initialize HyDE
    try:
        hyde = HyDE(
            model="mistral-small-latest",
            max_retries=3,
            max_calls_per_second=0.5,
            num_hypothetical_docs=2,  # Generate 2 hypothetical documents per query
        )
        print("✓ HyDE initialized successfully")
        print(f"  Model: {hyde.model}")
        print(f"  Number of hypothetical docs: {hyde.num_hypothetical_docs}")
        print()
    except ValueError as e:
        print(f"✗ Failed to initialize HyDE: {e}")
        print("  Make sure MISTRAL_API_KEY is set in your .env file")
        return

    # Test queries
    test_queries = [
        "What is the capital of France?",
        "How does photosynthesis work?",
        "Who wrote Romeo and Juliet?",
        "What are the main causes of climate change?",
    ]

    for i, query in enumerate(test_queries, 1):
        print(f"\n{'=' * 80}")
        print(f"Test Query {i}: {query}")
        print("=" * 80)

        try:
            # Generate augmented queries
            augmented = hyde.augment(query)

            print(f"\n✓ Generated {len(augmented)} queries:\n")

            # Display original query
            print("[ORIGINAL QUERY]")
            print(f"{augmented[0]}")
            print()

            # Display hypothetical documents
            for j, doc in enumerate(augmented[1:], 1):
                print(f"[HYPOTHETICAL DOCUMENT {j}]")
                print(f"{doc}")
                print()

        except Exception as e:
            print(f"✗ Error during augmentation: {e}")

        print()

    print("=" * 80)
    print("HyDE Testing Complete")
    print("=" * 80)


if __name__ == "__main__":
    test_hyde_generation()
