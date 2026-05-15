"""Tests for LLM-as-judge scoring (mocked LLM)."""

from __future__ import annotations

import json
import math
import os
import tempfile
from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest

from src.core.models import TextChunk
from src.evaluation.llm_as_judge import (
    _load_per_chunk_prompts,
    _load_prompts,
    answer_correctness_score,
    binary_score,
    context_relevance_score,
    faithfulness_score,
    faithfulness_score_batch,
    per_chunk_hit_score,
    stub_binary_score,
)


def _mock_llm(content: str | None) -> MagicMock:
    llm = MagicMock()
    choice = MagicMock()
    choice.message.content = content
    llm.chat.complete.return_value = MagicMock(choices=[choice])
    return llm


def test_binary_score_yes() -> None:
    llm = _mock_llm("YES")
    chunks = [TextChunk(content="Paris is the capital of France.")]
    assert binary_score("Capital of France?", "Paris", chunks, llm, use_llm=True, model="mistral-small") == 1.0
    llm.chat.complete.assert_called_once()


def test_binary_score_no() -> None:
    llm = _mock_llm("NO")
    chunks = [TextChunk(content="Unrelated text about bicycles.")]
    assert binary_score("Capital of France?", "London", chunks, llm, use_llm=True, model="mistral-small") == 0.0


def test_binary_score_ambiguous_defaults_to_zero() -> None:
    llm = _mock_llm("MAYBE")
    chunks = [TextChunk(content="Some context.")]
    assert binary_score("Q?", "A", chunks, llm, use_llm=True, model="mistral-small") == 0.0


def test_binary_score_none_content() -> None:
    llm = _mock_llm(None)
    chunks = [TextChunk(content="x")]
    assert binary_score("Q?", "A", chunks, llm, use_llm=True, model="mistral-small") == 0.0


def test_binary_score_default_stub_no_llm_call() -> None:
    llm = _mock_llm("YES")
    chunks: list[TextChunk] = []
    with pytest.warns(UserWarning, match="stub_binary_score"):
        assert binary_score("Q?", "A", chunks, llm) == 1.0
    llm.chat.complete.assert_not_called()


def test_binary_score_use_llm_requires_client() -> None:
    chunks: list[TextChunk] = []
    with pytest.raises(ValueError, match="llm is required"):
        binary_score("Q?", "A", chunks, None, use_llm=True)


def test_binary_score_missing_prompt_file() -> None:
    llm = _mock_llm("YES")
    chunks: list[TextChunk] = []
    bad = Path("/nonexistent/judge_prompt.json")
    with pytest.raises(FileNotFoundError, match="Judge prompt file not found"):
        binary_score("Q?", "A", chunks, llm, use_llm=True, prompt_path=bad)


def test_stub_binary_score_warns() -> None:
    with pytest.warns(UserWarning, match="stub_binary_score"):
        assert stub_binary_score("q", "a", []) == 1.0


# ==================== Tests for Error Handling & Logging (Phase 2) ====================


def test_load_prompts_missing_file() -> None:
    """_load_prompts should raise FileNotFoundError when file doesn't exist."""
    with pytest.raises(FileNotFoundError):
        _load_prompts(Path("/nonexistent/prompts.json"))


def test_load_prompts_invalid_json(caplog) -> None:
    """_load_prompts should raise JSONDecodeError and log error for invalid JSON."""
    with tempfile.NamedTemporaryFile(mode="w", suffix=".json", delete=False) as f:
        f.write("{ invalid json")
        temp_path = Path(f.name)

    try:
        with pytest.raises(json.JSONDecodeError):
            _load_prompts(temp_path)
        assert "Invalid JSON" in caplog.text
    finally:
        temp_path.unlink()


def test_load_prompts_missing_keys(caplog) -> None:
    """_load_prompts should raise KeyError when required keys missing."""
    with tempfile.NamedTemporaryFile(mode="w", suffix=".json", delete=False) as f:
        json.dump({"only_system": "prompt"}, f)
        temp_path = Path(f.name)

    try:
        with pytest.raises(KeyError):
            _load_prompts(temp_path)
        assert "Missing required key" in caplog.text
    finally:
        temp_path.unlink()


def test_load_per_chunk_prompts_missing_file() -> None:
    """_load_per_chunk_prompts should raise FileNotFoundError when file doesn't exist."""
    with pytest.raises(FileNotFoundError):
        _load_per_chunk_prompts(Path("/nonexistent/prompts.json"))


def test_load_per_chunk_prompts_invalid_json(caplog) -> None:
    """_load_per_chunk_prompts should raise JSONDecodeError for invalid JSON."""
    with tempfile.NamedTemporaryFile(mode="w", suffix=".json", delete=False) as f:
        f.write("[incomplete json")
        temp_path = Path(f.name)

    try:
        with pytest.raises(json.JSONDecodeError):
            _load_per_chunk_prompts(temp_path)
        assert "Invalid JSON" in caplog.text
    finally:
        temp_path.unlink()


# ==================== Tests for per_chunk_hit_score (Phase 5) ====================


def test_per_chunk_hit_score_happy_path() -> None:
    """per_chunk_hit_score: happy path with multiple chunks, all hit."""
    llm = _mock_llm("1: YES\n2: YES")
    chunks = [TextChunk(content="chunk1"), TextChunk(content="chunk2")]
    score = per_chunk_hit_score("Q?", "A", chunks, llm, use_llm=True, model="mistral-small")
    assert score == 1.0  # Average of [1.0, 1.0]
    llm.chat.complete.assert_called_once()


def test_per_chunk_hit_score_partial_hit() -> None:
    """per_chunk_hit_score: partial hits should average correctly."""
    llm = _mock_llm("1: YES\n2: NO")
    chunks = [TextChunk(content="chunk1"), TextChunk(content="chunk2")]
    score = per_chunk_hit_score("Q?", "A", chunks, llm, use_llm=True, model="mistral-small")
    assert score == 0.5  # Average of [1.0, 0.0]


def test_per_chunk_hit_score_empty_chunks() -> None:
    """per_chunk_hit_score: empty chunks list returns 0.0."""
    llm = _mock_llm("")
    chunks: list[TextChunk] = []
    score = per_chunk_hit_score("Q?", "A", chunks, llm, use_llm=True, model="mistral-small")
    assert score == 0.0


def test_per_chunk_hit_score_llm_returns_fewer_items(caplog) -> None:
    """per_chunk_hit_score: LLM returns fewer scores than chunks (partial response)."""
    llm = _mock_llm("1: YES")  # Only 1 response, but 3 chunks
    chunks = [
        TextChunk(content="chunk1"),
        TextChunk(content="chunk2"),
        TextChunk(content="chunk3"),
    ]
    # This should handle the partial response gracefully or use defaults
    # Depending on implementation, may return default or average available scores
    score = per_chunk_hit_score("Q?", "A", chunks, llm, use_llm=True, model="mistral-small")
    # Score should be valid (either 0.0 default or based on single response)
    assert 0.0 <= score <= 1.0


def test_per_chunk_hit_score_stub_no_llm_call() -> None:
    """per_chunk_hit_score: requires use_llm=True (no stub mode)."""
    llm = _mock_llm("")
    chunks = [TextChunk(content="chunk1"), TextChunk(content="chunk2")]
    # per_chunk_hit_score requires use_llm=True; will raise ValueError if use_llm=False
    with pytest.raises(ValueError, match="use_llm must be True"):
        per_chunk_hit_score("Q?", "A", chunks, llm, use_llm=False)


# ==================== Tests for ChunkAdapter Safety (NEW) ====================


def test_binary_score_batch_invalid_chunk_type() -> None:
    """binary_score_batch: raises ValueError immediately if chunk is not string."""
    from src.evaluation.llm_as_judge import binary_score_batch

    llm = _mock_llm("YES")
    queries = ["Q1"]
    answers = ["A1"]
    chunks_list = [[123]]  # Invalid: integer instead of string

    with pytest.raises(ValueError, match="Invalid chunks at index 0"):
        binary_score_batch(queries, answers, chunks_list, llm, use_llm=True, model="mistral-small")


def test_binary_score_batch_empty_chunk_string() -> None:
    """binary_score_batch: raises ValueError if chunk is empty/whitespace."""
    from src.evaluation.llm_as_judge import binary_score_batch

    llm = _mock_llm("YES")
    queries = ["Q1"]
    answers = ["A1"]
    chunks_list = [["  "]]  # Invalid: whitespace-only string

    with pytest.raises(ValueError, match="Invalid chunks at index 0"):
        binary_score_batch(queries, answers, chunks_list, llm, use_llm=True, model="mistral-small")


def test_binary_score_batch_partial_invalid_chunks() -> None:
    """binary_score_batch: detects invalid chunk at index 1 and raises with context."""
    from src.evaluation.llm_as_judge import binary_score_batch

    llm = _mock_llm("YES")
    queries = ["Q1", "Q2"]
    answers = ["A1", "A2"]
    chunks_list = [
        ["valid chunk 1"],
        [None],  # Invalid: None instead of string at index 1
    ]

    with pytest.raises(ValueError, match="Invalid chunks at index 1"):
        binary_score_batch(queries, answers, chunks_list, llm, use_llm=True, model="mistral-small")


def test_binary_score_batch_valid_chunks_succeeds() -> None:
    """binary_score_batch: successfully builds adapters and calls binary_score."""
    from src.evaluation.llm_as_judge import binary_score_batch

    llm = _mock_llm("YES")
    queries = ["Q1"]
    answers = ["A1"]
    chunks_list = [["valid chunk content"]]

    # Should succeed and return list with one score
    result = binary_score_batch(queries, answers, chunks_list, llm, use_llm=True, model="mistral-small")
    assert result == [1.0]
    llm.chat.complete.assert_called_once()


_has_azure_llm = bool(os.getenv("AZURE_MISTRALAI_API_ENDPOINT") and os.getenv("AZURE_MISTRALAI_API_KEY"))
_has_cohere_embed = bool(
    os.getenv("AZURE_COHERE_API_ENDPOINT") and os.getenv("COHERE_API_KEY") and os.getenv("AZURE_COHERE_MODEL")
)


@pytest.mark.skipif(
    not (_has_azure_llm and _has_cohere_embed),
    reason="Azure LLM + Azure Cohere embedding credentials not set",
)
def test_integration_minimal_notebook_flow_per_chunk_batch() -> None:
    """Real API smoke test mirroring notebooks/minimal_tests.ipynb flow."""
    from src.components.embedding.embedding_client import get_embedder
    from src.components.inference.llm_client import get_llm_client
    from src.evaluation.llm_as_judge import per_chunk_hit_score_batch

    with patch.dict(os.environ, {"LLM_PROVIDER": "azure", "EMBEDDING_PROVIDER": "azure"}, clear=False):
        llm = get_llm_client()
        embedder = get_embedder()

    questions = [
        "What is Python?",
        "What is machine learning?",
        "What is a vector database?",
        "What is retrieval-augmented generation?",
    ]
    answers = [
        "Python is a programming language.",
        "Machine learning is a method where models learn patterns from data.",
        "A vector database stores embeddings and enables similarity search.",
        "RAG combines retrieval with generation to ground model answers in context.",
    ]

    # Notebook-equivalent pre-embedding step (real Azure Cohere API call)
    vectors = embedder.embed_batch(questions, batch_size=16, input_type="search_query")
    assert len(vectors) == len(questions)
    assert all(len(vec) > 0 for vec in vectors)

    total_chunks = [
        {
            "retrieved_chunks": [
                TextChunk(content="Python is a high-level general-purpose programming language."),
                TextChunk(content="Python supports multiple paradigms and has a large ecosystem."),
            ]
        },
        {
            "retrieved_chunks": [
                TextChunk(content="Machine learning trains models using data examples."),
                TextChunk(content="Supervised learning predicts labels from labeled datasets."),
            ]
        },
        {
            "retrieved_chunks": [
                TextChunk(content="Vector databases index high-dimensional embeddings."),
                TextChunk(content="Similarity search finds nearest neighbors by distance metrics."),
            ]
        },
        {
            "retrieved_chunks": [
                TextChunk(content="RAG retrieves relevant documents before answer generation."),
                TextChunk(content="Grounding reduces hallucination risk in model responses."),
            ]
        },
    ]
    chunks_list = [item["retrieved_chunks"] for item in total_chunks]

    model = os.getenv("AZURE_MISTRALAI_MODEL") or "mistral-medium"
    scores = per_chunk_hit_score_batch(
        queries=questions,
        answers=answers,
        chunks_list=chunks_list,
        llm=llm,
        batch_size=4,
        model=model,
    )

    assert len(scores) == len(questions)
    assert all(isinstance(score, float) for score in scores)
    assert all(0.0 <= score <= 1.0 for score in scores)


# ---------------------------------------------------------------------------
# Parse-failure → nan tests (Fixes 2-5)
# ---------------------------------------------------------------------------


def test_answer_correctness_score_ambiguous_returns_nan() -> None:
    llm = _mock_llm("I'm not entirely sure, it could be yes or no.")
    result = answer_correctness_score("Q?", "A", "Expected A", llm, use_llm=True, model="mistral-medium")
    assert math.isnan(result)


def test_answer_correctness_score_none_content_returns_nan() -> None:
    llm = _mock_llm(None)
    result = answer_correctness_score("Q?", "A", "Expected A", llm, use_llm=True, model="mistral-medium")
    assert math.isnan(result)


def test_answer_correctness_score_clear_yes_returns_one() -> None:
    llm = _mock_llm("YES")
    result = answer_correctness_score("Q?", "A", "Expected A", llm, use_llm=True, model="mistral-medium")
    assert result == 1.0


def test_answer_correctness_score_clear_no_returns_zero() -> None:
    llm = _mock_llm("NO")
    result = answer_correctness_score("Q?", "A", "Expected A", llm, use_llm=True, model="mistral-medium")
    assert result == 0.0


def test_context_relevance_score_ambiguous_returns_nan() -> None:
    llm = _mock_llm("Maybe, it partially relates.")
    chunks = [TextChunk(content="Some context text.")]
    result = context_relevance_score("Q?", chunks, llm, use_llm=True, model="mistral-medium")
    assert math.isnan(result)


def test_faithfulness_score_no_rating_returns_nan() -> None:
    llm = _mock_llm("The answer seems reasonable and mostly supported.")
    chunks = [TextChunk(content="Some context text.")]
    result = faithfulness_score("Q?", "A", chunks, llm, use_llm=True, model="mistral-medium")
    assert math.isnan(result)


def test_faithfulness_score_valid_rating_parsed() -> None:
    llm = _mock_llm("The answer is well supported by the context. Rating: 4")
    chunks = [TextChunk(content="Some context text.")]
    result = faithfulness_score("Q?", "A", chunks, llm, use_llm=True, model="mistral-medium")
    assert result == 4.0


def test_faithfulness_score_batch_nan_propagates_through_normalization() -> None:
    llm = _mock_llm("No rating found in this response.")
    chunks = [TextChunk(content="Some context.")]
    scores = faithfulness_score_batch(
        queries=["Q?"],
        answers=["A"],
        contexts_list=[chunks],
        llm=llm,
        batch_size=1,
        model="mistral-medium",
    )
    assert len(scores) == 1
    assert math.isnan(scores[0])


def test_faithfulness_score_empty_context_returns_nan() -> None:
    llm = _mock_llm("Rating: 5")
    result = faithfulness_score("Q?", "A", [], llm, use_llm=True, model="mistral-medium")
    assert math.isnan(result)
    llm.chat.complete.assert_not_called()


def test_context_relevance_score_empty_context_returns_nan() -> None:
    llm = _mock_llm("YES")
    result = context_relevance_score("Q?", [], llm, use_llm=True, model="mistral-medium")
    assert math.isnan(result)
    llm.chat.complete.assert_not_called()
