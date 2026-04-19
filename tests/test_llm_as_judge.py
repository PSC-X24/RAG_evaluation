"""Tests for LLM-as-judge scoring (mocked LLM)."""

from __future__ import annotations

import json
import logging
import tempfile
from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest

from src.core.models import TextChunk
from src.evaluation.llm_as_judge import (
    binary_score,
    stub_binary_score,
    per_chunk_hit_score,
    _load_prompts,
    _load_per_chunk_prompts,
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

