"""Tests for LLM-as-judge scoring (mocked LLM)."""

from __future__ import annotations

from pathlib import Path
from unittest.mock import MagicMock

import pytest

from src.core.models import TextChunk
from src.evaluation.llm_as_judge import binary_score, stub_binary_score


def _mock_llm(content: str | None) -> MagicMock:
    llm = MagicMock()
    choice = MagicMock()
    choice.message.content = content
    llm.chat.complete.return_value = MagicMock(choices=[choice])
    return llm


def test_binary_score_yes() -> None:
    llm = _mock_llm("YES")
    chunks = [TextChunk(content="Paris is the capital of France.")]
    assert (
        binary_score("Capital of France?", "Paris", chunks, llm, use_llm=True, model="mistral-small") == 1.0
    )
    llm.chat.complete.assert_called_once()


def test_binary_score_no() -> None:
    llm = _mock_llm("NO")
    chunks = [TextChunk(content="Unrelated text about bicycles.")]
    assert (
        binary_score("Capital of France?", "London", chunks, llm, use_llm=True, model="mistral-small") == 0.0
    )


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
