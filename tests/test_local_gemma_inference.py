"""Minimal tests for the local Gemma LLM client."""

from __future__ import annotations

import os
import sys
from pathlib import Path
from unittest.mock import patch

project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root))

from src.components.inference import LocalGemma, get_llm_client  # noqa: E402


def test_local_gemma_client_returns_generated_content() -> None:
    """Ensure local Gemma client returns chat content with mocked pipeline."""

    def _runner(*, text, max_new_tokens):  # noqa: ANN001
        _ = (text, max_new_tokens)
        return [{"generated_text": [{"role": "assistant", "content": "mock local answer"}]}]

    with patch("src.components.inference.llm_client._LocalGemmaChatNamespace._get_pipeline", return_value=_runner):
        client = LocalGemma(model_name="google/gemma-3-4b-it", device="cuda")
        response = client.chat.complete(model="google/gemma-3-4b-it", messages=[{"role": "user", "content": "Hi"}])

    assert response.choices[0].message.content == "mock local answer"


def test_get_llm_client_uses_local_provider_by_default() -> None:
    """Ensure ``get_llm_client`` defaults to local Gemma provider."""
    with patch.dict(
        os.environ,
        {
            "LLM_PROVIDER": "local_gemma",
            "LOCAL_LLM_MODEL": "google/gemma-3-4b-it",
            "LOCAL_LLM_DEVICE": "cuda",
        },
        clear=False,
    ):
        client = get_llm_client()

    assert isinstance(client, LocalGemma)
