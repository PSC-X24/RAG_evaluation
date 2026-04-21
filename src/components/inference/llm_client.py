"""Local LLM client targeting an OpenAI-compatible server.

The model is expected to be served locally (e.g. ``transformers serve``,
``vllm``, ``sglang`` or ``llama.cpp``'s ``llama-server``) and exposes an
OpenAI-style HTTP API at ``OPENAI_BASE_URL`` (default ``http://localhost:8000/v1``).

All Azure / Mistral remote routing has been removed. Every call goes to
the local endpoint; no batching is performed -- requests run sequentially.

Configuration (via environment variables, loadable from ``.env``):

* ``OPENAI_BASE_URL`` -- server URL (default ``http://localhost:8000/v1``).
* ``OPENAI_API_KEY``  -- typically ``EMPTY`` for local servers (default ``EMPTY``).
* ``LLM_MODEL``       -- model id sent in the ``model`` field (default
                         ``Qwen/Qwen3.5-9B``).
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from time import sleep

from dotenv import load_dotenv
from openai import OpenAI

DEFAULT_BASE_URL = "http://localhost:8000/v1"
DEFAULT_API_KEY = "EMPTY"
DEFAULT_MODEL = "Qwen/Qwen3.5-9B"


@dataclass
class _Message:
    content: str | None


@dataclass
class _Choice:
    message: _Message


@dataclass
class _ChatResponse:
    choices: list[_Choice]


class _ChatNamespace:
    """Thin wrapper exposing ``complete(model=..., messages=..., **kw)``."""

    def __init__(self, client: OpenAI, default_model: str) -> None:
        self._client = client
        self._default_model = default_model

    def complete(self, *, model: str | None = None, messages: list[dict], **kwargs):
        """Call the local OpenAI-compatible chat endpoint."""
        resolved_model = model or self._default_model
        # Recommended "instruct/non-thinking" defaults from the Qwen3.5 model card.
        payload: dict = {
            "model": resolved_model,
            "messages": messages,
            "max_tokens": kwargs.pop("max_tokens", 32768),
            "temperature": kwargs.pop("temperature", 0.7),
            "top_p": kwargs.pop("top_p", 0.8),
            "presence_penalty": kwargs.pop("presence_penalty", 1.5),
        }
        extra_body = kwargs.pop("extra_body", None)
        if extra_body:
            payload["extra_body"] = extra_body
        # Drop any other provider-specific kwargs silently; local server rejects unknowns.
        resp = self._client.chat.completions.create(**payload)
        content = resp.choices[0].message.content if resp.choices else None
        return _ChatResponse(choices=[_Choice(message=_Message(content=content))])


class LLMClient:
    """Provider-agnostic client wrapping a local OpenAI-compatible server."""

    def __init__(
        self,
        *,
        base_url: str | None = None,
        api_key: str | None = None,
        model: str | None = None,
    ) -> None:
        load_dotenv()
        resolved_base = base_url or os.getenv("OPENAI_BASE_URL") or DEFAULT_BASE_URL
        resolved_key = api_key or os.getenv("OPENAI_API_KEY") or DEFAULT_API_KEY
        resolved_model = model or os.getenv("LLM_MODEL") or DEFAULT_MODEL
        self._openai = OpenAI(base_url=resolved_base, api_key=resolved_key)
        self.model = resolved_model
        self.base_url = resolved_base
        self.chat = _ChatNamespace(self._openai, resolved_model)


def get_llm_client() -> LLMClient:
    """Build a :class:`LLMClient` from environment variables (or defaults)."""
    return LLMClient()


class LLMPipelineWrapper:
    """Callable wrapper around :class:`LLMClient` for pipeline use.

    ``wrapper(prompt)`` returns a HuggingFace-style ``[{"generated_text": ...}]``
    list, so it stays a drop-in for the places that previously consumed the
    transformers pipeline output.
    """

    def __init__(self, client: LLMClient, model: str | None = None):
        self.client = client
        self.model = model or client.model

    def __call__(self, prompt: str):
        content = self.send_request(prompt)
        return [{"generated_text": f"{prompt}{content}"}]

    def send_request(self, prompt: str, retries_left: int = 3) -> str:
        try:
            response = self.client.chat.complete(
                model=self.model,
                messages=[{"role": "user", "content": prompt}],
            )
        except Exception as e:
            if retries_left > 0:
                sleep(0.3)
                print(f"[WARNING]: Local LLM call failed: {e}. Retrying... ({retries_left} retries left)")
                return self.send_request(prompt, retries_left - 1)
            raise
        content = response.choices[0].message.content
        return str(content) if content is not None else ""


def get_default_llm() -> LLMPipelineWrapper:
    """Build a default :class:`LLMPipelineWrapper` bound to the local model."""
    return LLMPipelineWrapper(get_llm_client())
