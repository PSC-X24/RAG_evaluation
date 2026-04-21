"""Centralized LLM client with Azure-first, Mistral-fallback routing.

Provides :class:`LLMClient`, a **drop-in replacement** for the
``mistralai.Mistral`` client.  Every consumer can keep calling::

    resp = client.chat.complete(model=..., messages=...)
    content = resp.choices[0].message.content

    resp = client.embeddings.create(model=..., inputs=...)
    embedding = resp.data[0].embedding

Routing rules
-------------
* **Chat completions** are sent to the Azure endpoint first.  If the call
  fails for any reason the request is transparently retried against the
  Mistral API.
* **Embeddings** are routed through the centralized embedding client
  (Azure Cohere first, local SentenceTransformer fallback).

Also provides :class:`LLMPipelineWrapper`, a thin callable wrapper used
by the ``e2graph_rag`` pipeline package, and :func:`get_default_llm` factory.

Configuration
-------------
All credentials are read from environment variables (loaded via
``python-dotenv``).  At least the Mistral key **or** the Azure pair must
be present:

* ``AZURE_MISTRALAI_API_ENDPOINT`` / ``AZURE_MISTRALAI_API_KEY`` /
  ``AZURE_MISTRALAI_MODEL``  — Azure-hosted Mistral chat model.
* ``MISTRAL_API_KEY``  — Official Mistral API (fallback for chat).
* ``AZURE_COHERE_API_ENDPOINT`` / ``COHERE_API_KEY`` /
  ``AZURE_COHERE_MODEL``  — Azure-hosted Cohere embeddings.
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from time import sleep

import requests
from dotenv import load_dotenv
from mistralai.client import Mistral

from src.utils.inference import RateLimiter

# ---------------------------------------------------------------------------
# Chat response dataclasses
# ---------------------------------------------------------------------------


@dataclass
class _Message:
    content: str | None


@dataclass
class _Choice:
    message: _Message


@dataclass
class _ChatResponse:
    choices: list[_Choice]


# ---------------------------------------------------------------------------
# Chat namespace (Azure → Mistral routing)
# ---------------------------------------------------------------------------


class _ChatNamespace:
    """Exposes ``complete(model=..., messages=..., **kw)``."""

    def __init__(
        self,
        azure_endpoint: str | None,
        azure_api_key: str | None,
        azure_model: str | None,
        mistral_client: Mistral | None,
        rate_limiter: RateLimiter | None = None,
    ) -> None:
        self._azure_endpoint = azure_endpoint
        self._azure_api_key = azure_api_key
        self._azure_model = azure_model
        self._mistral = mistral_client
        self._rate_limiter = self._create_rate_limiter()

    @staticmethod
    def _create_rate_limiter() -> RateLimiter:
        max_calls_env = os.getenv("LLM_CLIENT_MAX_CALLS_PER_SECOND")
        max_calls_per_second = float(max_calls_env) if max_calls_env else 0.3
        return RateLimiter(max_calls_per_second=max_calls_per_second)

    def complete(self, *, model: str, messages: list[dict], **kwargs):
        """Route chat completion: Azure first, Mistral fallback."""
        azure_available = bool(self._azure_endpoint and self._azure_api_key)

        if azure_available:
            last_exc: Exception | None = None
            for attempt in range(1, 7):
                try:
                    return self._azure_complete(messages=messages, **kwargs)
                except Exception as exc:
                    last_exc = exc
                    sleep(0.5)
                    continue

            raise RuntimeError(f"Azure chat completion failed after {attempt} attempts: {last_exc}") from last_exc
        else:
            raise RuntimeError("Azure credentials not configured for chat completion.")

    def _azure_complete(self, *, messages: list[dict], **kwargs) -> _ChatResponse:
        url = f"{self._azure_endpoint}/v1/chat/completions"
        headers = {
            "Content-Type": "application/json",
            "Authorization": f"Bearer {self._azure_api_key}",
        }
        payload: dict = {
            "messages": messages,
            "max_tokens": kwargs.pop("max_tokens", 8192),
        }
        if self._azure_model:
            payload["model"] = self._azure_model
        if kwargs.get("temperature") is not None:
            payload["temperature"] = kwargs.pop("temperature")

        self._rate_limiter.wait_if_needed()
        resp = requests.post(url, headers=headers, json=payload, timeout=120)
        resp.raise_for_status()
        data = resp.json()

        content: str | None = data["choices"][0]["message"]["content"]
        return _ChatResponse(choices=[_Choice(message=_Message(content=content))])


# ---------------------------------------------------------------------------
# Embeddings namespace (delegates to embedding_client)
# ---------------------------------------------------------------------------


@dataclass
class _EmbeddingItem:
    embedding: list[float] | None


@dataclass
class _EmbeddingResponse:
    data: list[_EmbeddingItem]


class _EmbeddingsNamespace:
    """Exposes ``create(model=..., inputs=...)``.

    Routes through the centralized :class:`EmbeddingClient` (Azure Cohere
    first, local SentenceTransformer fallback).
    """

    def __init__(self) -> None:
        self._embedder = None  # lazy import to avoid circular deps

    def create(self, *, model: str, inputs: list[str]) -> _EmbeddingResponse:
        if self._embedder is None:
            from src.components.embedding.embedding_client import get_embedder

            self._embedder = get_embedder()
        embeddings = self._embedder.embed_batch(inputs)
        return _EmbeddingResponse(data=[_EmbeddingItem(embedding=e) for e in embeddings])


# ---------------------------------------------------------------------------
# LLMClient
# ---------------------------------------------------------------------------


class LLMClient:
    """Provider-agnostic LLM client with Azure-first routing.

    Typical usage::

        from src.components.inference.llm_client import get_llm_client

        client = get_llm_client()
        resp = client.chat.complete(model="mistral-medium", messages=[...])
        print(resp.choices[0].message.content)
    """

    def __init__(
        self,
        *,
        azure_endpoint: str | None = None,
        azure_api_key: str | None = None,
        azure_model: str | None = None,
        mistral_api_key: str | None = None,
        rate_limiter: RateLimiter | None = None,
    ) -> None:
        mistral = Mistral(api_key=mistral_api_key) if mistral_api_key else None
        self.chat = _ChatNamespace(azure_endpoint, azure_api_key, azure_model, mistral, rate_limiter=rate_limiter)
        self.embeddings = _EmbeddingsNamespace()


# Backward-compatible alias
FallbackLLMClient = LLMClient


# ---------------------------------------------------------------------------
# Factory
# ---------------------------------------------------------------------------


def get_llm_client() -> LLMClient:
    """Build an :class:`LLMClient` from environment variables.

    Environment variables (set directly or via a ``.env`` file):

    * ``AZURE_MISTRALAI_API_ENDPOINT``
    * ``AZURE_MISTRALAI_API_KEY``
    * ``AZURE_MISTRALAI_MODEL``
    * ``MISTRAL_API_KEY``
    """
    load_dotenv()

    azure_endpoint = os.getenv("AZURE_MISTRALAI_API_ENDPOINT")
    azure_api_key = os.getenv("AZURE_MISTRALAI_API_KEY")
    azure_model = os.getenv("AZURE_MISTRALAI_MODEL")
    mistral_api_key = os.getenv("MISTRAL_API_KEY")

    if not (azure_endpoint and azure_api_key) and not mistral_api_key:
        raise ValueError(
            "No LLM credentials found. Set AZURE_MISTRALAI_API_ENDPOINT + "
            "AZURE_MISTRALAI_API_KEY and/or MISTRAL_API_KEY in your "
            "environment or .env file."
        )

    return LLMClient(
        azure_endpoint=azure_endpoint,
        azure_api_key=azure_api_key,
        azure_model=azure_model,
        mistral_api_key=mistral_api_key,
    )


# ---------------------------------------------------------------------------
# LLMPipelineWrapper  (merged from the former llm.py)
# ---------------------------------------------------------------------------


class LLMPipelineWrapper:
    """Callable wrapper around :class:`LLMClient` for pipeline use.

    Can be used as a function (``wrapper(prompt)``) returning a
    HuggingFace-style ``[{"generated_text": ...}]`` list, or via
    :meth:`send_request` for the raw content string.
    """

    def __init__(
        self,
        client: LLMClient,
        model: str,
        rate_limiter: RateLimiter | None = None,
    ):
        self.client = client
        self.model = model
        self.rate_limiter = self._create_rate_limiter()

    @staticmethod
    def _create_rate_limiter() -> RateLimiter:
        max_calls_per_second = 0.5
        return RateLimiter(max_calls_per_second=max_calls_per_second)

    def __call__(self, prompt: str):
        content = self.send_request(prompt)
        return [{"generated_text": f"{prompt}{content}"}]

    def send_request(self, prompt: str, retries_left: int = 15) -> str:
        self.rate_limiter.wait_if_needed()
        try:
            response = self.client.chat.complete(
                model=self.model,
                messages=[{"role": "user", "content": prompt}],
            )
        except Exception as e:
            if retries_left > 0:
                sleep(2 ** ((20 - retries_left) / 2))  # Exponential backoff: 0.1s, 0.2s, ..., 1s
                print(f"[WARNING]: LLM call failed with error: {e}. Retrying... ({retries_left} retries left)")
                return self.send_request(prompt, retries_left - 1)
            else:
                print("Max retries reached in LLM call. Raising exception.")
                raise e
        print(f"[DEBUG]: LLM response received correctly after {10 - retries_left} retries.")
        return str(response.choices[0].message.content)


# Backward-compatible aliases
MistralPipelineWrapper = LLMPipelineWrapper


def get_default_llm() -> LLMPipelineWrapper:
    """Build a default :class:`LLMPipelineWrapper` (mistral-medium model)."""
    return LLMPipelineWrapper(get_llm_client(), "mistral-medium")


# Backward-compatible alias
llm_mistral_medium = get_default_llm
