"""Azure/Mistral chat client implementation."""

from __future__ import annotations

from time import sleep

import requests
from mistralai.client import Mistral
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry

from src.core.architecture.llm_client import LLMClientBase
from src.core.models.inference import ChatResponse, Choice, Message

from .embedding_namespace import _EmbeddingsNamespace


class _ChatNamespace:
    """Exposes ``complete(model=..., messages=..., **kw)`` for Azure chat."""

    def __init__(
        self,
        azure_endpoint: str | None,
        azure_api_key: str | None,
        azure_model: str | None,
        mistral_client: Mistral | None,
    ) -> None:
        self._azure_endpoint = azure_endpoint
        self._azure_api_key = azure_api_key
        self._azure_model = azure_model
        self._mistral = mistral_client
        
        # Initialize persistent session with connection pooling and retry logic
        # This prevents DNS resolution errors and connection exhaustion at high batch sizes
        self._session = requests.Session()
        retry_strategy = Retry(
            total=3,
            connect=3,
            backoff_factor=0.5,
            status_forcelist=[429, 500, 502, 503, 504]
        )
        adapter = HTTPAdapter(max_retries=retry_strategy, pool_connections=20, pool_maxsize=20)
        self._session.mount('https://', adapter)

    def complete(self, *, model: str, messages: list[dict], **kwargs):
        _ = model
        azure_available = bool(self._azure_endpoint and self._azure_api_key)
        if not azure_available:
            raise RuntimeError("Azure credentials not configured for chat completion.")

        max_attempts = 8
        last_exc: Exception | None = None
        for attempt in range(1, max_attempts + 1):
            try:
                return self._azure_complete(messages=messages, **kwargs)
            except Exception as exc:
                last_exc = exc
                if attempt < max_attempts:
                    sleep(self._retry_delay_seconds(exc, attempt))
                    continue
                break
        raise RuntimeError(f"Azure chat completion failed after {attempt} attempts: {last_exc}") from last_exc

    @staticmethod
    def _retry_delay_seconds(exc: Exception, attempt: int) -> float:
        """Return retry delay in seconds, honoring Azure rate-limit hints.

        Args:
            exc: Exception raised by the previous request.
            attempt: Current retry attempt number (1-indexed).

        Returns:
            Delay in seconds before the next retry.
        """
        default_backoff = min(30.0, 1.5**attempt)
        if not isinstance(exc, requests.HTTPError):
            return default_backoff
        response = exc.response
        if response is None or response.status_code != 429:
            return default_backoff

        retry_after_header = response.headers.get("Retry-After")
        if retry_after_header is None:
            return default_backoff
        try:
            retry_after_seconds = float(retry_after_header)
        except ValueError:
            return default_backoff
        return max(0.5, min(60.0, retry_after_seconds))

    def _azure_complete(self, *, messages: list[dict], **kwargs) -> ChatResponse:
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

        resp = self._session.post(url, headers=headers, json=payload, timeout=120)
        resp.raise_for_status()
        data = resp.json()
        content: str | None = data["choices"][0]["message"]["content"]
        return ChatResponse(choices=[Choice(message=Message(content=content))])


class MistralAzure(LLMClientBase):
    """Provider-agnostic wrapper for Azure/Mistral-style client shape."""

    def __init__(
        self,
        *,
        azure_endpoint: str | None = None,
        azure_api_key: str | None = None,
        azure_model: str | None = None,
        mistral_api_key: str | None = None,
    ) -> None:
        mistral = Mistral(api_key=mistral_api_key) if mistral_api_key else None
        self.chat = _ChatNamespace(azure_endpoint, azure_api_key, azure_model, mistral)
        self.embeddings = _EmbeddingsNamespace()
