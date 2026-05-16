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
        # This prevents DNS resolution errors and connection exhaustion at high batch sizes.
        # 429 is intentionally excluded: the application layer in complete() handles it
        # with a long backoff (60s+). Letting urllib3 retry 429 silently would bypass
        # the rate limiter and worsen the burst.
        self._session = requests.Session()
        retry_strategy = Retry(
            total=3,
            connect=3,
            backoff_factor=1.0,
            status_forcelist=[500, 502, 503, 504],
        )
        adapter = HTTPAdapter(max_retries=retry_strategy, pool_connections=20, pool_maxsize=20)
        self._session.mount("https://", adapter)

    def complete(self, *, model: str, messages: list[dict], **kwargs):
        _ = model
        azure_available = bool(self._azure_endpoint and self._azure_api_key)
        if not azure_available:
            raise RuntimeError("Azure credentials not configured for chat completion.")

        last_exc: Exception | None = None
        for attempt in range(1, 4):  # 3 attempts
            try:
                return self._azure_complete(messages=messages, **kwargs)
            except Exception as exc:
                last_exc = exc
                if attempt < 3:
                    # 429: wait for Azure rate-limit window to reset (60s per attempt).
                    # 5xx transient server errors: give the endpoint time to recover (30s per attempt).
                    # Other errors: short retry (0.5s, 1.0s).
                    exc_str = str(exc)
                    if "429" in exc_str:
                        wait = 60.0 * attempt
                    elif any(c in exc_str for c in ("500", "502", "503", "504")):
                        wait = 30.0 * attempt
                    else:
                        wait = 0.5 * attempt
                    sleep(wait)
        raise RuntimeError(f"Azure chat completion failed after 3 attempts: {last_exc}") from last_exc

    def _azure_complete(self, *, messages: list[dict], **kwargs) -> ChatResponse:
        url = f"{self._azure_endpoint}/v1/chat/completions"
        headers = {
            "Content-Type": "application/json",
            "Authorization": f"Bearer {self._azure_api_key}",
        }
        timeout = kwargs.pop("timeout", 300)
        payload: dict = {
            "messages": messages,
            "max_tokens": kwargs.pop("max_tokens", 8192),
        }
        if self._azure_model:
            payload["model"] = self._azure_model
        if kwargs.get("temperature") is not None:
            payload["temperature"] = kwargs.pop("temperature")

        resp = self._session.post(url, headers=headers, json=payload, timeout=timeout)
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
