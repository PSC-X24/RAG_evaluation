"""Centralized LLM client facade with provider-specific implementations."""

from __future__ import annotations

import os
from dataclasses import dataclass
from time import sleep, time

from dotenv import load_dotenv
from .azure_mistral_client import MistralAzure
from .local_gemma_client import LocalGemma


# ---------------------------------------------------------------------------
# Factory
# ---------------------------------------------------------------------------


def get_llm_client() -> MistralAzure | LocalGemma:
    """Build an LLM client from environment variables.

    Environment variables (set directly or via a ``.env`` file):

    * ``LLM_PROVIDER``: ``local_gemma`` (default), ``azure``.
    * ``LOCAL_LLM_MODEL`` / ``LOCAL_LLM_DEVICE`` for local Gemma.
    * ``AZURE_MISTRALAI_API_ENDPOINT``
    * ``AZURE_MISTRALAI_API_KEY``
    * ``AZURE_MISTRALAI_MODEL``
    * ``MISTRAL_API_KEY``
    """
    load_dotenv()
    provider = (os.getenv("LLM_PROVIDER") or "local_gemma").strip().lower()

    if provider in {"local", "local_gemma", "gemma"}:
        local_model = os.getenv("LOCAL_LLM_MODEL") or "google/gemma-3-4b-it"
        local_device = os.getenv("LOCAL_LLM_DEVICE") or "cuda"
        print(f"Using local LLM provider with model: {local_model}")
        return LocalGemma(model_name=local_model, device=local_device)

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

    return MistralAzure(
        azure_endpoint=azure_endpoint,
        azure_api_key=azure_api_key,
        azure_model=azure_model,
        mistral_api_key=mistral_api_key,
    )


# ---------------------------------------------------------------------------
# LLMPipelineWrapper  (merged from the former llm.py)
# ---------------------------------------------------------------------------


class LLMPipelineWrapper:
    """Callable wrapper around provider clients for pipeline use.

    Can be used as a function (``wrapper(prompt)``) returning a
    HuggingFace-style ``[{"generated_text": ...}]`` list, or via
    :meth:`send_request` for the raw content string.
    """

    last_query_time = time()

    def __init__(self, client: MistralAzure | LocalGemma, model: str, rate_limiter: RateLimiter = None):
        self.client = client
        self.model = model
        self.rate_limiter = rate_limiter or self._create_rate_limiter()

    @staticmethod
    def _create_rate_limiter() -> RateLimiter:
        max_calls_per_second = 0.5
        return RateLimiter(max_calls_per_second=max_calls_per_second)

    def __call__(self, prompt: str):
        content = self.send_request(prompt)
        return [{"generated_text": f"{prompt}{content}"}]

    def send_request(self, prompt: str, retries_left: int = 10) -> str:
        self.rate_limiter.wait_if_needed()
        try:
            response = self.client.chat.complete(
                model=self.model,
                messages=[{"role": "user", "content": prompt}],
            )
        except Exception as e:
            if retries_left > 0:
                return self.send_request(prompt, retries_left - 1)
            else:
                print("Max retries reached in LLM call. Raising exception.")
                raise e
        return str(response.choices[0].message.content)


def get_default_llm() -> LLMPipelineWrapper:
    """Build a default :class:`LLMPipelineWrapper` from env/local defaults."""
    default_model = os.getenv("LOCAL_LLM_MODEL") or os.getenv("AZURE_MISTRALAI_MODEL") or "google/gemma-3-4b-it"
    return LLMPipelineWrapper(get_llm_client(), default_model)

