"""Centralized LLM client facade with provider-specific implementations."""

from __future__ import annotations

import logging
import os
import time

from dotenv import load_dotenv

from src.utils.inference import RateLimiter

from .azure_mistral_client import MistralAzure
from .local_gemma_client import LocalGemma, _LocalGemmaChatNamespace

logger = logging.getLogger(__name__)

# use a global cache for model so that we do not load them twice
_CACHED_LLM_CLIENT: MistralAzure | LocalGemma | None = None
_CACHED_PROVIDER: str | None = None


# ---------------------------------------------------------------------------
# Factory
# ---------------------------------------------------------------------------


def get_llm_client(verbose: bool = False) -> MistralAzure | LocalGemma:
    """Build an LLM client from environment variables.

    Environment variables (set directly or via a ``.env`` file):

    * ``LLM_PROVIDER``: ``local_gemma`` (default), ``azure``.
    * ``LOCAL_LLM_MODEL`` / ``LOCAL_LLM_DEVICE`` for local Gemma.
    * ``AZURE_MISTRALAI_API_ENDPOINT``
    * ``AZURE_MISTRALAI_API_KEY``
    * ``AZURE_MISTRALAI_MODEL``
    * ``MISTRAL_API_KEY``
    """
    global _CACHED_LLM_CLIENT, _CACHED_PROVIDER

    load_dotenv()
    provider = (os.getenv("LLM_PROVIDER") or "local_gemma").strip().lower()

    if provider in {"local", "local_gemma", "gemma"}:
        if _CACHED_LLM_CLIENT is not None and _CACHED_PROVIDER == provider:
            return _CACHED_LLM_CLIENT
        local_model = os.getenv("LOCAL_LLM_MODEL") or "google/gemma-3-4b-it"
        local_device = os.getenv("LOCAL_LLM_DEVICE") or "cuda"
        if verbose:
            print(f"Using local LLM provider with model: {local_model}")
        _CACHED_LLM_CLIENT = LocalGemma(model_name=local_model, device=local_device)
        _CACHED_PROVIDER = provider
        return _CACHED_LLM_CLIENT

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

    if _CACHED_LLM_CLIENT is not None and _CACHED_PROVIDER == provider:
        return _CACHED_LLM_CLIENT

    _CACHED_LLM_CLIENT = MistralAzure(
        azure_endpoint=azure_endpoint,
        azure_api_key=azure_api_key,
        azure_model=azure_model,
        mistral_api_key=mistral_api_key,
    )
    _CACHED_PROVIDER = provider
    return _CACHED_LLM_CLIENT


# ---------------------------------------------------------------------------
# LLMPipelineWrapper  (merged from the former llm.py)
# ---------------------------------------------------------------------------


class LLMPipelineWrapper:
    """Callable wrapper around provider clients for pipeline use.

    Can be used as a function (``wrapper(prompt)``) returning a
    HuggingFace-style ``[{"generated_text": ...}]`` list, or via
    :meth:`send_request` for the raw content string.
    """

    last_query_time = time.time()

    def __init__(
        self,
        client: MistralAzure | LocalGemma,
        model: str,
        rate_limiter: RateLimiter = None,
        verbose: bool = False,
    ):
        self.client = client
        self.model = model
        self.rate_limiter = rate_limiter or self._create_rate_limiter()
        self.verbose = verbose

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
                # Brief backoff avoids hammering GPU drivers after OOM/transient CUDA errors.
                time.sleep(0.2 * (11 - retries_left))
                if self.verbose:
                    logger.warning(
                        "LLM call failed (%s), retrying (%d left): %s",
                        type(e).__name__,
                        retries_left - 1,
                        e,
                    )
                return self.send_request(prompt, retries_left - 1)
            logger.error(
                "LLM call failed after retries (last error: %s: %s). "
                "With local Gemma, concurrent summarization workers share one pipeline; "
                "inference is serialized in LocalGemma.complete — if errors persist, check VRAM/long prompts.",
                type(e).__name__,
                e,
                exc_info=True,
            )
            if self.verbose:
                print("Max retries reached in LLM call. Raising exception.")
            raise RuntimeError(f"LLM inference failed after retries: {e}") from e
        return str(response.choices[0].message.content)


def get_default_llm(verbose: bool = False) -> LLMPipelineWrapper:
    """Build a default :class:`LLMPipelineWrapper` from env/local defaults."""
    default_model = os.getenv("LOCAL_LLM_MODEL") or os.getenv("AZURE_MISTRALAI_MODEL") or "google/gemma-3-4b-it"
    return LLMPipelineWrapper(get_llm_client(verbose=verbose), default_model, verbose=verbose)


__all__ = [
    "LLMPipelineWrapper",
    "LocalGemma",
    "MistralAzure",
    "get_default_llm",
    "get_llm_client",
    "_LocalGemmaChatNamespace",
]
