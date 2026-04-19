"""Local Gemma chat client implementation."""

from __future__ import annotations

import threading
import warnings
from typing import Any

from src.core.architecture.llm_client import LLMClientBase
from src.core.models.inference import ChatResponse, Choice, Message

from .embedding_namespace import _EmbeddingsNamespace


class _LocalGemmaChatNamespace:
    """Chat namespace backed by a local Transformers Gemma pipeline."""

    _GLOBAL_PIPELINES: dict[tuple[str, str], Any] = {}
    _GLOBAL_PIPELINES_LOCK = threading.Lock()
    # Transformers GPU pipelines are not safe for concurrent forward passes; E2Graph
    # summarization uses ThreadPoolExecutor, so all generation must be serialized.
    _INFERENCE_LOCK = threading.Lock()

    def __init__(self, model_name: str, device: str = "cuda") -> None:
        self._model_name = model_name
        self._device = device
        self._pipeline = None
        self._pipeline_lock = threading.Lock()

    def _get_pipeline(self):
        key = (self._model_name, self._device)
        if self._pipeline is not None:
            return self._pipeline
        if key in self._GLOBAL_PIPELINES:
            self._pipeline = self._GLOBAL_PIPELINES[key]
            return self._pipeline
        with self._pipeline_lock:
            if self._pipeline is not None:
                return self._pipeline
            if key in self._GLOBAL_PIPELINES:
                self._pipeline = self._GLOBAL_PIPELINES[key]
                return self._pipeline
            import torch
            from transformers import pipeline

            with warnings.catch_warnings():
                # transformers can still emit this warning for Gemma image-text pipelines
                # even when use_fast=True is passed; suppress this known noisy warning.
                warnings.filterwarnings(
                    "ignore",
                    message=r"Using a slow image processor as `use_fast` is unset.*",
                    category=Warning,
                )
                # transformers warns when calling pipelines one-by-one on GPU; expected here.
                warnings.filterwarnings(
                    "ignore",
                    message=r"You seem to be using the pipelines sequentially on GPU.*",
                    category=Warning,
                )
                self._pipeline = pipeline(
                    "image-text-to-text",
                    model=self._model_name,
                    device=self._device,
                    dtype=torch.bfloat16,
                    use_fast=True,
                )
            with self._GLOBAL_PIPELINES_LOCK:
                self._GLOBAL_PIPELINES[key] = self._pipeline
        return self._pipeline

    @staticmethod
    def _normalize_messages(messages: list[dict[str, Any]]) -> list[dict[str, Any]]:
        normalized: list[dict[str, Any]] = []
        for message in messages:
            role = str(message.get("role", "user"))
            content = message.get("content", "")
            if isinstance(content, str):
                normalized_content: list[dict[str, str]] = [{"type": "text", "text": content}]
            elif isinstance(content, list):
                normalized_content = content
            else:
                normalized_content = [{"type": "text", "text": str(content)}]
            normalized.append({"role": role, "content": normalized_content})
        return normalized

    def complete(self, *, model: str, messages: list[dict], **kwargs) -> ChatResponse:
        _ = model
        max_new_tokens = int(kwargs.get("max_tokens") or kwargs.get("max_new_tokens") or 256)
        with self._INFERENCE_LOCK:
            pipe = self._get_pipeline()
            formatted_messages = self._normalize_messages(messages)
            with warnings.catch_warnings():
                warnings.filterwarnings(
                    "ignore",
                    message=r"You seem to be using the pipelines sequentially on GPU.*",
                    category=Warning,
                )
                outputs = pipe(text=formatted_messages, max_new_tokens=max_new_tokens)
            generated = outputs[0]["generated_text"]
            if isinstance(generated, list) and generated:
                last = generated[-1]
                if isinstance(last, dict):
                    content = str(last.get("content", ""))
                else:
                    content = str(last)
            else:
                content = str(generated)
        return ChatResponse(choices=[Choice(message=Message(content=content))])


class LocalGemma(LLMClientBase):
    """Local LLM client using Gemma via Transformers pipeline."""

    def __init__(self, *, model_name: str = "google/gemma-3-4b-it", device: str = "cuda") -> None:
        self.chat = _LocalGemmaChatNamespace(model_name=model_name, device=device)
        self.embeddings = _EmbeddingsNamespace()
