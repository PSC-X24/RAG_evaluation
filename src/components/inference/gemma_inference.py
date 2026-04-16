"""Inference module specialized for local Gemma generation."""

from __future__ import annotations

from .mistral_inference import MistralInference


class GemmaInference(MistralInference):
    """Inference wrapper using local Gemma model by default."""

    def __init__(
        self,
        model: str = "google/gemma-3-4b-it",
        max_retries: int = 3,
        max_calls_per_second: float = 0.5,
    ):
        super().__init__(model=model, max_retries=max_retries, max_calls_per_second=max_calls_per_second)


__all__ = ["GemmaInference"]
