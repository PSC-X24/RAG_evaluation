"""Abstract interfaces for provider LLM clients."""

from __future__ import annotations

from abc import ABC, abstractmethod

from src.core.models.inference import ChatResponse, EmbeddingResponse


class ChatNamespace(ABC):
    """Abstract chat namespace shared by provider clients."""

    @abstractmethod
    def complete(self, *, model: str, messages: list[dict], **kwargs) -> ChatResponse:
        """Create chat completion response."""


class EmbeddingsNamespace(ABC):
    """Abstract embeddings namespace shared by provider clients."""

    @abstractmethod
    def create(self, *, model: str, inputs: list[str]) -> EmbeddingResponse:
        """Create embedding response."""


class LLMClientBase(ABC):
    """Abstract base for concrete LLM providers."""

    chat: ChatNamespace
    embeddings: EmbeddingsNamespace
