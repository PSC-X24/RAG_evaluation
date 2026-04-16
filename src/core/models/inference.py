"""Shared inference response models used across providers."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass
class Message:
    """Chat message payload returned by provider responses."""

    content: str | None


@dataclass
class Choice:
    """Single generation choice from chat completion."""

    message: Message


@dataclass
class ChatResponse:
    """Provider-agnostic chat completion response."""

    choices: list[Choice]


@dataclass
class EmbeddingItem:
    """Single embedding vector entry."""

    embedding: list[float] | None


@dataclass
class EmbeddingResponse:
    """Provider-agnostic embedding response."""

    data: list[EmbeddingItem]
