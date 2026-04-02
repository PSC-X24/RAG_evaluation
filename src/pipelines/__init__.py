"""Module defining all the RAG implementations."""

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from .denseRAG import MistralRAG

__all__ = [
    "MistralRAG",
]


def __getattr__(name: str):
    if name == "MistralRAG":
        from .denseRAG import MistralRAG

        return MistralRAG
    raise AttributeError(f"module '{__name__}' has no attribute '{name}'")
