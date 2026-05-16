"""Tests for SymmetricCohereEmbedding."""

from __future__ import annotations

from unittest.mock import MagicMock

from src.components.embedding.symmetric_cohere_embedding import SymmetricCohereEmbedding


def test_embed_forces_text_input_type() -> None:
    base = MagicMock()
    sym = SymmetricCohereEmbedding(base)
    sym.embed("hello", input_type="search_query")
    base.embed.assert_called_once_with("hello", input_type="text")


def test_embed_default_input_type_is_text() -> None:
    base = MagicMock()
    sym = SymmetricCohereEmbedding(base)
    sym.embed("hello")
    base.embed.assert_called_once_with("hello", input_type="text")


def test_embed_batch_forces_text_input_type() -> None:
    base = MagicMock()
    sym = SymmetricCohereEmbedding(base)
    sym.embed_batch(["a", "b"], input_type="search_document")
    base.embed_batch.assert_called_once_with(["a", "b"], batch_size=32, input_type="text")


def test_embed_batch_passes_batch_size() -> None:
    base = MagicMock()
    sym = SymmetricCohereEmbedding(base)
    sym.embed_batch(["a"], batch_size=8)
    base.embed_batch.assert_called_once_with(["a"], batch_size=8, input_type="text")
