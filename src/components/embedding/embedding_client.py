"""Embedding client facade with provider-specific implementations."""

from __future__ import annotations

import os

import numpy as np
from dotenv import load_dotenv
from sentence_transformers import SentenceTransformer

from src.core.architecture.embedding import EmbeddingClientBase

from .azure_embedding_client import AzureCohereEmbedding
from .local_gemma_embedding_client import LocalGemmaEmbedding


class EmbeddingClient(EmbeddingClientBase):
    """Backward-compatible embedding client with Azure-first routing."""

    def __init__(
        self,
        *,
        enforce_azure: bool = False,
        azure_endpoint: str | None = None,
        azure_api_key: str | None = None,
        azure_model: str | None = None,
        fallback_model_name: str = "sentence-transformers/all-MiniLM-L6-v2",
        **_: object,
    ) -> None:
        self._providers: list[object] = []
        if azure_endpoint and azure_api_key:
            self._providers.append(AzureCohereEmbedding(endpoint=azure_endpoint, api_key=azure_api_key, model=azure_model))
        elif enforce_azure:
            raise ValueError("Azure Cohere configuration is incomplete but enforce_azure is True.")
        self._providers.append(LocalEmbeddingClient(model_name=fallback_model_name))

    def embed(self, text: str, input_type: str = "search_query", to_cache: bool = True) -> list[float]:
        return self.embed_batch([text], batch_size=1, input_type=input_type, to_cache=to_cache)[0]

    def embed_batch(
        self,
        texts: list[str],
        batch_size: int = 32,
        input_type: str = "search_document",
        to_cache: bool = True,
    ) -> list[list[float]]:
        if not texts:
            return []
        last_exc: Exception | None = None
        for provider in self._providers:
            try:
                if isinstance(provider, AzureCohereEmbedding):
                    return provider.embed_batch(texts, batch_size=batch_size, input_type=input_type)
                if isinstance(provider, LocalEmbeddingClient):
                    return provider.embed_batch(texts, batch_size=batch_size, input_type=input_type)
            except Exception as exc:
                last_exc = exc
                continue
        if last_exc is not None:
            raise last_exc
        raise RuntimeError("No embedding provider configured.")

    def encode(
        self,
        texts: str | list[str],
        batch_size: int = 16,
        input_type: str | None = None,
    ) -> np.ndarray:
        resolved_type = input_type or ("search_query" if isinstance(texts, str) else "search_document")
        if isinstance(texts, str):
            return np.array(self.embed(texts, input_type=resolved_type), dtype=np.float32)
        return np.array(self.embed_batch(texts, batch_size=batch_size, input_type=resolved_type), dtype=np.float32)


def get_embedder(verbose: bool = False) -> EmbeddingClient:
    """Build an embedding client from environment variables."""
    load_dotenv()
    embedding_provider = (os.getenv("EMBEDDING_PROVIDER") or "local_gemma").strip().lower()
    local_model = os.getenv("LOCAL_EMBEDDING_MODEL") or "google/embeddinggemma-300M"
    local_device = os.getenv("LOCAL_EMBEDDING_DEVICE")
    hf_api_key = os.getenv("HF_API_KEY")

    if embedding_provider in {"local", "local_gemma", "gemma"}:
        if verbose:
            print(f"Using local embedding provider with model: {local_model}")
        return LocalGemmaEmbedding(model_name=local_model, hf_api_key=hf_api_key, device=local_device)

    cohere_endpoint = os.getenv("AZURE_COHERE_API_ENDPOINT")
    cohere_key = os.getenv("COHERE_API_KEY")
    cohere_model = os.getenv("AZURE_COHERE_MODEL")
    if not cohere_key or not cohere_endpoint or not cohere_model:
        if verbose:
            print("Azure Cohere configuration not found, switching to local embedding provider.")
        return LocalGemmaEmbedding(model_name=local_model, hf_api_key=hf_api_key, device=local_device)
    return AzureCohereEmbedding(
        endpoint=cohere_endpoint,
        api_key=cohere_key,
        model=cohere_model,
        verbose=verbose,
    )


class LocalEmbeddingClient:
    """Local sentence-transformers embeddings provider."""

    def __init__(self, model_name: str = "sentence-transformers/all-MiniLM-L6-v2") -> None:
        self._fallback_model_name = model_name
        self._fallback_model: SentenceTransformer | None = None

    def _get_fallback_model(self) -> SentenceTransformer:
        if self._fallback_model is None:
            self._fallback_model = SentenceTransformer(self._fallback_model_name)
        return self._fallback_model

    def _local_embed(self, texts: list[str]) -> list[list[float]]:
        model = self._get_fallback_model()
        embeddings: np.ndarray = model.encode(texts, convert_to_numpy=True)
        return embeddings.tolist()

    def embed(self, text: str, input_type: str = "search_query") -> list[float]:
        _ = input_type
        return self.embed_batch([text])[0]

    def embed_batch(
        self,
        texts: list[str],
        batch_size: int = 32,
        input_type: str = "search_document",
    ) -> list[list[float]]:
        _ = (batch_size, input_type)
        return self._local_embed(texts)
