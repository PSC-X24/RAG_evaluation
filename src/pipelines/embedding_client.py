"""Centralized embedding client with Azure Cohere first, local SentenceTransformer fallback.

Provides :class:`EmbeddingClient` which routes embedding calls to an
Azure-hosted Cohere model first.  If the Azure call fails, the request
falls back to a local ``sentence-transformers`` model.

Public API
----------
::

    from src.pipelines.embedding_client import get_embedder

    embedder = get_embedder()
    embedder.embed(text)                          # -> list[float]
    embedder.encode(texts, batch_size=16)          # -> np.ndarray
    embedder.embed_batch(texts, batch_size=32)     # -> list[list[float]]

Cohere ``input_type``
---------------------
Cohere embed models distinguish *document* embeddings from *query*
embeddings for best retrieval quality.  Defaults are chosen to match
the typical call-site intent:

* :meth:`embed` → ``"search_query"``  (single text, usually a query)
* :meth:`embed_batch` → ``"search_document"`` (bulk texts, usually
  corpus chunks)
* :meth:`encode` → auto: ``"search_query"`` when a single string is
  passed, ``"search_document"`` when a list is passed.

All three accept an explicit ``input_type`` override.

Configuration
-------------
Read from environment / ``.env``::

    AZURE_COHERE_API_ENDPOINT   (e.g. https://embed-v-4-0-tzyhw.eastus2.models.ai.azure.com)
    COHERE_API_KEY
    AZURE_COHERE_MODEL          (e.g. embed-4.0)

.. warning::

   Azure Cohere and the local SentenceTransformer fallback will almost
   certainly produce **different embedding dimensions**.  Within a single
   FAISS index every vector must have the same dimension, so a mid-session
   backend switch will cause errors.  In practice, if Azure is reachable
   at all it will remain reachable; the fallback is a safety net for
   misconfiguration or full outages.
"""

from __future__ import annotations

import os
from time import sleep, time

import numpy as np
import requests
from dotenv import load_dotenv


# ---------------------------------------------------------------------------
# EmbeddingClient
# ---------------------------------------------------------------------------


class EmbeddingClient:
    """Azure Cohere embeddings with local SentenceTransformer fallback.

    The local model is **lazy-loaded** on first fallback to avoid pulling
    weights when Azure is healthy.
    """

    _last_query_time: float = 0.0

    def __init__(
        self,
        *,
        azure_endpoint: str | None = None,
        azure_api_key: str | None = None,
        azure_model: str | None = None,
        fallback_model_name: str = "sentence-transformers/all-MiniLM-L6-v2",
    ) -> None:
        self._azure_endpoint = azure_endpoint
        self._azure_api_key = azure_api_key
        self._azure_model = azure_model
        self._fallback_model_name = fallback_model_name
        self._fallback_model = None  # lazy-loaded

    # -- public API ---------------------------------------------------------

    def embed(self, text: str, input_type: str = "search_query") -> list[float]:
        """Embed a single string (typically a query)."""
        return self.embed_batch([text], batch_size=1, input_type=input_type)[0]

    def encode(
        self,
        texts,
        batch_size: int = 16,
        input_type: str | None = None,
    ) -> np.ndarray:
        """SentenceTransformer-compatible ``encode`` API.

        Returns a 1-D array for a single string or a 2-D ``(n, dim)`` array
        for a list of strings.
        """
        if isinstance(texts, str):
            resolved = input_type or "search_query"
            return np.array(self.embed(texts, input_type=resolved), dtype=np.float32)
        resolved = input_type or "search_document"
        return np.array(
            self.embed_batch(list(texts), batch_size=batch_size, input_type=resolved),
            dtype=np.float32,
        )

    def embed_batch(
        self,
        texts: list[str],
        batch_size: int = 32,
        input_type: str = "search_document",
    ) -> list[list[float]]:
        """Embed a list of strings.  Tries Azure Cohere, falls back to local."""
        if not texts:
            return []

        all_embeddings: list[list[float]] = []
        for i in range(0, len(texts), batch_size):
            batch = texts[i : i + batch_size]
            self._rate_limit()

            if self._azure_available:
                try:
                    all_embeddings.extend(self._azure_embed(batch, input_type))
                    continue
                except Exception as exc:
                    print(
                        f"[Embedding Client] Azure Cohere failed "
                        f"({type(exc).__name__}: {exc}), falling back to local model."
                    )

            all_embeddings.extend(self._local_embed(batch))

        return all_embeddings

    # -- Azure Cohere -------------------------------------------------------

    @property
    def _azure_available(self) -> bool:
        return bool(self._azure_endpoint and self._azure_api_key)

    def _azure_embed(self, texts: list[str], input_type: str) -> list[list[float]]:
        url = f"{self._azure_endpoint}/v1/embeddings"
        headers = {
            "Content-Type": "application/json",
            "Authorization": f"Bearer {self._azure_api_key}",
        }
        payload: dict = {"input": texts, "input_type": input_type}
        if self._azure_model:
            payload["model"] = self._azure_model

        resp = requests.post(url, headers=headers, json=payload, timeout=120)
        resp.raise_for_status()
        data = resp.json()

        items = sorted(data["data"], key=lambda x: x["index"])
        return [item["embedding"] for item in items]

    # -- local SentenceTransformer fallback ---------------------------------

    def _get_fallback_model(self):
        if self._fallback_model is None:
            from sentence_transformers import SentenceTransformer

            self._fallback_model = SentenceTransformer(self._fallback_model_name)
        return self._fallback_model

    def _local_embed(self, texts: list[str]) -> list[list[float]]:
        model = self._get_fallback_model()
        embeddings: np.ndarray = model.encode(texts, convert_to_numpy=True)
        return embeddings.tolist()

    # -- rate limiting ------------------------------------------------------

    def _rate_limit(self, min_interval: float = 0.1) -> None:
        elapsed = time() - EmbeddingClient._last_query_time
        if elapsed < min_interval:
            sleep(min_interval - elapsed)
        EmbeddingClient._last_query_time = time()


# Backward-compatible alias
FallbackEmbedder = EmbeddingClient


# ---------------------------------------------------------------------------
# Factory
# ---------------------------------------------------------------------------


def get_embedder() -> EmbeddingClient:
    """Build an :class:`EmbeddingClient` from environment variables.

    Environment variables (set directly or via a ``.env`` file):

    * ``AZURE_COHERE_API_ENDPOINT``
    * ``COHERE_API_KEY``
    * ``AZURE_COHERE_MODEL``
    """
    load_dotenv()
    return EmbeddingClient(
        azure_endpoint=os.getenv("AZURE_COHERE_API_ENDPOINT"),
        azure_api_key=os.getenv("COHERE_API_KEY"),
        azure_model=os.getenv("AZURE_COHERE_MODEL"),
        fallback_model_name="sentence-transformers/all-MiniLM-L6-v2",
    )
