"""Embedding clients with provider-specific subclasses and fallback routing."""

from __future__ import annotations

import hashlib
import json
import os
import random
from time import sleep, time

import numpy as np
import requests
from dotenv import load_dotenv
from mistralai.client import Mistral


class SimpleAzureEmbeddingClient:
    """Minimal Azure Cohere embedding client with basic retries."""

    def __init__(self, *, endpoint: str, api_key: str, model: str | None = None) -> None:
        self._endpoint = endpoint
        self._api_key = api_key
        self._model = model
        timeout_env = os.getenv("EMBEDDING_HTTP_TIMEOUT_SECONDS")
        self._request_timeout_s = float(timeout_env) if timeout_env else 20.0
        self._cache_dir = os.getenv("EMBEDDING_CACHE_DIR") or self._default_cache_dir()
        self._cache_shards: dict[str, dict[str, list[float]]] = {}
        self._cache_loaded: set[str] = set()
        print("Initialized SimpleAzureEmbeddingClient with endpoint:", endpoint)

    def encode(
        self,
        texts,
        batch_size: int = 32,
        input_type: str | None = None,
        to_cache: bool = True,
    ) -> np.ndarray:
        """SentenceTransformer-compatible ``encode`` API.

        Returns a 1-D array for a single string or a 2-D ``(n, dim)`` array
        for a list of strings.
        """
        if isinstance(texts, str):
            resolved = input_type or "search_query"
            return np.array(self.embed(texts, input_type=resolved, to_cache=to_cache), dtype=np.float32)
        resolved = input_type or "search_document"
        return np.array(
            self.embed_batch(list(texts), batch_size=batch_size, input_type=resolved, to_cache=to_cache),
            dtype=np.float32,
        )

    def embed(self, text: str, input_type: str = "search_query", to_cache: bool = True) -> list[float]:
        return self.embed_batch([text], batch_size=1, input_type=input_type, to_cache=to_cache)[0]

    def embed_batch(
        self,
        texts: list[str],
        batch_size: int = 32,
        input_type: str = "search_document",
        to_cache: bool = True,
    ) -> list[list[float]]:

        normalized_input_type = self._normalize_input_type(input_type)

        if len(texts) > 1:
            print(
                f"[Embedding Client] Starting batch embedding for {len(texts)} texts with input_type='{normalized_input_type}', batch_size={batch_size}."
            )

        if not texts:
            return []

        total_batches = (len(texts) + batch_size - 1) // batch_size
        all_embeddings: list[list[float]] = []
        for i in range(0, len(texts), batch_size):
            batch = texts[i : i + batch_size]
            batch_index = i // batch_size + 1
            bar_width = 20
            filled = int(bar_width * batch_index / total_batches)
            bar = "[" + "=" * filled + " " * (bar_width - filled) + "]"
            print(f"\rEmbedding {batch_index}/{total_batches} {bar}", end="", flush=True)
            last_exc: Exception | None = None
            cached: list[list[float] | None] = []
            missing_texts: list[str] = []
            missing_indices: list[int] = []
            for idx, text in enumerate(batch):
                cached_embedding = self._cache_get(text, normalized_input_type)
                if cached_embedding is None:
                    cached.append(None)
                    missing_texts.append(text)
                    missing_indices.append(idx)
                else:
                    cached.append(cached_embedding)
            for attempt in range(1, 8):
                try:
                    timer = time()
                    if missing_texts:
                        fresh_embeddings = self._azure_embed(missing_texts, normalized_input_type)
                        if to_cache:
                            for text, emb in zip(missing_texts, fresh_embeddings, strict=False):
                                self._cache_put(text, normalized_input_type, emb)
                        for offset, emb in zip(missing_indices, fresh_embeddings, strict=False):
                            cached[offset] = emb
                        if to_cache:
                            self._cache_flush(missing_texts, normalized_input_type)
                        print(
                            f"Batch in {time() - timer:.2f} with {len(missing_texts)}/{len(batch)} missing texts",
                            end=" ",
                        )
                    else:
                        print("Batch fully cached", end=" ")
                    batch_embeddings: list[list[float]] = []
                    for emb in cached:
                        if emb is None:
                            raise RuntimeError("Missing embedding after cache/azure retrieval.")
                        batch_embeddings.append(emb)
                    all_embeddings.extend(batch_embeddings)
                    last_exc = None
                    break
                except Exception as exc:
                    last_exc = exc
                    print(f"WARNING: [Embedding Client] Error occurred while embedding batch: {exc}")
                    if attempt < 7 and self._is_retryable_error(exc):
                        SimpleAzureEmbeddingClient._sleep_with_backoff(attempt)
                        continue
                    raise RuntimeError(
                        f"Azure Cohere embedding failed after {attempt} attempts with error: {exc}"
                    ) from exc
            if last_exc is not None:
                raise last_exc

        if len(texts) > 1:
            print()
        return all_embeddings

    @staticmethod
    def _default_cache_dir() -> str:
        return os.path.join(os.path.dirname(__file__), "cache_embeddings")

    def _cache_key(self, text: str, input_type: str) -> str:
        payload = f"{input_type}\n{text}".encode()
        return hashlib.sha256(payload).hexdigest()

    def _cache_shard(self, key: str) -> str:
        return key[:2]

    def _cache_path(self, shard: str, input_type: str) -> str:
        return os.path.join(self._cache_dir, f"{input_type}_embeddings_cache_{shard}.json")

    def _load_cache_shard(self, shard: str, input_type: str) -> None:
        shard_key = f"{input_type}_{shard}"
        if shard_key in self._cache_loaded:
            return
        path = self._cache_path(shard, input_type)
        if os.path.exists(path):
            with open(path, encoding="utf-8") as handle:
                data = json.load(handle)
            if isinstance(data, dict):
                self._cache_shards[shard_key] = {key: value for key, value in data.items() if isinstance(value, list)}
            else:
                self._cache_shards[shard_key] = {}
        else:
            self._cache_shards[shard_key] = {}
        self._cache_loaded.add(shard_key)

    def _cache_get(self, text: str, input_type: str) -> list[float] | None:
        key = self._cache_key(text, input_type)
        shard = self._cache_shard(key)
        shard_key = f"{input_type}_{shard}"
        self._load_cache_shard(shard, input_type)
        return self._cache_shards[shard_key].get(key)

    def _cache_put(self, text: str, input_type: str, embedding: list[float]) -> None:
        key = self._cache_key(text, input_type)
        shard = self._cache_shard(key)
        shard_key = f"{input_type}_{shard}"
        self._load_cache_shard(shard, input_type)
        self._cache_shards[shard_key][key] = embedding

    def _cache_flush(self, texts: list[str], input_type: str) -> None:
        shards_to_flush: set[str] = set()
        for text in texts:
            key = self._cache_key(text, input_type)
            shards_to_flush.add(self._cache_shard(key))
        if not shards_to_flush:
            return
        os.makedirs(self._cache_dir, exist_ok=True)
        for shard in shards_to_flush:
            path = self._cache_path(shard, input_type)
            shard_key = f"{input_type}_{shard}"
            self._write_cache_with_retry(path, self._cache_shards[shard_key])

    @staticmethod
    def _map_input_type(input_type: str) -> str:
        mapping = {
            "search_query": "query",
            "search_document": "document",
            "query": "query",
            "document": "document",
            "text": "text",
        }
        return mapping.get(input_type, "text")

    @staticmethod
    def _sleep_with_backoff(attempt: int, *, base_s: float = 1.0, cap_s: float = 20.0) -> None:
        """Sleep with exponential backoff and jitter."""
        delay = min(cap_s, base_s * (2 ** (attempt - 1)))
        jitter = random.uniform(0.0, 0.25 * delay)
        sleep(delay + jitter)

    @staticmethod
    def _is_rate_limit_error(exc: Exception) -> bool:
        """Best-effort detection of rate limit errors across providers."""
        resp = getattr(exc, "response", None)
        if resp is not None and getattr(resp, "status_code", None) == 429:
            return True

        raw = getattr(exc, "raw_status_code", None)
        if raw == 429:
            return True

        msg = str(exc).lower()
        return "rate limit" in msg or "rate_limited" in msg or "status 429" in msg or "too many requests" in msg

    @staticmethod
    def _is_transient_network_error(exc: Exception) -> bool:
        """Best-effort detection of transient network/provider errors."""
        if isinstance(
            exc,
            (
                requests.exceptions.ReadTimeout,
                requests.exceptions.ConnectTimeout,
                requests.exceptions.ConnectionError,
            ),
        ):
            return True
        resp = getattr(exc, "response", None)
        status = getattr(resp, "status_code", None)
        if isinstance(status, int) and 500 <= status < 600:
            return True
        msg = str(exc).lower()
        return "timed out" in msg or "temporarily unavailable" in msg or "connection reset" in msg

    def _normalize_input_type(self, input_type: str) -> str:
        normalized = input_type.strip().lower()
        if normalized == "search_query":
            return "query"
        if normalized == "search_document":
            return "document"
        if normalized in {"clustering", "classification", "text"}:
            return "text"
        if normalized in {"query", "document"}:
            return normalized
        raise ValueError(
            f"Unsupported input_type: '{input_type}'. Supported types are 'search_query', 'search_document', and 'text'."
        )

    def _write_cache_with_retry(self, path: str, payload: dict[str, list[float]]) -> None:
        for attempt in range(1, 4):
            try:
                with open(path, "w", encoding="utf-8") as handle:
                    json.dump(payload, handle, separators=(",", ":"))
                return
            except OSError as exc:
                if attempt < 3:
                    print(f"WARNING: Failed to write cache file '{path}' on attempt {attempt}: {exc}")
                    SimpleAzureEmbeddingClient._sleep_with_backoff(attempt, base_s=0.25, cap_s=1.0)
                    continue
                raise RuntimeError(f"Failed to write cache file after {attempt} attempts: {path}") from exc

    def _azure_embed(self, texts: list[str], input_type: str) -> list[list[float]]:
        url = f"{self._endpoint}/v1/embeddings"
        headers = {
            "Content-Type": "application/json",
            "Authorization": f"Bearer {self._api_key}",
        }
        payload: dict = {"input": texts, "input_type": self._map_input_type(input_type)}
        if self._model:
            payload["model"] = self._model

        resp = requests.post(url, headers=headers, json=payload, timeout=self._request_timeout_s + len(texts) * 0.5)
        resp.raise_for_status()
        data = resp.json()

        items = sorted(data["data"], key=lambda x: x["index"])
        return [item["embedding"] for item in items]

    @staticmethod
    def _is_retryable_error(exc: Exception) -> bool:
        if SimpleAzureEmbeddingClient._is_rate_limit_error(
            exc
        ) or SimpleAzureEmbeddingClient._is_transient_network_error(exc):
            return True
        resp = getattr(exc, "response", None)
        status = getattr(resp, "status_code", None)
        return isinstance(status, int) and 500 <= status < 600


def get_embedder() -> SimpleAzureEmbeddingClient:
    """Build a fallback embedding client from environment variables."""
    load_dotenv()
    cohere_endpoint = os.getenv("AZURE_COHERE_API_ENDPOINT")
    cohere_key = os.getenv("COHERE_API_KEY")
    cohere_model = os.getenv("AZURE_COHERE_MODEL")
    if not cohere_key or not cohere_endpoint or not cohere_model:
        raise ValueError(
            "Missing Azure Cohere embedding configuration. Please set AZURE_COHERE_API_ENDPOINT, AZURE_COHERE_MODEL, and COHERE_API_KEY environment variables."
        )
    return SimpleAzureEmbeddingClient(endpoint=cohere_endpoint, api_key=cohere_key, model=cohere_model)
