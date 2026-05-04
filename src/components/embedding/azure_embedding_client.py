"""Azure embedding clients."""

from __future__ import annotations

import hashlib
import json
import os
import random
from time import sleep, time

import requests
from src.core.architecture.embedding import EmbeddingClientBase


class AzureCohereEmbedding(EmbeddingClientBase):
    """Minimal Azure Cohere embedding client with retries and cache."""

    def __init__(self, *, endpoint: str, api_key: str, model: str | None = None) -> None:
        self._endpoint = endpoint
        self._api_key = api_key
        self._model = model
        timeout_env = os.getenv("EMBEDDING_HTTP_TIMEOUT_SECONDS")
        self._request_timeout_s = float(timeout_env) if timeout_env else 20.0
        self._cache_dir = os.getenv("EMBEDDING_CACHE_DIR") or self._default_cache_dir()
        self._cache_shards: dict[str, dict[str, list[float]]] = {}
        self._cache_loaded: set[str] = set()
        print("Initialized AzureCohereEmbedding with endpoint:", endpoint)

    def embed(self, text: str, input_type: str = "search_query") -> list[float]:
        return self.embed_batch([text], batch_size=1, input_type=input_type)[0]

    def embed_batch(
        self,
        texts: list[str],
        batch_size: int = 32,
        input_type: str = "search_document",
    ) -> list[list[float]]:
        normalized_input_type = self._normalize_input_type(input_type)
        if not texts:
            return []

        total_batches = (len(texts) + batch_size - 1) // batch_size
        all_embeddings: list[list[float]] = []
        for i in range(0, len(texts), batch_size):
            batch = texts[i : i + batch_size]
            batch_index = i // batch_size + 1
            if len(texts) > 1:
                bar_width = 20
                filled = int(bar_width * batch_index / total_batches)
                bar = "[" + "=" * filled + " " * (bar_width - filled) + "]"
                print(f"\rEmbedding {batch_index}/{total_batches} {bar}", end="", flush=True)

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

            last_exc: Exception | None = None
            for attempt in range(1, 8):
                try:
                    if missing_texts:
                        timer = time()
                        fresh_embeddings = self._azure_embed(missing_texts, normalized_input_type)
                        if len(fresh_embeddings) != len(missing_texts):
                            raise RuntimeError(
                                f"Azure returned {len(fresh_embeddings)} embeddings for "
                                f"{len(missing_texts)} texts (partial response)."
                            )
                        for text, emb in zip(missing_texts, fresh_embeddings, strict=True):
                            self._cache_put(text, normalized_input_type, emb)
                        for offset, emb in zip(missing_indices, fresh_embeddings, strict=True):
                            cached[offset] = emb
                        self._cache_flush(missing_texts, normalized_input_type)
                        if len(texts) > 1:
                            print(
                                f"Batch in {time() - timer:.2f} with {len(missing_texts)}/{len(batch)} missing texts",
                                end=" ",
                            )
                    elif len(texts) > 1:
                        print("Batch fully cached", end=" ")

                    resolved_batch: list[list[float]] = []
                    for emb in cached:
                        if emb is None:
                            raise RuntimeError("Missing embedding after cache/azure retrieval.")
                        resolved_batch.append(emb)
                    all_embeddings.extend(resolved_batch)
                    last_exc = None
                    break
                except Exception as exc:
                    last_exc = exc
                    if attempt < 7 and self._is_retryable_error(exc):
                        self._sleep_with_backoff(attempt)
                        continue
                    raise RuntimeError(f"Azure Cohere embedding failed after {attempt} attempts: {exc}") from exc
            if last_exc is not None:
                raise last_exc

        if len(texts) > 1:
            print()
        return all_embeddings

    def encode(
        self,
        texts: str | list[str],
        batch_size: int = 16,
        input_type: str | None = None,
    ):
        """Sentence-transformers compatible encode API."""
        import numpy as np

        resolved_type = input_type or ("search_query" if isinstance(texts, str) else "search_document")
        if isinstance(texts, str):
            return np.array(self.embed(texts, input_type=resolved_type), dtype=np.float32)
        return np.array(self.embed_batch(texts, batch_size=batch_size, input_type=resolved_type), dtype=np.float32)

    @staticmethod
    def _default_cache_dir() -> str:
        return os.path.join(os.path.dirname(__file__), "cache_embeddings")

    @staticmethod
    def _cache_key(text: str, input_type: str) -> str:
        payload = f"{input_type}\n{text}".encode()
        return hashlib.sha256(payload).hexdigest()

    @staticmethod
    def _cache_shard(key: str) -> str:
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
            self._cache_shards[shard_key] = data if isinstance(data, dict) else {}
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
        os.makedirs(self._cache_dir, exist_ok=True)
        for shard in shards_to_flush:
            path = self._cache_path(shard, input_type)
            shard_key = f"{input_type}_{shard}"
            with open(path, "w", encoding="utf-8") as handle:
                json.dump(self._cache_shards[shard_key], handle, separators=(",", ":"))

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
    def _normalize_input_type(input_type: str) -> str:
        normalized = input_type.strip().lower()
        if normalized == "search_query":
            return "query"
        if normalized == "search_document":
            return "document"
        if normalized in {"clustering", "classification", "text"}:
            return "text"
        if normalized in {"query", "document"}:
            return normalized
        raise ValueError(f"Unsupported input_type: '{input_type}'.")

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
    def _sleep_with_backoff(attempt: int, *, base_s: float = 1.0, cap_s: float = 20.0) -> None:
        delay = min(cap_s, base_s * (2 ** (attempt - 1)))
        jitter = random.uniform(0.0, 0.25 * delay)
        sleep(delay + jitter)

    @staticmethod
    def _is_retryable_error(exc: Exception) -> bool:
        if isinstance(
            exc,
            (
                requests.exceptions.ReadTimeout,
                requests.exceptions.ConnectTimeout,
                requests.exceptions.ConnectionError,
            ),
        ):
            return True
        response = getattr(exc, "response", None)
        status = getattr(response, "status_code", None)
        if isinstance(status, int) and (status == 429 or 500 <= status < 600):
            return True
        msg = str(exc).lower()
        return "rate" in msg or "timeout" in msg or "partial response" in msg or "missing embedding" in msg


