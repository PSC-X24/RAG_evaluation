"""Embedding clients with provider-specific subclasses and fallback routing."""

from __future__ import annotations

import hashlib
import json
import os
import random
import tempfile
from time import sleep, time

import numpy as np
import requests
from dotenv import load_dotenv
from mistralai.client import Mistral


class EmbeddingClient:
    """General embedding client with provider fallback orchestration."""

    _last_query_time: float = 0.0

    def __init__(
        self,
        *,
        enforce_azure: bool = True,
        azure_endpoint: str | None = None,
        azure_api_key: str | None = None,
        azure_model: str | None = None,
        mistral_api_key: str | None = None,
        mistral_model: str = "mistral-embed",
        fallback_model_name: str = "sentence-transformers/all-MiniLM-L6-v2",
    ) -> None:
        raise NotImplementedError(
            "Implementation of EmbeddingClient not up-to-date. Use get_embedder() to get a ready-to-use client based on environment variables."
        )
        self._azure_endpoint = azure_endpoint
        self._azure_api_key = azure_api_key
        self._azure_model = azure_model
        self._fallback_model_name = fallback_model_name
        self._fallback_model = None
        self._disable_azure_provider = False
        self._active_provider_type: type[EmbeddingClient] | None = None
        self._enforce_azure = enforce_azure

        self._providers: list[EmbeddingClient] = []
        if azure_endpoint and azure_api_key:
            self._providers.append(
                CohereEmbeddingClient(endpoint=azure_endpoint, api_key=azure_api_key, model=azure_model)
            )
        elif enforce_azure:
            raise ValueError("Azure Cohere configuration is incomplete but enforce_azure is True.")

        if mistral_api_key:
            self._providers.append(MistralEmbeddingClient(api_key=mistral_api_key, model=mistral_model))
        self._local_provider = LocalEmbeddingClient(model_name=fallback_model_name)
        self._providers.append(self._local_provider)

    def embed(self, text: str, input_type: str = "search_query") -> list[float]:
        """Embed a single string (typically a query)."""
        return self.embed_batch([text], batch_size=1, input_type=input_type)[0]

    def encode(
        self,
        texts,
        batch_size: int = 64,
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
        self, texts: list[str], batch_size: int = 32, input_type: str = "search_document"
    ) -> list[list[float]]:
        """Embed a list of strings.

        This method guarantees a *stable embedding dimensionality* across the full list.
        It selects a single provider for the whole call; if that provider fails mid-way,
        the method retries from scratch with the next provider.
        """

        if self._enforce_azure:
            # If Azure is enforced, really enforce it
            azure_client = None
            for provider in self._providers:
                if isinstance(provider, CohereEmbeddingClient):
                    azure_client = provider
                    break
            if not azure_client:
                raise RuntimeError("Azure Cohere provider not configured but enforce_azure is True.")
            self._providers = [azure_client]  # keep only Azure provider
            self._disable_azure_provider = False  # reset any previous Azure failure

        if not texts:
            return []

        last_exc: Exception | None = None

        providers: list[EmbeddingClient] = []
        if self._active_provider_type is not None:
            for p in self._providers:
                if isinstance(p, self._active_provider_type):
                    providers.append(p)
                    break
        providers.extend([p for p in self._providers if p not in providers])

        for provider in providers:
            if isinstance(provider, CohereEmbeddingClient) and self._disable_azure_provider:
                continue

            try:
                all_embeddings: list[list[float]] = []
                expected_dim: int | None = None

                for i in range(0, len(texts), batch_size):
                    batch = texts[i : i + batch_size]
                    self._rate_limit()
                    batch_embeddings = self._embed_batch_with_provider(provider, batch, input_type=input_type)

                    if len(batch_embeddings) != len(batch):
                        raise ValueError(
                            f"Embedding provider {provider.__class__.__name__} returned {len(batch_embeddings)} "
                            f"embeddings for a batch of {len(batch)} texts."
                        )

                    for emb in batch_embeddings:
                        if not emb:
                            raise ValueError(
                                f"Embedding provider {provider.__class__.__name__} returned an empty embedding."
                            )
                        if expected_dim is None:
                            expected_dim = len(emb)
                        elif len(emb) != expected_dim:
                            raise ValueError(
                                f"Embedding provider {provider.__class__.__name__} returned inconsistent dimensions: "
                                f"expected {expected_dim}, got {len(emb)}."
                            )

                    all_embeddings.extend(batch_embeddings)

                self._active_provider_type = type(provider)
                return all_embeddings
            except Exception as exc:
                if isinstance(provider, CohereEmbeddingClient):
                    # Keep a stable dimensionality by avoiding Azure Cohere after it fails once.
                    raise RuntimeError(f"Azure Cohere embedding provider failed with error: {exc}. ")
                    self._disable_azure_provider = True
                self._active_provider_type = None
                last_exc = exc
                print(
                    f"[Embedding Client] {provider.__class__.__name__} failed "
                    f"({type(exc).__name__}: {exc}), falling back to next provider."
                )

        if last_exc is not None:
            raise last_exc
        raise RuntimeError("No embedding provider configured.")

    def _embed_batch_impl(self, texts: list[str], input_type: str) -> list[list[float]]:
        """Embed by trying configured providers in order."""
        if self._active_provider_type is not None:
            for provider in self._providers:
                if not isinstance(provider, self._active_provider_type):
                    continue
                try:
                    if isinstance(provider, CohereEmbeddingClient):
                        return self._azure_embed(texts, input_type)
                    if isinstance(provider, MistralEmbeddingClient):
                        return self._mistral_embed(texts, provider=provider)
                    if isinstance(provider, LocalEmbeddingClient):
                        return self._local_embed(texts)
                    return provider.embed_batch(texts, batch_size=len(texts), input_type=input_type)
                except Exception:
                    if isinstance(provider, CohereEmbeddingClient):
                        raise ValueError("Azure Cohere provider failed on batch with error: {exc}.")
                        self._disable_azure_provider = True
                    self._active_provider_type = None
                    break

        last_exc: Exception | None = None
        for provider in self._providers:
            try:
                if isinstance(provider, CohereEmbeddingClient):
                    if self._disable_azure_provider:
                        continue
                    result = self._azure_embed(texts, input_type)
                    self._active_provider_type = CohereEmbeddingClient
                    return result
                if isinstance(provider, MistralEmbeddingClient):
                    result = self._mistral_embed(texts, provider=provider)
                    self._active_provider_type = MistralEmbeddingClient
                    return result
                if isinstance(provider, LocalEmbeddingClient):
                    result = self._local_embed(texts)
                    self._active_provider_type = LocalEmbeddingClient
                    return result
                result = provider.embed_batch(texts, batch_size=len(texts), input_type=input_type)
                self._active_provider_type = type(provider)
                return result
            except Exception as exc:
                if isinstance(provider, CohereEmbeddingClient):
                    # Stick to non-Azure providers after the first Azure failure to keep
                    # a stable embedding dimensionality across all batches.
                    raise ValueError(f"Azure Cohere embedding provider failed with error: {exc}...")
                    self._disable_azure_provider = True
                last_exc = exc
                print(
                    f"[Embedding Client] {provider.__class__.__name__} failed "
                    f"({type(exc).__name__}: {exc}), falling back to next provider."
                )
        if last_exc is not None:
            raise last_exc
        raise RuntimeError("No embedding provider configured.")

    def _embed_batch_with_provider(
        self,
        provider: EmbeddingClient,
        texts: list[str],
        *,
        input_type: str,
    ) -> list[list[float]]:
        """Embed a batch using a specific provider (no fallback inside the batch).

        Retries on rate limits and transient network errors for network providers.
        """
        if isinstance(provider, CohereEmbeddingClient):
            for attempt in range(1, 6):
                try:
                    return provider._azure_embed(texts, input_type)
                except Exception as exc:
                    if attempt < 5 and (self._is_rate_limit_error(exc) or self._is_transient_network_error(exc)):
                        self._sleep_with_backoff(attempt)
                        continue
                    raise
        if isinstance(provider, MistralEmbeddingClient):
            for attempt in range(1, 6):
                try:
                    return provider._embed_batch_impl(texts, input_type="text")
                except Exception as exc:
                    if attempt < 5 and (self._is_rate_limit_error(exc) or self._is_transient_network_error(exc)):
                        self._sleep_with_backoff(attempt)
                        continue
                    raise
        if isinstance(provider, LocalEmbeddingClient):
            return provider._local_embed(texts)
        return provider.embed_batch(texts, batch_size=len(texts), input_type=input_type)

    def _azure_embed(self, texts: list[str], input_type: str) -> list[list[float]]:
        for provider in self._providers:
            if isinstance(provider, CohereEmbeddingClient):
                return provider._azure_embed(texts, input_type)
        raise RuntimeError("Cohere provider not configured.")

    def _local_embed(self, texts: list[str]) -> list[list[float]]:
        for provider in self._providers:
            if isinstance(provider, LocalEmbeddingClient):
                if self._fallback_model is not None:
                    provider._fallback_model = self._fallback_model
                result = provider._local_embed(texts)
                self._fallback_model = provider._fallback_model
                return result
        raise RuntimeError("Local fallback provider not configured.")

    def _mistral_embed(self, texts: list[str], provider: MistralEmbeddingClient | None = None) -> list[list[float]]:
        if provider is not None:
            return provider._embed_batch_impl(texts, input_type="text")
        for current in self._providers:
            if isinstance(current, MistralEmbeddingClient):
                return current._embed_batch_impl(texts, input_type="text")
        raise RuntimeError("Mistral provider not configured.")

    def _rate_limit(self, min_interval: float = 0.1) -> None:
        elapsed = time() - EmbeddingClient._last_query_time
        if elapsed < min_interval:
            sleep(min_interval - elapsed)
        EmbeddingClient._last_query_time = time()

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

    @staticmethod
    def _sleep_with_backoff(attempt: int, *, base_s: float = 1.0, cap_s: float = 20.0) -> None:
        """Sleep with exponential backoff and jitter."""
        delay = min(cap_s, base_s * (2 ** (attempt - 1)))
        jitter = random.uniform(0.0, 0.25 * delay)
        sleep(delay + jitter)


class CohereEmbeddingClient(EmbeddingClient):
    """Azure Cohere embeddings provider."""

    def __init__(self, *, endpoint: str, api_key: str, model: str | None = None) -> None:
        self._azure_endpoint = endpoint
        self._azure_api_key = api_key
        self._azure_model = model
        timeout_env = os.getenv("EMBEDDING_HTTP_TIMEOUT_SECONDS")
        self._request_timeout_s = float(timeout_env) if timeout_env else 20.0

    @property
    def available(self) -> bool:
        return bool(self._azure_endpoint and self._azure_api_key)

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

    def _embed_batch_impl(self, texts: list[str], input_type: str) -> list[list[float]]:
        return self._azure_embed(texts, input_type)

    def _azure_embed(self, texts: list[str], input_type: str) -> list[list[float]]:
        url = f"{self._azure_endpoint}/v1/embeddings"
        headers = {
            "Content-Type": "application/json",
            "Authorization": f"Bearer {self._azure_api_key}",
        }
        payload: dict = {"input": texts, "input_type": self._map_input_type(input_type)}
        if self._azure_model:
            payload["model"] = self._azure_model

        resp = requests.post(url, headers=headers, json=payload, timeout=self._request_timeout_s)
        resp.raise_for_status()
        data = resp.json()

        items = sorted(data["data"], key=lambda x: x["index"])
        return [item["embedding"] for item in items]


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
                        EmbeddingClient._sleep_with_backoff(attempt)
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
        data = self._read_cache_file(path)
        self._cache_shards[shard_key] = data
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
    def _read_cache_file(path: str) -> dict[str, list[float]]:
        if not os.path.exists(path):
            return {}
        try:
            with open(path, encoding="utf-8") as handle:
                data = json.load(handle)
        except (OSError, json.JSONDecodeError):
            # Keep execution resilient if a file is temporarily unreadable/corrupted.
            return {}
        if not isinstance(data, dict):
            return {}
        return {key: value for key, value in data.items() if isinstance(value, list)}

    @staticmethod
    def _lock_path(path: str) -> str:
        return f"{path}.lock"

    @classmethod
    def _acquire_file_lock(cls, path: str, timeout_s: float = 10.0) -> int:
        lock_path = cls._lock_path(path)
        deadline = time() + timeout_s
        while True:
            try:
                return os.open(lock_path, os.O_CREAT | os.O_EXCL | os.O_RDWR)
            except FileExistsError as exc:
                if time() >= deadline:
                    raise TimeoutError(f"Timed out acquiring cache lock: {lock_path}") from exc
                sleep(0.05)

    @classmethod
    def _release_file_lock(cls, path: str, fd: int) -> None:
        lock_path = cls._lock_path(path)
        try:
            os.close(fd)
        finally:
            try:
                os.remove(lock_path)
            except FileNotFoundError:
                pass

    @staticmethod
    def _atomic_write_json(path: str, payload: dict[str, list[float]]) -> None:
        parent = os.path.dirname(path) or "."
        fd, tmp_path = tempfile.mkstemp(prefix=".cache_tmp_", suffix=".json", dir=parent)
        try:
            with os.fdopen(fd, "w", encoding="utf-8") as handle:
                json.dump(payload, handle, separators=(",", ":"))
            os.replace(tmp_path, path)
        except Exception:
            try:
                os.remove(tmp_path)
            except OSError:
                pass
            raise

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
            lock_fd: int | None = None
            try:
                lock_fd = self._acquire_file_lock(path)
                existing = self._read_cache_file(path)
                merged = dict(existing)
                merged.update(payload)
                self._atomic_write_json(path, merged)
                return
            except (OSError, TimeoutError) as exc:
                if attempt < 3:
                    print(f"WARNING: Failed to write cache file '{path}' on attempt {attempt}: {exc}")
                    EmbeddingClient._sleep_with_backoff(attempt, base_s=0.25, cap_s=1.0)
                    continue
                raise RuntimeError(f"Failed to write cache file after {attempt} attempts: {path}") from exc
            finally:
                if lock_fd is not None:
                    self._release_file_lock(path, lock_fd)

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
        if EmbeddingClient._is_rate_limit_error(exc) or EmbeddingClient._is_transient_network_error(exc):
            return True
        resp = getattr(exc, "response", None)
        status = getattr(resp, "status_code", None)
        return isinstance(status, int) and 500 <= status < 600


class MistralEmbeddingClient(EmbeddingClient):
    """Mistral embeddings provider."""

    def __init__(self, *, api_key: str, model: str = "mistral-embed") -> None:
        self._mistral = Mistral(api_key=api_key)
        self._mistral_model = model

    def _embed_batch_impl(self, texts: list[str], input_type: str) -> list[list[float]]:
        _ = input_type  # mistral does not use that
        resp = self._mistral.embeddings.create(model=self._mistral_model, inputs=texts)
        return [item.embedding for item in resp.data]


class LocalEmbeddingClient(EmbeddingClient):
    """Local sentence-transformers embeddings provider."""

    def __init__(self, model_name: str = "sentence-transformers/all-MiniLM-L6-v2") -> None:
        raise NotImplementedError(
            "Implementation of LocalEmbeddingClient not up-to-date. Use get_embedder() to get a ready-to-use client based on environment variables."
        )
        self._fallback_model_name = model_name
        self._fallback_model = None

    def _get_fallback_model(self):
        if self._fallback_model is None:
            from sentence_transformers import SentenceTransformer

            self._fallback_model = SentenceTransformer(self._fallback_model_name)
        return self._fallback_model

    def _local_embed(self, texts: list[str]) -> list[list[float]]:
        model = self._get_fallback_model()
        embeddings: np.ndarray = model.encode(texts, convert_to_numpy=True)
        return embeddings.tolist()

    def _embed_batch_impl(self, texts: list[str], input_type: str) -> list[list[float]]:
        _ = input_type  # not used by spacy
        return self._local_embed(texts)


# Backward-compatible alias
FallbackEmbedder = EmbeddingClient


def get_embedder() -> SimpleAzureEmbeddingClient:
    """Build a fallback embedding client from environment variables."""
    load_dotenv()
    cohere_endpoint = os.getenv("AZURE_COHERE_API_ENDPOINT")
    cohere_key = os.getenv("COHERE_API_KEY")
    cohere_model = os.getenv("AZURE_COHERE_MODEL")
    mistral_key = os.getenv("MISTRAL_API_KEY")
    mistral_model = os.getenv("MISTRAL_EMBEDDING_MODEL") or "mistral-embed"
    if not cohere_key or not cohere_endpoint or not cohere_model:
        print("Azure Cohere configuration not found in environment variables, using local fallback only.")
    return SimpleAzureEmbeddingClient(endpoint=cohere_endpoint, api_key=cohere_key, model=cohere_model)
