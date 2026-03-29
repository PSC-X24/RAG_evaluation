import os
from time import sleep, time

import numpy as np
from dotenv import load_dotenv
from mistralai.client import Mistral


class MistralEmbedder:
    """Lightweight wrapper around the Mistral embeddings API."""

    last_query_time = time()

    def __init__(self, api_key: str | None = None, model: str = "mistral-embed"):
        load_dotenv()
        resolved_key = api_key or os.getenv("MISTRAL_API_KEY")
        if not resolved_key:
            raise ValueError("MISTRAL_API_KEY not set. Export MISTRAL_API_KEY or place it in a .env file.")
        self.client = Mistral(api_key=resolved_key)
        self.model = model

    def embed(self, text: str) -> list[float]:
        """Embed a single string."""
        self._rate_limit()
        resp = self.client.embeddings.create(model=self.model, inputs=[text])
        if not resp.data[0].embedding:
            raise ValueError("Received empty embedding from Mistral API.")
        return resp.data[0].embedding

    def encode(self, texts, batch_size: int = 16) -> np.ndarray:
        """SentenceTransformer-compatible encode API.

        Accepts a single string or list of strings and returns embeddings.
        """
        if isinstance(texts, str):
            return np.array(self.embed(texts), dtype=np.float32)
        return np.array(self.embed_batch(list(texts), batch_size=batch_size), dtype=np.float32)

    def embed_batch(self, texts: list[str], batch_size: int = 32) -> list[list[float]]:
        """Embed a list of strings in a single request."""
        if not texts:
            return []

        all_embeddings: list[list[float]] = []
        for i in range(0, len(texts), batch_size):
            batch = texts[i : i + batch_size]
            self._rate_limit()
            resp = self.client.embeddings.create(model=self.model, inputs=batch)
            if any(d.embedding is None for d in resp.data):
                raise ValueError("Received at least an empty embedding in batch from Mistral API.")
            all_embeddings.extend([item.embedding for item in resp.data])  # type: ignore
        return all_embeddings

    def _rate_limit(self, min_interval: float = 0.5) -> None:
        time_since_last = time() - self.last_query_time
        if time_since_last < min_interval:
            sleep(min_interval - time_since_last)  # Rate limit to ~3.33 requests per second
        self.last_query_time = time()


def mistral_embedder() -> MistralEmbedder:
    """Factory for a Mistral embedder instance."""
    load_dotenv()
    api_key = os.getenv("MISTRAL_API_KEY")
    model = "mistral-embed"
    return MistralEmbedder(api_key=api_key, model=model)
