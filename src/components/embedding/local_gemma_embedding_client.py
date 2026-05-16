"""Local EmbeddingGemma client."""

from __future__ import annotations

import numpy as np

from src.core.architecture.embedding import EmbeddingClientBase


class LocalGemmaEmbedding(EmbeddingClientBase):
    """Local embedding client backed by EmbeddingGemma sentence-transformer."""

    def __init__(
        self,
        *,
        model_name: str = "google/embeddinggemma-300M",
        hf_api_key: str | None = None,
        device: str | None = None,
        normalize_embeddings: bool = False,
    ) -> None:
        self._model_name = model_name
        self._hf_api_key = hf_api_key
        self._device = device
        self._normalize_embeddings = normalize_embeddings
        self._model = None

    def _resolve_device(self) -> str:
        if self._device:
            return self._device
        try:
            import torch

            return "cuda" if torch.cuda.is_available() else "cpu"
        except Exception:
            return "cpu"

    def _load_model(self):
        if self._model is not None:
            return self._model
        if self._hf_api_key:
            try:
                from huggingface_hub import login

                login(token=self._hf_api_key, add_to_git_credential=False)
            except Exception as exc:
                raise RuntimeError("Failed to authenticate to Hugging Face Hub for local Gemma embeddings.") from exc
        try:
            from sentence_transformers import SentenceTransformer

            self._model = SentenceTransformer(self._model_name, device=self._resolve_device())
        except Exception as exc:
            raise RuntimeError(f"Failed to load local embedding model '{self._model_name}'.") from exc
        return self._model

    def embed(self, text: str, input_type: str = "search_query") -> list[float]:
        _ = input_type
        return self.embed_batch([text], batch_size=1)[0]

    def embed_batch(
        self,
        texts: list[str],
        batch_size: int = 32,
        input_type: str = "search_document",
    ) -> list[list[float]]:
        _ = input_type
        if not texts:
            return []
        model = self._load_model()
        embeddings: np.ndarray = model.encode(
            texts,
            batch_size=batch_size,
            convert_to_numpy=True,
            normalize_embeddings=self._normalize_embeddings,
        )
        return embeddings.tolist()

    def encode(
        self,
        texts: str | list[str],
        batch_size: int = 16,
        input_type: str | None = None,
    ) -> np.ndarray:
        _ = input_type
        if isinstance(texts, str):
            return np.array(self.embed(texts), dtype=np.float32)
        return np.array(self.embed_batch(texts, batch_size=batch_size), dtype=np.float32)
