"""Tests for embedding providers and factory wiring."""

from __future__ import annotations

import os
import sys
from pathlib import Path
from unittest.mock import MagicMock, patch

import numpy as np
import pytest

project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root))

from dotenv import load_dotenv  # noqa: E402

load_dotenv()

from src.components.embedding.embedding_client import (  # noqa: E402
    AzureCohereEmbedding,
    EmbeddingClient,
    LocalEmbeddingClient,
    LocalGemmaEmbedding,
    get_embedder,
)

# ---------------------------------------------------------------------------
# Routing logic
# ---------------------------------------------------------------------------


class TestEmbeddingClientRouting:
    """Azure-first, local-SentenceTransformer fallback."""

    def _make_embedder(
        self,
        azure_endpoint: str | None = None,
        azure_api_key: str | None = None,
        azure_model: str | None = None,
    ) -> EmbeddingClient:
        return EmbeddingClient(
            azure_endpoint=azure_endpoint,
            azure_api_key=azure_api_key,
            azure_model=azure_model,
            fallback_model_name="sentence-transformers/all-MiniLM-L6-v2",
        )

    def test_azure_success_skips_local(self):
        emb = self._make_embedder(
            azure_endpoint="https://fake.azure.com",
            azure_api_key="key",
            azure_model="embed-4.0",
        )
        azure_result = [[0.1, 0.2, 0.3]]
        with patch.object(AzureCohereEmbedding, "embed_batch", return_value=azure_result) as az_mock:
            with patch.object(LocalEmbeddingClient, "_local_embed") as local_mock:
                result = emb.embed_batch(["hello"])

        az_mock.assert_called_once()
        local_mock.assert_not_called()
        assert result == azure_result

    def test_azure_failure_falls_back_to_local(self):
        emb = self._make_embedder(
            azure_endpoint="https://fake.azure.com",
            azure_api_key="key",
        )
        local_result = [[0.4, 0.5, 0.6]]
        with patch.object(AzureCohereEmbedding, "embed_batch", side_effect=ConnectionError("timeout")):
            with patch.object(LocalEmbeddingClient, "_local_embed", return_value=local_result) as local_mock:
                result = emb.embed_batch(["hello"])

        local_mock.assert_called_once_with(["hello"])
        assert result == local_result

    def test_no_azure_goes_directly_to_local(self):
        emb = self._make_embedder()  # no azure config
        local_result = [[0.7, 0.8]]
        with patch.object(AzureCohereEmbedding, "embed_batch") as az_mock:
            with patch.object(LocalEmbeddingClient, "_local_embed", return_value=local_result):
                result = emb.embed_batch(["hello"])

        az_mock.assert_not_called()
        assert result == local_result

    def test_empty_input_returns_empty(self):
        emb = self._make_embedder()
        assert emb.embed_batch([]) == []

    def test_batching(self):
        emb = self._make_embedder()
        local_result = [[0.1, 0.2], [0.3, 0.4]]
        with patch.object(LocalEmbeddingClient, "_local_embed", return_value=local_result):
            result = emb.embed_batch(["a", "b"], batch_size=1)

        assert result == [[0.1, 0.2], [0.3, 0.4]]

    def test_embed_single_text(self):
        emb = self._make_embedder()
        with patch.object(emb, "embed_batch", return_value=[[0.9, 0.8]]) as batch_mock:
            result = emb.embed("hello")

        batch_mock.assert_called_once_with(["hello"], batch_size=1, input_type="search_query")
        assert result == [0.9, 0.8]

    def test_encode_single_string(self):
        emb = self._make_embedder()
        with patch.object(emb, "embed", return_value=[0.1, 0.2, 0.3]):
            result = emb.encode("hello")

        assert isinstance(result, np.ndarray)
        assert result.dtype == np.float32
        np.testing.assert_array_equal(result, np.array([0.1, 0.2, 0.3], dtype=np.float32))

    def test_encode_list_of_strings(self):
        emb = self._make_embedder()
        with patch.object(emb, "embed_batch", return_value=[[0.1, 0.2], [0.3, 0.4]]):
            result = emb.encode(["a", "b"])

        assert isinstance(result, np.ndarray)
        assert result.shape == (2, 2)
        assert result.dtype == np.float32


# ---------------------------------------------------------------------------
# Azure HTTP details
# ---------------------------------------------------------------------------


class TestAzureHttpEmbed:
    """Verify the Azure Cohere HTTP request is built correctly."""

    def _mock_post_success(self, embeddings=None):
        if embeddings is None:
            embeddings = [[0.1, 0.2, 0.3]]
        mock_resp = MagicMock()
        mock_resp.status_code = 200
        mock_resp.json.return_value = {
            "data": [{"embedding": e, "index": i} for i, e in enumerate(embeddings)],
            "model": "embed-4.0",
        }
        mock_resp.raise_for_status = MagicMock()
        return mock_resp

    def test_url_construction(self):
        emb = EmbeddingClient(
            azure_endpoint="https://my-endpoint.azure.com",
            azure_api_key="key123",
        )
        with patch(
            "src.components.embedding.azure_embedding_client.requests.post", return_value=self._mock_post_success()
        ) as mock_post:
            emb._providers[0]._azure_embed(["hello"], "search_document")

        url = mock_post.call_args[0][0]
        assert url == "https://my-endpoint.azure.com/v1/embeddings"

    def test_authorization_header(self):
        emb = EmbeddingClient(
            azure_endpoint="https://ep.com",
            azure_api_key="secret-key",
        )
        with patch(
            "src.components.embedding.azure_embedding_client.requests.post", return_value=self._mock_post_success()
        ) as mock_post:
            emb._providers[0]._azure_embed(["x"], "search_query")

        headers = mock_post.call_args[1]["headers"]
        assert headers["Authorization"] == "Bearer secret-key"
        assert headers["Content-Type"] == "application/json"

    def test_model_in_payload(self):
        emb = EmbeddingClient(
            azure_endpoint="https://ep.com",
            azure_api_key="k",
            azure_model="embed-4.0",
        )
        with patch(
            "src.components.embedding.azure_embedding_client.requests.post", return_value=self._mock_post_success()
        ) as mock_post:
            emb._providers[0]._azure_embed(["x"], "search_document")

        payload = mock_post.call_args[1]["json"]
        assert payload["model"] == "embed-4.0"

    def test_input_type_in_payload(self):
        emb = EmbeddingClient(
            azure_endpoint="https://ep.com",
            azure_api_key="k",
        )
        with patch(
            "src.components.embedding.azure_embedding_client.requests.post", return_value=self._mock_post_success()
        ) as mock_post:
            emb._providers[0]._azure_embed(["text"], "search_query")

        payload = mock_post.call_args[1]["json"]
        assert payload["input_type"] == "query"

    def test_multiple_texts(self):
        emb = EmbeddingClient(
            azure_endpoint="https://ep.com",
            azure_api_key="k",
        )
        mock_resp = self._mock_post_success([[0.1, 0.2], [0.3, 0.4]])
        with patch("src.components.embedding.azure_embedding_client.requests.post", return_value=mock_resp):
            result = emb._providers[0]._azure_embed(["a", "b"], "search_document")

        assert len(result) == 2
        assert result[0] == [0.1, 0.2]
        assert result[1] == [0.3, 0.4]

    def test_results_sorted_by_index(self):
        """Azure may return items out of order; verify sorting by index."""
        emb = EmbeddingClient(
            azure_endpoint="https://ep.com",
            azure_api_key="k",
        )
        mock_resp = MagicMock()
        mock_resp.json.return_value = {
            "data": [
                {"embedding": [0.9], "index": 1},
                {"embedding": [0.1], "index": 0},
            ]
        }
        mock_resp.raise_for_status = MagicMock()
        with patch("src.components.embedding.azure_embedding_client.requests.post", return_value=mock_resp):
            result = emb._providers[0]._azure_embed(["first", "second"], "search_document")

        assert result[0] == [0.1]
        assert result[1] == [0.9]

    def test_http_error_propagates(self):
        import requests as req

        emb = EmbeddingClient(
            azure_endpoint="https://ep.com",
            azure_api_key="k",
        )
        mock_resp = MagicMock()
        mock_resp.raise_for_status.side_effect = req.exceptions.HTTPError("429")
        with patch("src.components.embedding.azure_embedding_client.requests.post", return_value=mock_resp):
            with pytest.raises(req.exceptions.HTTPError):
                emb._providers[0]._azure_embed(["x"], "search_document")


# ---------------------------------------------------------------------------
# Local SentenceTransformer fallback
# ---------------------------------------------------------------------------


class TestLocalFallback:
    def test_lazy_loads_model(self):
        emb = LocalEmbeddingClient(model_name="sentence-transformers/all-MiniLM-L6-v2")
        assert emb._fallback_model is None

        mock_model = MagicMock()
        mock_model.encode.return_value = np.array([[0.1, 0.2]])
        with patch("src.components.embedding.embedding_client.SentenceTransformer", return_value=mock_model) as st_cls:
            result = emb._local_embed(["hello"])

        st_cls.assert_called_once_with("sentence-transformers/all-MiniLM-L6-v2")
        assert emb._fallback_model is mock_model
        assert result == [[0.1, 0.2]]

    def test_reuses_model(self):
        mock_model = MagicMock()
        mock_model.encode.return_value = np.array([[0.5]])
        emb = LocalEmbeddingClient()
        emb._fallback_model = mock_model

        with patch("src.components.embedding.embedding_client.SentenceTransformer") as st_cls:
            emb._local_embed(["test"])

        st_cls.assert_not_called()
        mock_model.encode.assert_called_once_with(["test"], convert_to_numpy=True)


# ---------------------------------------------------------------------------
# Input type defaults
# ---------------------------------------------------------------------------


class TestInputTypeDefaults:
    def test_embed_defaults_to_search_query(self):
        emb = EmbeddingClient(
            azure_endpoint="https://ep.com",
            azure_api_key="k",
        )
        with patch.object(AzureCohereEmbedding, "embed_batch", return_value=[[0.1]]) as az_mock:
            emb.embed("query text")

        az_mock.assert_called_once_with(["query text"], batch_size=1, input_type="search_query")

    def test_embed_batch_defaults_to_search_document(self):
        emb = EmbeddingClient(
            azure_endpoint="https://ep.com",
            azure_api_key="k",
        )
        with patch.object(AzureCohereEmbedding, "embed_batch", return_value=[[0.1]]) as az_mock:
            emb.embed_batch(["doc text"])

        az_mock.assert_called_once_with(["doc text"], batch_size=32, input_type="search_document")

    def test_encode_string_defaults_to_search_query(self):
        emb = EmbeddingClient(
            azure_endpoint="https://ep.com",
            azure_api_key="k",
        )
        with patch.object(emb, "embed", return_value=[0.1]) as embed_mock:
            emb.encode("query")

        embed_mock.assert_called_once_with("query", input_type="search_query")

    def test_encode_list_defaults_to_search_document(self):
        emb = EmbeddingClient(
            azure_endpoint="https://ep.com",
            azure_api_key="k",
        )
        with patch.object(emb, "embed_batch", return_value=[[0.1]]) as batch_mock:
            emb.encode(["doc"])

        batch_mock.assert_called_once_with(["doc"], batch_size=16, input_type="search_document")

    def test_encode_explicit_input_type_override(self):
        emb = EmbeddingClient(
            azure_endpoint="https://ep.com",
            azure_api_key="k",
        )
        with patch.object(emb, "embed_batch", return_value=[[0.1]]) as batch_mock:
            emb.encode(["augmented query"], input_type="search_query")

        batch_mock.assert_called_once_with(["augmented query"], batch_size=16, input_type="search_query")


# ---------------------------------------------------------------------------
# get_embedder factory
# ---------------------------------------------------------------------------


class TestGetEmbedderFactory:
    def test_azure_provider_from_env(self):
        env = {
            "EMBEDDING_PROVIDER": "azure",
            "AZURE_COHERE_API_ENDPOINT": "https://cohere.azure.com",
            "COHERE_API_KEY": "cohere-key",
            "AZURE_COHERE_MODEL": "embed-4.0",
        }
        with patch.dict(os.environ, env, clear=False):
            embedder = get_embedder()

        assert isinstance(embedder, AzureCohereEmbedding)
        assert embedder._endpoint == "https://cohere.azure.com"
        assert embedder._api_key == "cohere-key"
        assert embedder._model == "embed-4.0"

    def test_azure_provider_missing_env_falls_back_to_local_gemma(self):
        with patch.dict(
            os.environ,
            {
                "EMBEDDING_PROVIDER": "azure",
                "AZURE_COHERE_API_ENDPOINT": "",
                "COHERE_API_KEY": "",
                "AZURE_COHERE_MODEL": "",
            },
            clear=False,
        ):
            embedder = get_embedder()

        assert isinstance(embedder, LocalGemmaEmbedding)

    def test_local_gemma_provider_from_env(self):
        env = {
            "EMBEDDING_PROVIDER": "local_gemma",
            "LOCAL_EMBEDDING_MODEL": "google/embeddinggemma-300M",
            "HF_API_KEY": "fake-token",
        }
        with patch.dict(os.environ, env, clear=False):
            embedder = get_embedder()

        assert isinstance(embedder, LocalGemmaEmbedding)
        assert embedder._model_name == "google/embeddinggemma-300M"


# ---------------------------------------------------------------------------
# Consumer compatibility
# ---------------------------------------------------------------------------


class TestConsumerCompatibility:
    """Ensure consumers work with the new centralized embedder."""

    def test_mistral_indexer_retriever_uses_embedder(self):
        import importlib

        mock_emb = MagicMock(spec=EmbeddingClient)
        mock_emb.embed.return_value = [0.1, 0.2, 0.3]
        mock_emb.embed_batch.return_value = [[0.1, 0.2, 0.3]]
        dense_ir_module = importlib.import_module("src.pipelines.dense_rag.dense_indexer_retriever")

        with patch.object(dense_ir_module, "get_embedder", return_value=mock_emb):
            from src.pipelines.dense_rag.dense_indexer_retriever import DenseIndexerRetriever

            ir = DenseIndexerRetriever(top_k=3)

        assert ir.embedder is mock_emb
        result = ir.get_text_embedding("query")
        mock_emb.embed.assert_called_with("query", input_type="search_query")
        assert result == [0.1, 0.2, 0.3]

    def test_embeddings_namespace_routes_through_embedder(self):
        from src.components.inference.embedding_namespace import _EmbeddingsNamespace

        mock_emb = MagicMock()
        mock_emb.embed_batch.return_value = [[0.1], [0.2]]
        ns = _EmbeddingsNamespace()
        ns._embedder = mock_emb

        resp = ns.create(model="embed-4.0", inputs=["a", "b"])
        assert resp.data[0].embedding == [0.1]
        assert resp.data[1].embedding == [0.2]


# ---------------------------------------------------------------------------
# Integration tests (real API calls, skipped when credentials absent)
# ---------------------------------------------------------------------------

_has_cohere = bool(os.getenv("AZURE_COHERE_API_ENDPOINT") and os.getenv("COHERE_API_KEY"))


@pytest.mark.skipif(not _has_cohere, reason="Azure Cohere credentials not set")
def test_integration_azure_cohere_embed():
    """Real Azure Cohere embedding call."""
    with patch.dict(os.environ, {"EMBEDDING_PROVIDER": "azure"}, clear=False):
        embedder = get_embedder()
    result = embedder.embed("hello world")
    assert isinstance(result, list)
    assert len(result) > 0
    assert all(isinstance(v, float) for v in result)
    print(f"[Azure Cohere integration] dimension={len(result)}")


@pytest.mark.skipif(not _has_cohere, reason="Azure Cohere credentials not set")
def test_integration_azure_cohere_batch():
    """Real Azure Cohere batch embedding."""
    with patch.dict(os.environ, {"EMBEDDING_PROVIDER": "azure"}, clear=False):
        embedder = get_embedder()
    result = embedder.embed_batch(["hello", "world"])
    assert len(result) == 2
    assert len(result[0]) == len(result[1])
    print(f"[Azure Cohere batch] dimension={len(result[0])}, count={len(result)}")


@pytest.mark.skipif(not _has_cohere, reason="Azure Cohere credentials not set")
def test_integration_azure_cohere_encode():
    """Real Azure Cohere encode (numpy)."""
    with patch.dict(os.environ, {"EMBEDDING_PROVIDER": "azure"}, clear=False):
        embedder = get_embedder()
    result = embedder.encode(["hello", "world"])
    assert isinstance(result, np.ndarray)
    assert result.ndim == 2
    assert result.shape[0] == 2
    print(f"[Azure Cohere encode] shape={result.shape}")


def test_integration_local_fallback():
    """Real SentenceTransformer fallback (always available locally)."""
    embedder = EmbeddingClient(
        azure_endpoint=None,
        azure_api_key=None,
        fallback_model_name="sentence-transformers/all-MiniLM-L6-v2",
    )
    result = embedder.encode("hello world")
    assert isinstance(result, np.ndarray)
    assert result.ndim == 1
    assert result.shape[0] == 384  # all-MiniLM-L6-v2 dimension
    print(f"[Local fallback integration] dimension={result.shape[0]}")


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
