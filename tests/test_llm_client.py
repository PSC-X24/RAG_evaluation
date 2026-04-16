"""Tests for centralized LLM providers and factory wiring."""

from __future__ import annotations

import sys
from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest

project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root))

import os  # noqa: E402

from dotenv import load_dotenv  # noqa: E402

load_dotenv()

from src.components.inference import LocalGemma, MistralAzure  # noqa: E402
from src.components.inference.azure_mistral_client import _ChatNamespace  # noqa: E402
from src.components.inference.embedding_namespace import _EmbeddingsNamespace  # noqa: E402
from src.components.inference.llm_client import LLMPipelineWrapper, get_default_llm, get_llm_client  # noqa: E402
from src.core.models.inference import ChatResponse as _ChatResponse, Choice as _Choice, Message as _Message  # noqa: E402

# ---------------------------------------------------------------------------
# _ChatResponse — dataclass shape tests
# ---------------------------------------------------------------------------


class TestChatResponse:
    """Verify the response dataclasses match how every consumer accesses them."""

    def test_choices_message_content_access(self):
        resp = _ChatResponse(choices=[_Choice(message=_Message(content="hello"))])
        assert resp.choices[0].message.content == "hello"

    def test_str_cast(self):
        """Consumers often do ``str(resp.choices[0].message.content)``."""
        resp = _ChatResponse(choices=[_Choice(message=_Message(content="world"))])
        assert str(resp.choices[0].message.content) == "world"

    def test_none_content(self):
        resp = _ChatResponse(choices=[_Choice(message=_Message(content=None))])
        assert resp.choices[0].message.content is None

    def test_strip_on_content(self):
        """Some consumers do ``content.strip() if content else ""``."""
        resp = _ChatResponse(choices=[_Choice(message=_Message(content="  padded  "))])
        content = resp.choices[0].message.content
        assert content.strip() == "padded"


# ---------------------------------------------------------------------------
# _ChatNamespace — routing logic
# ---------------------------------------------------------------------------


class TestChatNamespaceRouting:
    """Test current Azure-only chat namespace behavior."""

    def _make_namespace(
        self,
        azure_endpoint: str | None = None,
        azure_api_key: str | None = None,
        azure_model: str | None = None,
        mistral_client=None,
    ) -> _ChatNamespace:
        return _ChatNamespace(azure_endpoint, azure_api_key, azure_model, mistral_client)

    def test_azure_success(self):
        ns = self._make_namespace(
            azure_endpoint="https://fake.azure.com",
            azure_api_key="az-key",
            azure_model="model-x",
            mistral_client=None,
        )
        azure_resp = _ChatResponse(choices=[_Choice(message=_Message(content="from azure"))])
        with patch.object(ns, "_azure_complete", return_value=azure_resp) as az_mock:
            result = ns.complete(model="ignored", messages=[{"role": "user", "content": "hi"}])

        az_mock.assert_called_once()
        assert result.choices[0].message.content == "from azure"

    def test_azure_failure_raises_runtime_after_retries(self):
        ns = self._make_namespace(
            azure_endpoint="https://fake.azure.com",
            azure_api_key="az-key",
            mistral_client=None,
        )
        with patch.object(ns, "_azure_complete", side_effect=ConnectionError("timeout")) as az_mock:
            with pytest.raises(RuntimeError, match="Azure chat completion failed"):
                ns.complete(model="ignored", messages=[{"role": "user", "content": "hi"}])
        assert az_mock.call_count == 3

    def test_missing_azure_credentials_raises_runtime(self):
        ns = self._make_namespace(
            azure_endpoint=None,
            azure_api_key=None,
            mistral_client=None,
        )
        with pytest.raises(RuntimeError, match="Azure credentials not configured"):
            ns.complete(model="ignored", messages=[])


# ---------------------------------------------------------------------------
# _ChatNamespace._azure_complete — HTTP details
# ---------------------------------------------------------------------------


class TestAzureHttpCall:
    """Verify the Azure HTTP request is built correctly."""

    def _mock_post_success(self, content="azure answer"):
        mock_resp = MagicMock()
        mock_resp.status_code = 200
        mock_resp.json.return_value = {
            "choices": [{"message": {"content": content}}],
        }
        mock_resp.raise_for_status = MagicMock()
        return mock_resp

    def test_url_construction(self):
        ns = _ChatNamespace("https://my-endpoint.azure.com", "key123", "model-abc", None)
        with patch(
            "src.components.inference.azure_mistral_client.requests.post", return_value=self._mock_post_success()
        ) as mock_post:
            ns._azure_complete(messages=[{"role": "user", "content": "hi"}])

        call_args = mock_post.call_args
        assert call_args[0][0] == "https://my-endpoint.azure.com/v1/chat/completions"

    def test_authorization_header(self):
        ns = _ChatNamespace("https://ep.com", "secret-key", None, None)
        with patch(
            "src.components.inference.azure_mistral_client.requests.post", return_value=self._mock_post_success()
        ) as mock_post:
            ns._azure_complete(messages=[])

        headers = mock_post.call_args[1]["headers"]
        assert headers["Authorization"] == "Bearer secret-key"
        assert headers["Content-Type"] == "application/json"

    def test_model_in_payload(self):
        ns = _ChatNamespace("https://ep.com", "k", "my-model", None)
        with patch(
            "src.components.inference.azure_mistral_client.requests.post", return_value=self._mock_post_success()
        ) as mock_post:
            ns._azure_complete(messages=[{"role": "user", "content": "x"}])

        payload = mock_post.call_args[1]["json"]
        assert payload["model"] == "my-model"

    def test_no_model_when_none(self):
        ns = _ChatNamespace("https://ep.com", "k", None, None)
        with patch(
            "src.components.inference.azure_mistral_client.requests.post", return_value=self._mock_post_success()
        ) as mock_post:
            ns._azure_complete(messages=[])

        payload = mock_post.call_args[1]["json"]
        assert "model" not in payload

    def test_temperature_forwarded(self):
        ns = _ChatNamespace("https://ep.com", "k", None, None)
        with patch(
            "src.components.inference.azure_mistral_client.requests.post", return_value=self._mock_post_success()
        ) as mock_post:
            ns._azure_complete(messages=[], temperature=0.7)

        payload = mock_post.call_args[1]["json"]
        assert payload["temperature"] == 0.7

    def test_default_max_tokens(self):
        ns = _ChatNamespace("https://ep.com", "k", None, None)
        with patch(
            "src.components.inference.azure_mistral_client.requests.post", return_value=self._mock_post_success()
        ) as mock_post:
            ns._azure_complete(messages=[])

        payload = mock_post.call_args[1]["json"]
        assert payload["max_tokens"] == 8192

    def test_response_wrapping(self):
        ns = _ChatNamespace("https://ep.com", "k", None, None)
        with patch(
            "src.components.inference.azure_mistral_client.requests.post",
            return_value=self._mock_post_success("hello azure"),
        ):
            result = ns._azure_complete(messages=[])

        assert isinstance(result, _ChatResponse)
        assert result.choices[0].message.content == "hello azure"

    def test_http_error_propagates(self):
        import requests as req

        ns = _ChatNamespace("https://ep.com", "k", None, None)
        mock_resp = MagicMock()
        mock_resp.raise_for_status.side_effect = req.exceptions.HTTPError("429 Too Many Requests")
        with patch("src.components.inference.azure_mistral_client.requests.post", return_value=mock_resp):
            with pytest.raises(req.exceptions.HTTPError):
                ns._azure_complete(messages=[])


# ---------------------------------------------------------------------------
# _EmbeddingsNamespace
# ---------------------------------------------------------------------------


class TestEmbeddingsNamespace:
    def test_delegates_to_fallback_embedder(self):
        mock_embedder = MagicMock()
        mock_embedder.embed_batch.return_value = [[0.1, 0.2], [0.3, 0.4]]
        ns = _EmbeddingsNamespace()
        ns._embedder = mock_embedder

        result = ns.create(model="any-model", inputs=["hello", "world"])
        mock_embedder.embed_batch.assert_called_once_with(["hello", "world"])
        assert len(result.data) == 2
        assert result.data[0].embedding == [0.1, 0.2]
        assert result.data[1].embedding == [0.3, 0.4]

    def test_lazy_loads_embedder(self):
        ns = _EmbeddingsNamespace()
        assert ns._embedder is None
        mock_embedder = MagicMock()
        mock_embedder.embed_batch.return_value = [[0.5]]
        with patch("src.components.embedding.embedding_client.get_embedder", return_value=mock_embedder):
            result = ns.create(model="m", inputs=["x"])
        assert ns._embedder is mock_embedder
        assert result.data[0].embedding == [0.5]


# ---------------------------------------------------------------------------
# get_llm_client — factory / env-var tests
# ---------------------------------------------------------------------------


class TestGetLlmClientFactory:
    def test_provider_local_gemma_returns_local_client(self):
        env = {
            "LLM_PROVIDER": "local_gemma",
            "LOCAL_LLM_MODEL": "google/gemma-3-4b-it",
            "LOCAL_LLM_DEVICE": "cpu",
        }
        with patch.dict(os.environ, env, clear=False):
            client = get_llm_client()
        assert isinstance(client, LocalGemma)

    def test_provider_azure_returns_mistral_azure(self):
        env = {
            "LLM_PROVIDER": "azure",
            "AZURE_MISTRALAI_API_ENDPOINT": "https://az.com",
            "AZURE_MISTRALAI_API_KEY": "az-key",
            "AZURE_MISTRALAI_MODEL": "az-model",
            "MISTRAL_API_KEY": "",
        }
        with patch.dict(os.environ, env, clear=False):
            client = get_llm_client()

        assert isinstance(client, MistralAzure)
        assert client.chat._azure_endpoint == "https://az.com"
        assert client.chat._azure_api_key == "az-key"
        assert client.chat._azure_model == "az-model"

    def test_provider_azure_missing_credentials_raises(self):
        with patch.dict(
            os.environ,
            {
                "LLM_PROVIDER": "azure",
                "AZURE_MISTRALAI_API_ENDPOINT": "",
                "AZURE_MISTRALAI_API_KEY": "",
                "AZURE_MISTRALAI_MODEL": "",
                "MISTRAL_API_KEY": "",
            },
            clear=False,
        ):
            with pytest.raises(ValueError, match="No LLM credentials found"):
                get_llm_client()


# ---------------------------------------------------------------------------
# Consumer compatibility — verify updated constructors still work
# ---------------------------------------------------------------------------


class TestConsumerCompatibility:
    """Ensure the refactored classes can be instantiated and use the client.

    ``patch`` must target **where the name is resolved** when the consumer runs:
    e.g. ``get_llm_client`` in ``src.components.inference.llm_client`` for
    :class:`LLMPipelineWrapper`, or in each ``src.components.augmentation.*``
    submodule for HyDE / propositions / reference resolver.
    """

    @staticmethod
    def _mock_client() -> MagicMock:
        return MagicMock(spec=MistralAzure)

    def test_mistral_inference_no_api_key(self):
        mc = self._mock_client()
        with patch("src.components.inference.mistral_inference.get_llm_client", return_value=mc):
            from src.components.inference.mistral_inference import MistralInference

            inf = MistralInference(model="mistral-medium")
        assert inf.client is mc
        assert inf.model == "mistral-medium"

    def test_llm_pipeline_wrapper(self):
        mc = self._mock_client()
        wrapper = LLMPipelineWrapper(mc, "mistral-medium")
        assert wrapper.client is mc
        assert wrapper.model == "mistral-medium"

    def test_get_default_llm_factory(self):
        mc = self._mock_client()
        with patch("src.components.inference.llm_client.get_llm_client", return_value=mc), patch.dict(
            os.environ, {"LOCAL_LLM_MODEL": "google/gemma-3-4b-it"}, clear=False
        ):
            wrapper = get_default_llm()
        assert wrapper.client is mc
        assert wrapper.model == "google/gemma-3-4b-it"

    def test_reference_resolver_accepts_api_key(self):
        mc = self._mock_client()
        with patch(
            "src.components.augmentation.reference_resolver.reference_resolver.get_llm_client",
            return_value=mc,
        ):
            from src.components.augmentation.reference_resolver import ReferenceResolver

            resolver = ReferenceResolver(api_key="ignored-key", model="mistral-small-latest")
        assert resolver.client is mc
        assert resolver.model == "mistral-small-latest"

    def test_reference_resolver_no_args(self):
        mc = self._mock_client()
        with patch(
            "src.components.augmentation.reference_resolver.reference_resolver.get_llm_client",
            return_value=mc,
        ):
            from src.components.augmentation.reference_resolver import ReferenceResolver

            resolver = ReferenceResolver()
        assert resolver.client is mc

    def test_proposition_extractor_accepts_api_key(self):
        mc = self._mock_client()
        with patch(
            "src.components.augmentation.propositions.propositions.get_llm_client",
            return_value=mc,
        ):
            from src.components.augmentation.propositions import PropositionExtractor

            ext = PropositionExtractor(api_key="ignored", model="mistral-small-latest")
        assert ext.client is mc

    def test_proposition_extractor_no_args(self):
        mc = self._mock_client()
        with patch(
            "src.components.augmentation.propositions.propositions.get_llm_client",
            return_value=mc,
        ):
            from src.components.augmentation.propositions import PropositionExtractor

            ext = PropositionExtractor()
        assert ext.client is mc

    def test_hyde_accepts_api_key(self):
        mc = self._mock_client()
        with patch(
            "src.components.augmentation.hyde.hyde.get_llm_client",
            return_value=mc,
        ):
            from src.components.augmentation.hyde import HyDE

            h = HyDE(api_key="ignored", model="mistral-small-latest", num_hypothetical_docs=2)
        assert h.client is mc
        assert h.num_hypothetical_docs == 2

    def test_hyde_no_api_key(self):
        mc = self._mock_client()
        with patch(
            "src.components.augmentation.hyde.hyde.get_llm_client",
            return_value=mc,
        ):
            from src.components.augmentation.hyde import HyDE

            h = HyDE()
        assert h.client is mc


# ---------------------------------------------------------------------------
# End-to-end fallback scenario (mocked HTTP, mocked Mistral SDK)
# ---------------------------------------------------------------------------


class TestFallbackEndToEnd:
    """Simulate a full Azure flow without real API calls."""

    def test_azure_success_end_to_end(self):
        client = MistralAzure(
            azure_endpoint="https://ep.azure.com",
            azure_api_key="az-secret",
            azure_model="az-model",
            mistral_api_key=None,
        )
        mock_http_resp = MagicMock()
        mock_http_resp.status_code = 200
        mock_http_resp.json.return_value = {"choices": [{"message": {"content": "azure says hi"}}]}
        mock_http_resp.raise_for_status = MagicMock()

        with patch("src.components.inference.azure_mistral_client.requests.post", return_value=mock_http_resp):
            resp = client.chat.complete(model="any", messages=[{"role": "user", "content": "test"}])

        assert resp.choices[0].message.content == "azure says hi"

    def test_azure_failure_end_to_end_raises_runtime(self):
        client = MistralAzure(
            azure_endpoint="https://ep.azure.com",
            azure_api_key="az-secret",
        )
        with patch("src.components.inference.azure_mistral_client.requests.post", side_effect=ConnectionError("offline")):
            with pytest.raises(RuntimeError, match="Azure chat completion failed"):
                client.chat.complete(model="ignored", messages=[{"role": "user", "content": "test"}])


# ---------------------------------------------------------------------------
# Integration tests — real API calls (skipped when credentials absent)
# ---------------------------------------------------------------------------

_has_azure = bool(os.getenv("AZURE_MISTRALAI_API_ENDPOINT") and os.getenv("AZURE_MISTRALAI_API_KEY"))
@pytest.mark.skipif(not _has_azure, reason="Azure Mistral credentials not set")
def test_integration_azure_chat():
    """Real Azure chat completion (no fallback)."""
    client = get_llm_client()
    resp = client.chat.complete(
        model="mistral-medium",
        messages=[{"role": "user", "content": "Reply with exactly: pong"}],
    )
    content = resp.choices[0].message.content
    assert content is not None
    assert len(content.strip()) > 0
    print(f"[Azure integration] response: {content.strip()!r}")


_has_cohere = bool(os.getenv("AZURE_COHERE_API_ENDPOINT") and os.getenv("COHERE_API_KEY"))


@pytest.mark.skipif(
    not _has_cohere,
    reason="No embedding credentials set (AZURE_COHERE + COHERE_API_KEY)",
)
def test_integration_embeddings():
    """Real embeddings call via the centralized embedding client."""
    client = get_llm_client()
    resp = client.embeddings.create(model="embed-4.0", inputs=["hello world"])
    assert len(resp.data) == 1
    assert resp.data[0].embedding is not None
    assert len(resp.data[0].embedding) > 0
    print(f"[Embeddings integration] dimension={len(resp.data[0].embedding)}")


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
