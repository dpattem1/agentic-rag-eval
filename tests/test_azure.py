"""Tests for the Azure OpenAI provider adapter.

All tests use a fake transport (the same ``urllib.request.urlopen`` seam
the OpenAI-compatible provider tests use): no network, no real Azure.
"""

import io
import json
import urllib.request
from typing import Any

import pytest

from agentic_rag_eval.config import Settings
from agentic_rag_eval.corpus import get_document
from agentic_rag_eval.providers import (
    AzureOpenAIProvider,
    FailoverProvider,
    MockProvider,
    ProviderError,
    default_provider,
)


def _azure_settings(**overrides: Any) -> Settings:
    values: dict[str, Any] = {
        "azure_openai_endpoint": "https://example.openai.azure.com",
        "azure_openai_deployment": "my-deployment",
        "azure_openai_api_key": "test-azure-key",
    }
    values.update(overrides)
    return Settings(**values)


class _FakeResponse(io.BytesIO):
    def __enter__(self) -> "_FakeResponse":
        return self

    def __exit__(self, *args: object) -> None:
        self.close()


def test_azure_provider_requires_full_configuration(monkeypatch: pytest.MonkeyPatch) -> None:
    for var in (
        "AGENTIC_RAG_AZURE_OPENAI_ENDPOINT",
        "AGENTIC_RAG_AZURE_OPENAI_DEPLOYMENT",
        "AGENTIC_RAG_AZURE_OPENAI_API_KEY",
    ):
        monkeypatch.delenv(var, raising=False)
    provider = AzureOpenAIProvider(Settings())
    with pytest.raises(ProviderError):
        provider.generate("anything", [get_document("bonds-basics")])


def test_azure_request_shape_url_headers_and_payload(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    captured: dict[str, Any] = {}
    payload = {
        "choices": [{"message": {"content": "A grounded Azure answer."}}],
        "usage": {"prompt_tokens": 210, "completion_tokens": 9},
    }

    def fake_urlopen(request: Any, timeout: float) -> _FakeResponse:
        captured["url"] = request.full_url
        captured["api_key"] = request.get_header("Api-key")
        captured["authorization"] = request.get_header("Authorization")
        captured["body"] = json.loads(request.data.decode("utf-8"))
        return _FakeResponse(json.dumps(payload).encode("utf-8"))

    monkeypatch.setattr(urllib.request, "urlopen", fake_urlopen)
    provider = AzureOpenAIProvider(_azure_settings())
    answer = provider.generate("What is a bond?", [get_document("bonds-basics")])

    assert answer == "A grounded Azure answer."
    # Deployment in the path, API version in the query — the Azure shape.
    assert captured["url"] == (
        "https://example.openai.azure.com/openai/deployments/my-deployment"
        "/chat/completions?api-version=2024-10-21"
    )
    # Azure authenticates with an api-key header, not a bearer token.
    assert captured["api_key"] == "test-azure-key"
    assert captured["authorization"] is None
    # The deployment selects the model, so no model field is sent.
    assert "model" not in captured["body"]
    assert captured["body"]["messages"][1]["role"] == "user"
    assert provider.last_usage is not None
    assert provider.last_usage.prompt_tokens == 210
    assert provider.last_usage.completion_tokens == 9


def test_azure_provider_wraps_transport_failures(monkeypatch: pytest.MonkeyPatch) -> None:
    def failing_urlopen(request: Any, timeout: float) -> _FakeResponse:
        raise OSError("connection refused")

    monkeypatch.setattr(urllib.request, "urlopen", failing_urlopen)
    provider = AzureOpenAIProvider(_azure_settings())
    with pytest.raises(ProviderError):
        provider.generate("What is a bond?", [get_document("bonds-basics")])


def test_azure_participates_in_failover(monkeypatch: pytest.MonkeyPatch) -> None:
    def failing_urlopen(request: Any, timeout: float) -> _FakeResponse:
        raise OSError("azure unavailable")

    monkeypatch.setattr(urllib.request, "urlopen", failing_urlopen)
    chain = FailoverProvider(
        AzureOpenAIProvider(_azure_settings()),
        MockProvider(name="backup"),
    )
    answer = chain.generate(
        "What happens to bond prices when interest rates rise?",
        [get_document("bonds-basics")],
    )
    assert "opposite direction" in answer
    assert chain.last_served_by == "backup"
    assert chain.failover_count == 1


def test_default_provider_prefers_azure_when_configured() -> None:
    chain = default_provider(_azure_settings(api_key="openai-key"))
    assert isinstance(chain, FailoverProvider)
    assert isinstance(chain.primary, AzureOpenAIProvider)


def test_default_provider_uses_azure_without_an_openai_key() -> None:
    chain = default_provider(_azure_settings())
    assert isinstance(chain, FailoverProvider)
    assert isinstance(chain.primary, AzureOpenAIProvider)
    assert isinstance(chain.secondary, MockProvider)
