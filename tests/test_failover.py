"""Tests for the provider abstraction and dual-provider failover."""

import io
import json
import urllib.request
from typing import Any

import pytest

from agentic_rag_eval.config import Settings
from agentic_rag_eval.corpus import get_document
from agentic_rag_eval.providers import (
    FailoverProvider,
    MockProvider,
    OpenAICompatibleProvider,
    ProviderError,
)


def test_mock_provider_raises_when_configured_to_fail() -> None:
    provider = MockProvider(fail=True)
    with pytest.raises(ProviderError):
        provider.generate("anything", [get_document("bonds-basics")])


def test_failover_serves_from_secondary_when_primary_is_down() -> None:
    chain = FailoverProvider(
        MockProvider(name="primary", fail=True),
        MockProvider(name="backup"),
    )
    answer = chain.generate(
        "What happens to bond prices when interest rates rise?",
        [get_document("bonds-basics")],
    )
    assert "opposite direction" in answer
    assert chain.last_served_by == "backup"
    assert chain.failover_count == 1


def test_failover_uses_primary_when_healthy() -> None:
    chain = FailoverProvider(
        MockProvider(name="primary"),
        MockProvider(name="backup", fail=True),
    )
    chain.generate("What is a bond coupon?", [get_document("bonds-basics")])
    assert chain.last_served_by == "primary"
    assert chain.failover_count == 0


def test_openai_provider_requires_an_api_key(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("AGENTIC_RAG_API_KEY", raising=False)
    provider = OpenAICompatibleProvider()
    with pytest.raises(ProviderError):
        provider.generate("anything", [get_document("bonds-basics")])


class _FakeResponse(io.BytesIO):
    def __enter__(self) -> "_FakeResponse":
        return self

    def __exit__(self, *args: object) -> None:
        self.close()


def test_openai_provider_uses_backend_usage_when_reported(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    payload = {
        "choices": [{"message": {"content": "A grounded answer."}}],
        "usage": {"prompt_tokens": 321, "completion_tokens": 12},
    }

    def fake_urlopen(request: Any, timeout: float) -> _FakeResponse:
        return _FakeResponse(json.dumps(payload).encode("utf-8"))

    monkeypatch.setattr(urllib.request, "urlopen", fake_urlopen)
    provider = OpenAICompatibleProvider(Settings(api_key="test-key"))  # type: ignore[arg-type]
    answer = provider.generate("What is a bond?", [get_document("bonds-basics")])
    assert answer == "A grounded answer."
    assert provider.last_usage is not None
    assert provider.last_usage.prompt_tokens == 321
    assert provider.last_usage.completion_tokens == 12


def test_openai_provider_wraps_transport_failures(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def failing_urlopen(request: Any, timeout: float) -> _FakeResponse:
        raise OSError("connection refused")

    monkeypatch.setattr(urllib.request, "urlopen", failing_urlopen)
    provider = OpenAICompatibleProvider(Settings(api_key="test-key"))  # type: ignore[arg-type]
    with pytest.raises(ProviderError):
        provider.generate("What is a bond?", [get_document("bonds-basics")])


def test_failover_delegates_usage_to_the_serving_provider() -> None:
    chain = FailoverProvider(
        MockProvider(name="primary", fail=True),
        MockProvider(name="backup"),
    )
    chain.generate("What is a bond coupon?", [get_document("bonds-basics")])
    assert chain.last_usage is not None
    assert chain.last_usage == chain.secondary.last_usage
    assert chain.last_usage.total_tokens > 0
