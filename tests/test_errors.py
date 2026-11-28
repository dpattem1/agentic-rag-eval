"""Tests for the exception hierarchy and the API's error mapping."""

import pytest
from fastapi.testclient import TestClient

import agentic_rag_eval.api as api_module
from agentic_rag_eval.corpus import get_document
from agentic_rag_eval.errors import (
    AgenticRagError,
    ProviderError,
    ToolError,
    UnknownDocumentError,
)
from agentic_rag_eval.tools import build_default_registry

client = TestClient(api_module.app)


def test_exception_hierarchy_roots_at_one_base() -> None:
    for exc_type in (ProviderError, ToolError, UnknownDocumentError):
        assert issubclass(exc_type, AgenticRagError)


def test_unknown_document_error_is_also_a_key_error() -> None:
    with pytest.raises(UnknownDocumentError):
        get_document("no-such-doc")
    with pytest.raises(KeyError):  # backward-compatible contract
        get_document("no-such-doc")


def test_unknown_tool_raises_tool_error() -> None:
    registry = build_default_registry()
    with pytest.raises(ToolError):
        registry.call("no_such_tool")


def test_blank_question_is_a_422() -> None:
    response = client.post("/ask", json={"question": "   "})
    assert response.status_code == 422


def test_empty_and_oversized_questions_are_422() -> None:
    assert client.post("/ask", json={"question": ""}).status_code == 422
    assert client.post("/ask", json={"question": "x" * 2001}).status_code == 422


def test_missing_question_field_is_a_422() -> None:
    assert client.post("/ask", json={}).status_code == 422


class _FailingGraph:
    def run(self, question: str) -> None:
        raise ProviderError("simulated upstream outage")


def test_provider_failure_maps_to_502_with_uniform_error_body(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(api_module, "_graph", _FailingGraph())
    response = client.post("/ask", json={"question": "What is a bond?"})
    assert response.status_code == 502
    error = response.json()["error"]
    assert error["code"] == "provider_unavailable"
    assert "simulated upstream outage" in error["message"]
    assert error["request_id"]


def test_request_id_header_is_echoed_and_matches_the_body() -> None:
    response = client.post(
        "/ask",
        json={"question": "What is a bond coupon?"},
        headers={"X-Request-ID": "trace-abc-123"},
    )
    assert response.status_code == 200
    assert response.headers["X-Request-ID"] == "trace-abc-123"
    assert response.json()["request_id"] == "trace-abc-123"


def test_ask_response_carries_accounting_and_verification_detail() -> None:
    response = client.post(
        "/ask",
        json={"question": "What happens to bond prices when interest rates rise?"},
    )
    assert response.status_code == 200
    body = response.json()
    assert body["usage"]["total_tokens"] > 0
    assert body["latency_ms"] >= 0
    assert body["cost_usd"] >= 0
    # The verifier dropped the provider's unsupported boilerplate sentence.
    assert body["dropped_sentences"]
    assert all(d["reason"] for d in body["dropped_sentences"])
