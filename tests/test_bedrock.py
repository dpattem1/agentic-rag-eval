"""Tests for the AWS Bedrock provider adapter (Converse API).

All tests inject a fake transport (the seam the provider is built
around): no network, no boto3, no AWS credentials.
"""

from typing import Any

import pytest

from agentic_rag_eval.config import Settings
from agentic_rag_eval.corpus import get_document
from agentic_rag_eval.providers import (
    AzureOpenAIProvider,
    BedrockProvider,
    FailoverProvider,
    MockProvider,
    ProviderError,
    default_provider,
)


def _bedrock_settings(**overrides: Any) -> Settings:
    values: dict[str, Any] = {"bedrock_model_id": "test-model-id"}
    values.update(overrides)
    return Settings(**values)


def _converse_response(text: str = "A grounded Bedrock answer.") -> dict[str, Any]:
    return {
        "output": {"message": {"role": "assistant", "content": [{"text": text}]}},
        "stopReason": "end_turn",
        "usage": {"inputTokens": 180, "outputTokens": 7, "totalTokens": 187},
    }


def test_bedrock_provider_requires_a_model_id() -> None:
    provider = BedrockProvider(Settings(), transport=lambda request: _converse_response())
    with pytest.raises(ProviderError):
        provider.generate("anything", [get_document("bonds-basics")])


def test_bedrock_request_shape_converse() -> None:
    captured: dict[str, Any] = {}

    def fake_transport(request: dict[str, Any]) -> dict[str, Any]:
        captured.update(request)
        return _converse_response()

    provider = BedrockProvider(_bedrock_settings(), transport=fake_transport)
    answer = provider.generate("What is a bond?", [get_document("bonds-basics")])

    assert answer == "A grounded Bedrock answer."
    # The Converse shape: modelId + content-block messages + system blocks
    # + inferenceConfig — none of the chat-completions fields.
    assert captured["modelId"] == "test-model-id"
    assert "model" not in captured
    assert captured["system"] == [{"text": "Answer using only the provided context. Be concise."}]
    (message,) = captured["messages"]
    assert message["role"] == "user"
    (block,) = message["content"]
    assert block["text"].startswith("Context:\n")
    assert block["text"].endswith("Question: What is a bond?")
    assert captured["inferenceConfig"] == {"temperature": 0, "maxTokens": 1024}
    # Usage is mapped from the Converse token field names.
    assert provider.last_usage is not None
    assert provider.last_usage.prompt_tokens == 180
    assert provider.last_usage.completion_tokens == 7


def test_bedrock_max_tokens_comes_from_settings() -> None:
    captured: dict[str, Any] = {}

    def fake_transport(request: dict[str, Any]) -> dict[str, Any]:
        captured.update(request)
        return _converse_response()

    provider = BedrockProvider(_bedrock_settings(bedrock_max_tokens=256), transport=fake_transport)
    provider.generate("What is a bond?", [get_document("bonds-basics")])
    assert captured["inferenceConfig"]["maxTokens"] == 256


def test_bedrock_joins_multiple_text_blocks_and_estimates_usage() -> None:
    def fake_transport(request: dict[str, Any]) -> dict[str, Any]:
        return {
            "output": {
                "message": {
                    "role": "assistant",
                    "content": [{"text": "First. "}, {"text": "Second."}],
                }
            }
            # No usage block: the provider falls back to estimation.
        }

    provider = BedrockProvider(_bedrock_settings(), transport=fake_transport)
    answer = provider.generate("What is a bond?", [get_document("bonds-basics")])
    assert answer == "First. Second."
    assert provider.last_usage is not None
    assert provider.last_usage.total_tokens > 0


def test_bedrock_transport_failure_maps_to_provider_error() -> None:
    def failing_transport(request: dict[str, Any]) -> dict[str, Any]:
        raise RuntimeError("throttling exception")

    provider = BedrockProvider(_bedrock_settings(), transport=failing_transport)
    with pytest.raises(ProviderError):
        provider.generate("What is a bond?", [get_document("bonds-basics")])


def test_bedrock_malformed_response_maps_to_provider_error() -> None:
    def empty_transport(request: dict[str, Any]) -> dict[str, Any]:
        return {"output": {"message": {"content": []}}}

    provider = BedrockProvider(_bedrock_settings(), transport=empty_transport)
    with pytest.raises(ProviderError):
        provider.generate("What is a bond?", [get_document("bonds-basics")])

    def shapeless_transport(request: dict[str, Any]) -> dict[str, Any]:
        return {"unexpected": True}

    provider = BedrockProvider(_bedrock_settings(), transport=shapeless_transport)
    with pytest.raises(ProviderError):
        provider.generate("What is a bond?", [get_document("bonds-basics")])


def test_bedrock_participates_in_failover() -> None:
    def failing_transport(request: dict[str, Any]) -> dict[str, Any]:
        raise RuntimeError("bedrock unavailable")

    chain = FailoverProvider(
        BedrockProvider(_bedrock_settings(), transport=failing_transport),
        MockProvider(name="backup"),
    )
    answer = chain.generate(
        "What happens to bond prices when interest rates rise?",
        [get_document("bonds-basics")],
    )
    assert "opposite direction" in answer
    assert chain.last_served_by == "backup"
    assert chain.failover_count == 1


def test_default_provider_prefers_bedrock_over_openai_compatible() -> None:
    chain = default_provider(_bedrock_settings(api_key="openai-key"))
    assert isinstance(chain, FailoverProvider)
    assert isinstance(chain.primary, BedrockProvider)


def test_default_provider_prefers_azure_over_bedrock() -> None:
    settings = _bedrock_settings(
        azure_openai_endpoint="https://example.openai.azure.com",
        azure_openai_deployment="my-deployment",
        azure_openai_api_key="test-azure-key",
    )
    chain = default_provider(settings)
    assert isinstance(chain, FailoverProvider)
    assert isinstance(chain.primary, AzureOpenAIProvider)
