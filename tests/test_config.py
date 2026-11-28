"""Tests for the centralised settings model."""

import pytest
from pydantic import ValidationError

from agentic_rag_eval.config import Settings, get_settings


def test_settings_defaults_are_offline_and_sane() -> None:
    settings = Settings()
    assert settings.model == "gpt-4o-mini"
    assert settings.max_attempts == 2
    assert settings.has_remote_provider is False
    assert settings.audit_log_path is None


def test_settings_read_environment(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("AGENTIC_RAG_MODEL", "my-model")
    monkeypatch.setenv("AGENTIC_RAG_MAX_ATTEMPTS", "3")
    settings = Settings()
    assert settings.model == "my-model"
    assert settings.max_attempts == 3


def test_api_key_is_a_secret_and_enables_remote(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("AGENTIC_RAG_API_KEY", "sk-test-value")
    settings = Settings()
    assert settings.has_remote_provider is True
    # The secret must not leak through the model's repr.
    assert "sk-test-value" not in repr(settings)


def test_out_of_range_values_are_rejected(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("AGENTIC_RAG_MAX_ATTEMPTS", "99")
    with pytest.raises(ValidationError):
        Settings()


def test_get_settings_is_a_cached_singleton() -> None:
    assert get_settings() is get_settings()
