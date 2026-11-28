"""Tests for structured logging and request correlation."""

import json
import logging

from agentic_rag_eval.logging_config import (
    JsonFormatter,
    ensure_request_id,
    get_request_id,
    new_request_id,
    question_fingerprint,
    reset_request_id,
    set_request_id,
)


def _record(message: str = "hello", **extra: object) -> logging.LogRecord:
    record = logging.LogRecord(
        name="agentic_rag_eval.test",
        level=logging.INFO,
        pathname=__file__,
        lineno=1,
        msg=message,
        args=(),
        exc_info=None,
    )
    for key, value in extra.items():
        setattr(record, key, value)
    return record


def test_json_formatter_emits_parseable_json_with_core_fields() -> None:
    payload = json.loads(JsonFormatter().format(_record()))
    assert payload["level"] == "INFO"
    assert payload["logger"] == "agentic_rag_eval.test"
    assert payload["message"] == "hello"
    assert "ts" in payload


def test_json_formatter_includes_request_id_and_structured_extras() -> None:
    token = set_request_id("req-123")
    try:
        payload = json.loads(
            JsonFormatter().format(_record(event="run_completed", groundedness=1.0, latency_ms=4.2))
        )
    finally:
        reset_request_id(token)
    assert payload["request_id"] == "req-123"
    assert payload["event"] == "run_completed"
    assert payload["groundedness"] == 1.0
    assert payload["latency_ms"] == 4.2


def test_request_id_round_trip_and_generation() -> None:
    token = set_request_id(None)
    try:
        generated = ensure_request_id()
        assert generated
        assert get_request_id() == generated
        assert new_request_id() != generated
    finally:
        reset_request_id(token)


def test_question_fingerprint_hides_the_text() -> None:
    digest, length = question_fingerprint("a secret question")
    assert length == len("a secret question")
    assert "secret" not in digest
    assert len(digest) == 12
