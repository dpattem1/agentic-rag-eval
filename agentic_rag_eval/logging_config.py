"""Structured logging with request correlation.

One JSON object per line on stderr (stdout stays reserved for program
output — the eval table, CLI results): timestamp, level, logger, message,
the correlation ``request_id`` for the current request/run, and any
structured fields the caller attached via ``extra=``. A
:class:`contextvars.ContextVar` carries the request id across the API
layer, the agent graph, and the audit trail, so every log line and audit
record for one question can be joined by that id.

Deliberate privacy choice: raw user questions are never written to the log
stream. Callers log a short hash and the length instead; the audit trail
stores the *redacted* question for reviewers who need the text.
"""

from __future__ import annotations

import contextvars
import hashlib
import json
import logging
import sys
import uuid
from datetime import UTC, datetime
from typing import Any

_REQUEST_ID: contextvars.ContextVar[str | None] = contextvars.ContextVar(
    "agentic_rag_request_id", default=None
)

# Structured fields a caller may attach with logger.info(..., extra={...});
# anything else in the LogRecord is standard-library bookkeeping.
_EXTRA_FIELDS = (
    "event",
    "attempt",
    "served_by",
    "groundedness",
    "latency_ms",
    "cost_usd",
    "prompt_tokens",
    "completion_tokens",
    "dropped_sentences",
    "question_hash",
    "question_length",
    "pipeline",
)


def new_request_id() -> str:
    """Generate a fresh correlation id."""
    return uuid.uuid4().hex[:16]


def set_request_id(request_id: str | None) -> contextvars.Token[str | None]:
    """Bind a correlation id to the current context; returns a reset token."""
    return _REQUEST_ID.set(request_id)


def reset_request_id(token: contextvars.Token[str | None]) -> None:
    """Restore the correlation id captured by :func:`set_request_id`."""
    _REQUEST_ID.reset(token)


def get_request_id() -> str | None:
    """Return the correlation id bound to the current context, if any."""
    return _REQUEST_ID.get()


def ensure_request_id() -> str:
    """Return the current correlation id, generating and binding one if unset."""
    current = _REQUEST_ID.get()
    if current is None:
        current = new_request_id()
        _REQUEST_ID.set(current)
    return current


def question_fingerprint(question: str) -> tuple[str, int]:
    """Return (short hash, length) for logging a question without logging it."""
    digest = hashlib.sha256(question.encode("utf-8")).hexdigest()[:12]
    return digest, len(question)


class JsonFormatter(logging.Formatter):
    """Render log records as single-line JSON objects."""

    def format(self, record: logging.LogRecord) -> str:
        payload: dict[str, Any] = {
            "ts": datetime.fromtimestamp(record.created, tz=UTC).isoformat(),
            "level": record.levelname,
            "logger": record.name,
            "message": record.getMessage(),
            "request_id": get_request_id(),
        }
        for field_name in _EXTRA_FIELDS:
            value = getattr(record, field_name, None)
            if value is not None:
                payload[field_name] = value
        if record.exc_info:
            payload["exception"] = self.formatException(record.exc_info)
        return json.dumps(payload, default=str)


def configure_logging(level: str = "INFO") -> None:
    """Install the JSON formatter on the package logger tree (idempotent)."""
    handler = logging.StreamHandler(sys.stderr)
    handler.setFormatter(JsonFormatter())
    root = logging.getLogger("agentic_rag_eval")
    root.handlers = [handler]
    root.setLevel(level.upper())
    root.propagate = False


def get_logger(name: str) -> logging.Logger:
    """Return a package logger, configuring defaults on first use."""
    root = logging.getLogger("agentic_rag_eval")
    if not root.handlers:
        configure_logging()
    return logging.getLogger(name)
