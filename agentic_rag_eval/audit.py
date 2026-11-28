"""The audit trail.

In a regulated deployment, "the model said so" is not an answer to a
reviewer. Every answered question leaves one JSONL record capturing the full
decision path:

* the correlation ``request_id`` (joins this record to the log stream),
* the question — **redacted**, never raw,
* what was retrieved (document ids and scores),
* what the verifier kept, what it dropped, and why each sentence was dropped,
* the quality score, the serving provider, token/cost/latency accounting.

Records are append-only, one JSON object per line, so the trail can be
shipped to any log store or diffed in review. Writing is best-effort by
design: an audit-store failure is logged loudly but never takes down the
answering path — the record of *that* failure is the log line itself.
"""

from __future__ import annotations

import json
import logging
from dataclasses import asdict, dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

logger = logging.getLogger(__name__)


@dataclass
class DroppedSentence:
    """One sentence the verifier removed, with the reason."""

    sentence: str
    reason: str


@dataclass
class AuditRecord:
    """One auditable pipeline run."""

    request_id: str
    pipeline: str
    question_redacted: str
    retrieved: list[dict[str, Any]] = field(default_factory=list)
    kept_sentences: list[str] = field(default_factory=list)
    dropped_sentences: list[DroppedSentence] = field(default_factory=list)
    answer_redacted: str = ""
    groundedness: float = 0.0
    attempts: int = 0
    served_by: str | None = None
    redactions: dict[str, int] = field(default_factory=dict)
    accounting: dict[str, Any] = field(default_factory=dict)
    # Degradation + safety detail (ADR 0004): every fallback that fired on
    # this run, every instruction-shaped sentence stripped from retrieved
    # documents, every cross-document conflict detected, and whether the
    # run ended in an explicit insufficient-evidence refusal.
    fallbacks: list[str] = field(default_factory=list)
    sanitized_sentences: list[str] = field(default_factory=list)
    conflicts: list[dict[str, str]] = field(default_factory=list)
    refused: bool = False
    timestamp: str = field(default_factory=lambda: datetime.now(UTC).isoformat())

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


class AuditTrail:
    """Appends :class:`AuditRecord` entries to a JSONL file."""

    def __init__(self, path: Path) -> None:
        self._path = Path(path)

    @property
    def path(self) -> Path:
        return self._path

    def record(self, entry: AuditRecord) -> None:
        """Append one record; failures are logged, never raised."""
        try:
            self._path.parent.mkdir(parents=True, exist_ok=True)
            with self._path.open("a", encoding="utf-8") as handle:
                handle.write(json.dumps(entry.to_dict(), default=str) + "\n")
        except OSError:
            logger.exception(
                "audit trail write failed",
                extra={"event": "audit_write_failed"},
            )


def read_audit_log(path: Path) -> list[dict[str, Any]]:
    """Read back a JSONL audit trail (used by tests and reviewers)."""
    entries: list[dict[str, Any]] = []
    for line in Path(path).read_text(encoding="utf-8").splitlines():
        if line.strip():
            entries.append(json.loads(line))
    return entries
