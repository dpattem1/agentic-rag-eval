"""PII and secret redaction.

In a regulated deployment, retrieved documents and model outputs can contain
personal data or credentials that must never reach an end user, a log file,
or an audit record verbatim. This layer scans text for the common shapes —
email addresses, SSNs, phone numbers, payment-card numbers (Luhn-checked so
ordinary long numbers survive), and API-key-shaped secrets — and replaces
each match with a typed placeholder such as ``[REDACTED:EMAIL]``.

The layer is applied at two boundaries:

* **On the way in** — document text is redacted when the pipeline assembles
  context, so the model never sees raw PII from a source document.
* **On the way out** — final answers are redacted before they are returned,
  logged, or written to the audit trail.

Redaction is deterministic and dependency-free, and every replacement is
counted by type so callers can report (and tests can assert) exactly what
was removed.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field

_EMAIL_RE = re.compile(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b")
_SSN_RE = re.compile(r"\b\d{3}-\d{2}-\d{4}\b")
_CARD_CANDIDATE_RE = re.compile(r"\b(?:\d[ -]?){12,18}\d\b")
_PHONE_RE = re.compile(r"(?<!\d)(?:\+?1[ .-]?)?(?:\(\d{3}\)[ .-]?|\d{3}[ .-])\d{3}[ .-]\d{4}(?!\d)")
_SECRET_RE = re.compile(
    r"\b(?:sk-[A-Za-z0-9_-]{16,}|AKIA[0-9A-Z]{16}|ghp_[A-Za-z0-9]{20,}|"
    r"xox[baprs]-[A-Za-z0-9-]{10,})\b"
)


def _luhn_valid(digits: str) -> bool:
    """True when a digit string passes the Luhn checksum (payment cards)."""
    total = 0
    parity = len(digits) % 2
    for index, char in enumerate(digits):
        value = int(char)
        if index % 2 == parity:
            value *= 2
            if value > 9:
                value -= 9
        total += value
    return total % 10 == 0


@dataclass
class RedactionResult:
    """The outcome of redacting one text: cleaned text + per-type counts."""

    text: str
    counts: dict[str, int] = field(default_factory=dict)

    @property
    def total(self) -> int:
        return sum(self.counts.values())


class Redactor:
    """Regex-based redactor for PII and secret-shaped strings."""

    def redact(self, text: str) -> RedactionResult:
        counts: dict[str, int] = {}

        def replace(pattern: re.Pattern[str], label: str, value: str) -> str:
            def _sub(match: re.Match[str]) -> str:
                counts[label] = counts.get(label, 0) + 1
                return f"[REDACTED:{label}]"

            return pattern.sub(_sub, value)

        def replace_cards(value: str) -> str:
            def _sub(match: re.Match[str]) -> str:
                digits = re.sub(r"\D", "", match.group(0))
                if 13 <= len(digits) <= 19 and _luhn_valid(digits):
                    counts["CARD"] = counts.get("CARD", 0) + 1
                    return "[REDACTED:CARD]"
                return match.group(0)

            return _CARD_CANDIDATE_RE.sub(_sub, value)

        # Order matters: secrets and SSNs first (their shapes overlap with
        # phone/card patterns), cards before phones (shared digit runs).
        redacted = replace(_SECRET_RE, "SECRET", text)
        redacted = replace(_EMAIL_RE, "EMAIL", redacted)
        redacted = replace(_SSN_RE, "SSN", redacted)
        redacted = replace_cards(redacted)
        redacted = replace(_PHONE_RE, "PHONE", redacted)
        return RedactionResult(text=redacted, counts=counts)


_DEFAULT_REDACTOR = Redactor()


def redact_text(text: str) -> RedactionResult:
    """Redact one string with the shared default redactor."""
    return _DEFAULT_REDACTOR.redact(text)
