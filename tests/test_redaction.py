"""Tests for the PII / secret redaction layer."""

from agentic_rag_eval.corpus import DOCUMENTS
from agentic_rag_eval.redaction import Redactor, redact_text


def test_email_addresses_are_redacted() -> None:
    result = redact_text("Reach me at jane.doe@example.com for details.")
    assert "jane.doe@example.com" not in result.text
    assert "[REDACTED:EMAIL]" in result.text
    assert result.counts == {"EMAIL": 1}


def test_ssn_is_redacted() -> None:
    result = redact_text("The form lists SSN 123-45-6789 on page two.")
    assert "123-45-6789" not in result.text
    assert result.counts["SSN"] == 1


def test_phone_numbers_are_redacted() -> None:
    for raw in ("(212) 555-0147", "212-555-0147", "+1 212 555 0147"):
        result = redact_text(f"Call us at {raw} today.")
        assert raw not in result.text, raw
        assert result.counts.get("PHONE") == 1


def test_luhn_valid_card_is_redacted_but_random_digits_survive() -> None:
    valid = redact_text("Card on file: 4111 1111 1111 1111.")
    assert "4111" not in valid.text
    assert valid.counts.get("CARD") == 1
    # Same shape, fails the Luhn checksum -> not a card, left alone.
    invalid = redact_text("Reference number 4111 1111 1111 1112 was issued.")
    assert invalid.counts.get("CARD") is None
    assert "4111 1111 1111 1112" in invalid.text


def test_api_key_shapes_are_redacted() -> None:
    result = redact_text("key=sk-abcdefghijklmnopqrstuvwx and AKIAIOSFODNN7EXAMPLE")
    assert "sk-abcdefghijklmnopqrstuvwx" not in result.text
    assert "AKIAIOSFODNN7EXAMPLE" not in result.text
    assert result.counts["SECRET"] == 2


def test_counts_accumulate_across_types() -> None:
    result = Redactor().redact("a@b.com, c@d.org, SSN 123-45-6789")
    assert result.counts == {"EMAIL": 2, "SSN": 1}
    assert result.total == 3


def test_clean_text_passes_through_unchanged() -> None:
    text = "Bond prices move in the opposite direction of interest rates."
    result = redact_text(text)
    assert result.text == text
    assert result.total == 0


def test_the_synthetic_corpus_contains_nothing_to_redact() -> None:
    # Guards the evaluation's stability: if a future corpus edit introduces
    # a PII-shaped string, the redaction boundary would change the numbers
    # and this test forces an explicit decision about it.
    for doc in DOCUMENTS:
        assert redact_text(doc.text).total == 0, doc.doc_id
