"""Tests for the groundedness and relevance metrics."""

from agentic_rag_eval.corpus import get_document
from agentic_rag_eval.metrics import answer_relevance, groundedness, sentence_supported


def test_groundedness_is_one_for_a_copied_sentence() -> None:
    doc = get_document("credit-card-apr")
    sentence = (
        "If you pay your full statement balance by the due date, most cards "
        "charge no interest on purchases because of the grace period."
    )
    assert sentence_supported(sentence, [doc])
    assert groundedness(sentence, [doc]) == 1.0


def test_groundedness_drops_for_an_unsupported_sentence() -> None:
    doc = get_document("credit-card-apr")
    supported = "A penalty APR can be applied when a payment is more than 60 days late."
    unsupported = "Most cards also include free travel insurance and airport lounge access."
    assert not sentence_supported(unsupported, [doc])
    score = groundedness(f"{supported} {unsupported}", [doc])
    assert score == 0.5


def test_groundedness_of_empty_answer_is_zero() -> None:
    assert groundedness("", [get_document("ira-basics")]) == 0.0


def test_answer_relevance_counts_expected_phrases() -> None:
    answer = "Payment history is the largest factor in most scoring models."
    assert answer_relevance(answer, ["payment history", "largest factor"]) == 1.0
    assert answer_relevance(answer, ["payment history", "credit utilization"]) == 0.5
    assert answer_relevance(answer, []) == 0.0
