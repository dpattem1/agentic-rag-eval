"""Tests for engineered edge-case behaviour.

Each case is a deliberate behaviour with a test, not an accident: empty
inputs are rejected or refused honestly, pathological documents are
bounded by policy, and provider failures surface as typed errors.
"""

import pytest

from agentic_rag_eval.accounting import Usage
from agentic_rag_eval.agents import INSUFFICIENT_EVIDENCE_ANSWER, AgentGraph
from agentic_rag_eval.baseline import SingleShotRAG
from agentic_rag_eval.config import Settings
from agentic_rag_eval.corpus import Document, get_document
from agentic_rag_eval.errors import InvalidInputError, ProviderError
from agentic_rag_eval.providers import MockProvider
from agentic_rag_eval.retrieval import Retriever
from agentic_rag_eval.text_utils import truncate_to_sentences
from agentic_rag_eval.tools import build_default_registry


def test_empty_corpus_produces_an_honest_refusal_not_a_crash() -> None:
    graph = AgentGraph(registry=build_default_registry(Retriever([])))
    result = graph.run("What is a bond coupon?")
    assert result.answer == INSUFFICIENT_EVIDENCE_ANSWER
    assert result.refused
    assert result.sources == []


def test_blank_question_is_rejected_at_the_pipeline_layer() -> None:
    with pytest.raises(InvalidInputError):
        AgentGraph().run("   ")
    with pytest.raises(InvalidInputError):
        SingleShotRAG().run("")


def test_duplicate_documents_are_deduplicated_in_context() -> None:
    doc = get_document("bonds-basics")
    registry = build_default_registry(Retriever([doc, doc]))
    result = AgentGraph(registry=registry).run("What is a bond coupon?")
    assert result.sources.count("bonds-basics") == 1
    assert "coupon" in result.answer


def test_truncation_policy_cuts_at_sentence_boundaries() -> None:
    text = "First sentence here. Second sentence follows. Third sentence ends it."
    assert truncate_to_sentences(text, 10_000) == text  # within limit: untouched
    cut = truncate_to_sentences(text, 40)
    assert cut == "First sentence here. Second sentence follows."[: len(cut)]
    assert cut.endswith(".")
    assert len(cut) <= 45  # two sentences + separator, never a mid-sentence cut


def test_truncation_policy_hard_cuts_a_single_oversized_sentence() -> None:
    text = "One very long sentence " + "with many words " * 30 + "to the end."
    cut = truncate_to_sentences(text, 50)
    assert len(cut) == 50


def test_very_long_document_is_bounded_by_the_context_policy() -> None:
    filler = " ".join(
        f"Filler statement number {i} about general saving habits." for i in range(40)
    )
    long_doc = Document(
        doc_id="long-doc",
        title="Bond Coupon Reference",
        text=f"A bond coupon is the regular interest payment a bondholder receives. {filler}",
    )
    registry = build_default_registry(Retriever([long_doc]))
    graph = AgentGraph(registry=registry, settings=Settings(max_doc_chars=200))
    result = graph.run("What is a bond coupon?")
    assert "coupon" in result.answer
    assert result.groundedness == 1.0


def test_unicode_and_emoji_text_flows_through_the_pipeline() -> None:
    doc = Document(
        doc_id="unicode-doc",
        title="Café ☕ Counter Guide",
        text=(
            "Prices are listed in the menu at the counter. "
            "The café serves crème brûlée, jalapeño dishes, and café au lait daily. 🎉"
        ),
    )
    registry = build_default_registry(Retriever([doc]))
    result = AgentGraph(registry=registry).run("Where are prices listed? 📋")
    assert "counter" in result.answer
    assert result.groundedness == 1.0


def test_zero_match_retrieval_uses_keyword_fallback_then_refuses() -> None:
    result = AgentGraph().run("Zanzibar quixotic jamboree?")
    assert result.refused
    assert result.answer == INSUFFICIENT_EVIDENCE_ANSWER
    assert "retrieval_keyword_fallback" in result.fallback_events


class FailOnSecondCallProvider:
    """Succeeds once with an unsupported sentence (forcing a retry), then
    raises — a provider dying mid-run."""

    name = "fail-on-second"
    last_usage: Usage | None = None

    def __init__(self) -> None:
        self.calls = 0

    def generate(self, question: str, context: list[Document]) -> str:
        self.calls += 1
        if self.calls == 1:
            return "The moon is made of green cheese and dances nightly."
        raise ProviderError("provider died mid-run (simulated)")


def test_provider_raising_mid_run_surfaces_a_typed_error() -> None:
    graph = AgentGraph(provider=FailOnSecondCallProvider())
    with pytest.raises(ProviderError):
        graph.run("What is a bond coupon?")


def test_provider_raising_immediately_surfaces_a_typed_error() -> None:
    graph = AgentGraph(provider=MockProvider(fail=True))
    with pytest.raises(ProviderError):
        graph.run("What is a bond coupon?")
