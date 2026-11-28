"""Tests for the TF-IDF retriever."""

import pytest

from agentic_rag_eval.errors import UnknownDocumentError
from agentic_rag_eval.retrieval import KeywordOverlapRetriever, Retriever


def test_search_finds_the_right_document() -> None:
    results = Retriever().search("credit card APR grace period balance", k=3)
    assert results[0].document.doc_id == "credit-card-apr"


def test_search_returns_k_results_sorted_by_score() -> None:
    results = Retriever().search("how do bonds work when rates rise", k=4)
    assert len(results) == 4
    scores = [r.score for r in results]
    assert scores == sorted(scores, reverse=True)
    assert results[0].document.doc_id == "bonds-basics"


def test_every_golden_style_topic_has_a_strong_top_hit() -> None:
    retriever = Retriever()
    expectations = {
        "money market fund seven-day yield": "money-market-funds",
        "emergency fund three to six months of expenses": "emergency-fund",
        "fixed-rate mortgage payment never changes": "mortgage-types",
        "phishing message account will be frozen urgency": "account-security",
    }
    for query, expected_doc in expectations.items():
        top = retriever.search(query, k=1)[0]
        assert top.document.doc_id == expected_doc, query
        assert top.score > 0


def test_document_lookup_and_unknown_id() -> None:
    retriever = Retriever()
    assert retriever.document("bonds-basics").title == "How Bonds Work"
    assert len(retriever.documents()) == 12
    with pytest.raises(UnknownDocumentError):
        retriever.document("no-such-doc")


def test_keyword_retriever_scores_overlap_and_looks_up_documents() -> None:
    retriever = KeywordOverlapRetriever()
    results = retriever.search("bond coupon interest payment", k=1)
    assert results[0].document.doc_id == "bonds-basics"
    assert results[0].engine == "keyword"
    assert results[0].score > 0.5
    assert retriever.document("bonds-basics").doc_id == "bonds-basics"
    with pytest.raises(UnknownDocumentError):
        retriever.document("no-such-doc")


def test_keyword_retriever_scores_an_empty_query_as_zero() -> None:
    results = KeywordOverlapRetriever().search("   ", k=2)
    assert all(result.score == 0.0 for result in results)
