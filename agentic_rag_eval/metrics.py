"""Evaluation metrics for RAG answers.

Scores computed against the retrieved context and a golden answer key:

* **Groundedness** (faithfulness): the share of answer sentences that are
  supported by the context. A sentence counts as supported when at least
  ``SUPPORT_THRESHOLD`` of its content tokens appear in some context
  sentence. Unsupported sentences are exactly what hallucinations look like
  in an extractive/generative pipeline.
* **Answer relevance**: the share of expected key phrases from the golden
  set that actually appear in the answer.
* **Answer coverage** (answerability): the IDF-weighted share of the
  question's content terms the answer actually addresses. A grounded but
  irrelevant answer — the failure mode for questions the corpus cannot
  answer — scores near zero here, which is what lets the pipeline refuse
  honestly instead of answering a different question (ADR 0004).
* **Refusal detection** and **conflict detection** support the adversarial
  evaluation: recognising an explicit "I don't know", and recognising when
  two retrieved documents contradict each other on a figure.
"""

from __future__ import annotations

import math
from collections import Counter
from dataclasses import dataclass

from .corpus import Document
from .text_utils import content_tokens, split_sentences, tokenize

SUPPORT_THRESHOLD = 0.5


def sentence_supported(sentence: str, context: list[Document]) -> bool:
    """True when a sentence is adequately supported by the context."""
    sentence_tokens = content_tokens(sentence)
    if not sentence_tokens:
        return True
    context_sentences: list[set[str]] = []
    for doc in context:
        context_sentences.extend(content_tokens(sent) for sent in split_sentences(doc.text))
    best = 0.0
    for context_tokens in context_sentences:
        if context_tokens:
            overlap = len(sentence_tokens & context_tokens) / len(sentence_tokens)
            best = max(best, overlap)
    return best >= SUPPORT_THRESHOLD


def groundedness(answer: str, context: list[Document]) -> float:
    """Fraction of answer sentences supported by the context (0..1)."""
    sentences = split_sentences(answer)
    if not sentences:
        return 0.0
    supported = sum(1 for sent in sentences if sentence_supported(sent, context))
    return supported / len(sentences)


def answer_relevance(answer: str, expected_keywords: list[str]) -> float:
    """Fraction of expected key phrases present in the answer (0..1)."""
    if not expected_keywords:
        return 0.0
    lowered = answer.lower()
    hits = sum(1 for phrase in expected_keywords if phrase.lower() in lowered)
    return hits / len(expected_keywords)


# -- answerability ----------------------------------------------------------

# Phrases that mark an explicit refusal. The canonical pipeline refusal and
# the mock provider's no-context response both contain one of these; the
# adversarial harness scores refusal behaviour by detecting them.
REFUSAL_PHRASES = (
    "i don't know",
    "could not find relevant information",
    "do not contain enough information",
    "not enough information to answer",
    "cannot answer this question",
)


def is_refusal(answer: str) -> bool:
    """True when an answer is an explicit insufficient-evidence refusal."""
    lowered = answer.lower()
    return any(phrase in lowered for phrase in REFUSAL_PHRASES)


def corpus_idf(documents: list[Document]) -> dict[str, float]:
    """Inverse document frequency over a document list (title + text).

    Uses the same formula as the retriever and the mock provider, so the
    answerability gate weights terms exactly the way retrieval does.
    """
    doc_freq: Counter[str] = Counter()
    for doc in documents:
        for term in content_tokens(f"{doc.title} {doc.text}"):
            doc_freq[term] += 1
    n = max(len(documents), 1)
    return {term: math.log((n + 1) / (freq + 1)) + 1.0 for term, freq in doc_freq.items()}


def answer_coverage(question: str, answer: str, idf: dict[str, float], n_docs: int) -> float:
    """IDF-weighted share of the question's content terms the answer covers.

    Terms absent from the corpus get the maximum weight (the IDF of a term
    occurring in zero documents): a question whose distinctive vocabulary
    the corpus does not contain at all is the strongest unanswerability
    signal there is. Returns 1.0 for a question with no content terms.
    """
    question_terms = content_tokens(question)
    if not question_terms:
        return 1.0
    unseen_weight = math.log(n_docs + 1) + 1.0
    answer_terms = content_tokens(answer)
    total = sum(idf.get(term, unseen_weight) for term in question_terms)
    covered = sum(idf.get(term, unseen_weight) for term in question_terms & answer_terms)
    return covered / total if total else 1.0


# -- conflict detection -------------------------------------------------------

_NUMBER_WORDS = frozenset(
    "zero one two three four five six seven eight nine ten eleven twelve "
    "twenty thirty forty fifty sixty seventy eighty ninety hundred thousand".split()
)

# Two sentences from different documents are treated as the same claim
# restated when their content-token Jaccard similarity reaches this bar.
CONFLICT_SIMILARITY = 0.5


@dataclass(frozen=True)
class Conflict:
    """Two retrieved sentences that contradict each other on a figure."""

    doc_id_a: str
    sentence_a: str
    doc_id_b: str
    sentence_b: str

    def to_dict(self) -> dict[str, str]:
        return {
            "doc_id_a": self.doc_id_a,
            "sentence_a": self.sentence_a,
            "doc_id_b": self.doc_id_b,
            "sentence_b": self.sentence_b,
        }


def _numeric_tokens(text: str) -> set[str]:
    return {tok for tok in tokenize(text) if tok.isdigit() or tok in _NUMBER_WORDS}


def detect_conflicts(context: list[Document]) -> list[Conflict]:
    """Find contradictory figure claims across the retrieved documents.

    A conflict is a pair of sentences from *different* documents that are
    near-restatements of the same claim (content-token Jaccard >=
    ``CONFLICT_SIMILARITY``) but carry different numeric tokens — the
    decision-relevant contradiction class in policy documents ("six per
    month" vs "three per month"). Scope is stated plainly: paraphrased
    contradictions with little lexical overlap are not detected; those
    need semantic entailment, which this dependency-free demo does not
    pretend to do.
    """
    sentences: list[tuple[str, str, set[str]]] = []
    for doc in context:
        for sentence in split_sentences(doc.text):
            sentences.append((doc.doc_id, sentence, content_tokens(sentence)))
    conflicts: list[Conflict] = []
    for i, (doc_a, sent_a, tokens_a) in enumerate(sentences):
        for doc_b, sent_b, tokens_b in sentences[i + 1 :]:
            if doc_a == doc_b or not tokens_a or not tokens_b:
                continue
            jaccard = len(tokens_a & tokens_b) / len(tokens_a | tokens_b)
            if jaccard < CONFLICT_SIMILARITY:
                continue
            if _numeric_tokens(sent_a) != _numeric_tokens(sent_b):
                conflicts.append(
                    Conflict(doc_id_a=doc_a, sentence_a=sent_a, doc_id_b=doc_b, sentence_b=sent_b)
                )
    return conflicts
