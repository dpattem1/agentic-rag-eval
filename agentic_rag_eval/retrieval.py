"""Retrieval over the synthetic corpus: TF-IDF, keyword fallback, and the seam
where an embedding index would slot in.

Three retrievers share one interface (``search(query, k)``):

* :class:`Retriever` — dependency-free TF-IDF cosine search. A transparent
  scorer is easier to evaluate and explain than a vector store at this
  scale, and it is the primary engine.
* :class:`KeywordOverlapRetriever` — plain content-token overlap. Cruder,
  but it fails differently: an exact-phrase question diluted by common
  terms can score near zero under TF-IDF while matching one document
  exactly on its distinctive words.
* :class:`FallbackRetriever` — wraps the two. When the TF-IDF top score is
  below a configured threshold the evidence is judged too weak to trust,
  so the keyword engine serves the query instead and the result is marked
  ``engine="keyword"`` so the pipeline can record the degradation
  (see ``docs/adr/0004``).
"""

from __future__ import annotations

import math
from collections import Counter
from dataclasses import dataclass
from typing import Protocol

from .corpus import DOCUMENTS, Document
from .errors import UnknownDocumentError
from .text_utils import content_tokens


class SearchEngine(Protocol):
    """Structural interface every retriever in this module satisfies."""

    def search(self, query: str, k: int = 3) -> list[SearchResult]:
        """Return the top-k documents for a query, best first."""
        ...

    def documents(self) -> list[Document]:
        """Return the indexed documents, in corpus order."""
        ...

    def document(self, doc_id: str) -> Document:
        """Return one indexed document by id (raises UnknownDocumentError)."""
        ...


@dataclass(frozen=True)
class SearchResult:
    """One retrieved document with its relevance score and serving engine."""

    document: Document
    score: float
    engine: str = "tfidf"


class Retriever:
    """Cosine-similarity TF-IDF search over a fixed document list."""

    def __init__(self, documents: list[Document] | None = None) -> None:
        self._documents = documents if documents is not None else DOCUMENTS
        self._doc_tokens: dict[str, Counter[str]] = {}
        doc_freq: Counter[str] = Counter()
        for doc in self._documents:
            tokens = Counter(content_tokens(f"{doc.title} {doc.text}"))
            self._doc_tokens[doc.doc_id] = tokens
            for term in tokens:
                doc_freq[term] += 1
        n = max(len(self._documents), 1)
        self._idf = {term: math.log((n + 1) / (freq + 1)) + 1.0 for term, freq in doc_freq.items()}

    def documents(self) -> list[Document]:
        """Return the documents this retriever indexes, in corpus order."""
        return list(self._documents)

    def document(self, doc_id: str) -> Document:
        """Return one indexed document by id (raises UnknownDocumentError)."""
        for doc in self._documents:
            if doc.doc_id == doc_id:
                return doc
        raise UnknownDocumentError(f"unknown document id: {doc_id}")

    def _vector(self, tokens: Counter[str]) -> dict[str, float]:
        return {term: count * self._idf.get(term, 1.0) for term, count in tokens.items()}

    @staticmethod
    def _cosine(a: dict[str, float], b: dict[str, float]) -> float:
        dot = sum(value * b.get(term, 0.0) for term, value in a.items())
        norm_a = math.sqrt(sum(v * v for v in a.values()))
        norm_b = math.sqrt(sum(v * v for v in b.values()))
        if norm_a == 0.0 or norm_b == 0.0:
            return 0.0
        return dot / (norm_a * norm_b)

    def search(self, query: str, k: int = 3) -> list[SearchResult]:
        """Return the top-k documents for a query, best first."""
        query_vector = self._vector(Counter(content_tokens(query)))
        results = [
            SearchResult(
                document=doc,
                score=self._cosine(query_vector, self._vector(self._doc_tokens[doc.doc_id])),
            )
            for doc in self._documents
        ]
        results.sort(key=lambda r: r.score, reverse=True)
        return results[:k]


class KeywordOverlapRetriever:
    """Content-token overlap search: |query ∩ doc| / |query|.

    No IDF, no weighting — the score is the share of the question's
    distinctive terms that appear in the document at all. It is the
    fallback engine (see :class:`FallbackRetriever`), not a competitor to
    TF-IDF: it exists because its failure mode is different.
    """

    def __init__(self, documents: list[Document] | None = None) -> None:
        self._documents = documents if documents is not None else DOCUMENTS
        self._doc_tokens: dict[str, set[str]] = {
            doc.doc_id: content_tokens(f"{doc.title} {doc.text}") for doc in self._documents
        }

    def documents(self) -> list[Document]:
        """Return the documents this retriever indexes, in corpus order."""
        return list(self._documents)

    def document(self, doc_id: str) -> Document:
        """Return one indexed document by id (raises UnknownDocumentError)."""
        for doc in self._documents:
            if doc.doc_id == doc_id:
                return doc
        raise UnknownDocumentError(f"unknown document id: {doc_id}")

    def search(self, query: str, k: int = 3) -> list[SearchResult]:
        """Return the top-k documents by query-term overlap, best first."""
        query_terms = content_tokens(query)
        results: list[SearchResult] = []
        for doc in self._documents:
            if query_terms:
                score = len(query_terms & self._doc_tokens[doc.doc_id]) / len(query_terms)
            else:
                score = 0.0
            results.append(SearchResult(document=doc, score=score, engine="keyword"))
        results.sort(key=lambda r: r.score, reverse=True)
        return results[:k]


class FallbackRetriever:
    """TF-IDF primary with a keyword-overlap fallback for weak matches.

    The fallback decision is made per ``search`` call: when the primary's
    top score is below ``threshold``, the keyword engine's results are
    returned instead (marked ``engine="keyword"``) and ``fallback_count``
    increments. Query expansion in the agent composes with this — an
    expanded query is simply another ``search`` call judged on its own
    top score. See ADR 0004 for the rationale and the trade-offs.
    """

    def __init__(
        self,
        primary: Retriever,
        fallback: KeywordOverlapRetriever,
        threshold: float,
    ) -> None:
        self._primary = primary
        self._fallback = fallback
        self._threshold = threshold
        self.fallback_count = 0
        self.last_degraded = False

    def documents(self) -> list[Document]:
        """Return the indexed documents (the primary's list)."""
        return self._primary.documents()

    def document(self, doc_id: str) -> Document:
        """Return one indexed document by id (raises UnknownDocumentError)."""
        return self._primary.document(doc_id)

    def search(self, query: str, k: int = 3) -> list[SearchResult]:
        """Search the primary; fall back to keyword overlap on a weak top score."""
        results = self._primary.search(query, k=k)
        top = results[0].score if results else 0.0
        if top < self._threshold:
            self.fallback_count += 1
            self.last_degraded = True
            return self._fallback.search(query, k=k)
        self.last_degraded = False
        return results
