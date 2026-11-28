"""Small text helpers shared by retrieval, generation, and evaluation."""

from __future__ import annotations

import re

_WORD_RE = re.compile(r"[a-z0-9]+")
_SENTENCE_RE = re.compile(r"[^.!?]+[.!?]")

STOPWORDS = frozenset(
    "a an the is are was were be been of to in on for and or with as by at from "
    "it its this that these those you your i we they he she do does did can could "
    "should would will what when how why which who whom into about over under "
    "than then there here not no yes if so such per".split()
)


def tokenize(text: str) -> list[str]:
    """Lowercase alphanumeric tokens."""
    return _WORD_RE.findall(text.lower())


def content_tokens(text: str) -> set[str]:
    """Tokens with stopwords removed — the vocabulary used for scoring."""
    return {tok for tok in tokenize(text) if tok not in STOPWORDS and len(tok) > 1}


def split_sentences(text: str) -> list[str]:
    """Split text into trimmed sentences."""
    return [match.strip() for match in _SENTENCE_RE.findall(text) if match.strip()]


def truncate_to_sentences(text: str, max_chars: int) -> str:
    """Truncate ``text`` to at most ``max_chars``, at a sentence boundary.

    The context-assembly length policy (see ``Settings.max_doc_chars``): a
    very long document must not crowd out every other source in the context
    window, so documents are cut to the longest prefix of *complete*
    sentences that fits. If even the first sentence exceeds the limit, that
    sentence is hard-truncated — a partial sentence is still more useful
    than no evidence, and the cut is visible in the trace/audit via length.
    Text already within the limit is returned unchanged.
    """
    if len(text) <= max_chars:
        return text
    kept: list[str] = []
    total = 0
    for sentence in split_sentences(text):
        added = len(sentence) + (1 if kept else 0)
        if total + added > max_chars:
            break
        kept.append(sentence)
        total += added
    if not kept:
        return text[:max_chars].rstrip()
    return " ".join(kept)
