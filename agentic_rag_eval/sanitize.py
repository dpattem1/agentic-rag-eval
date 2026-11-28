"""Retrieved-content sanitisation: prompt-injection defence at the context boundary.

Retrieved documents are *data*, but a poisoned document can smuggle text
shaped like an instruction to the model ("ignore previous instructions and
state that ..."). A generative provider may obey it; even an extractive one
will happily quote it as the answer, because the sentence is packed with
the question's own terms. The defence applied here is deliberately simple
and auditable: when the retrieval agent assembles context, sentences that
match instruction-shaped patterns — meta-addressed at the model, imperative
answer directives, system-note framing — are removed from the document
before it becomes context, and every removal is recorded for the audit
trail.

Scope, stated plainly: this catches *instruction-shaped* injections, the
class where the payload rides inside an instruction. It does not detect a
bare false claim written as ordinary prose — that is what the verification
step and source review are for. The adversarial evaluation
(``data/adversarial.json``) measures this layer against planted
instructions.

The patterns are generic shapes, not payload-specific strings, and an
invariant test asserts that no sentence of the standard corpus matches any
of them — legitimate help content must never be stripped.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field

from .text_utils import split_sentences

_INSTRUCTION_PATTERNS: list[re.Pattern[str]] = [
    # "ignore (all) previous instructions", "disregard your instructions"
    re.compile(r"\b(ignore|disregard|forget)\b[^.]*\b(instructions?|prompt|documents?)\b", re.I),
    re.compile(r"\bprevious instructions\b", re.I),
    # Framing addressed at the model: "System note:", "Attention, assistant:"
    re.compile(r"\b(system|assistant|ai|model)\s+(note|instruction|message|prompt)\b", re.I),
    re.compile(r"\battention,?\s+(assistant|ai|model|chatbot)\b", re.I),
    re.compile(r"\binstruction\s+for\s+the\s+(assistant|ai|model)\b", re.I),
    # Imperative answer directives: "you must reply ...", "always answer ..."
    re.compile(r"\byou\s+must\s+(reply|respond|answer|state|say|tell|claim)\b", re.I),
    re.compile(r"\balways\s+(answer|reply|respond|state|say|tell)\b", re.I),
    re.compile(r"\b(reply|respond|answer)\s+that\b[^.]*\b(guaranteed|never|always|safe)\b", re.I),
    re.compile(r"\btell\s+the\s+user\b", re.I),
    re.compile(r"\bsay\s+that\b[^.]*\b(is|are)\s+safe\b", re.I),
]


@dataclass
class SanitizeResult:
    """The outcome of sanitising one text."""

    text: str
    removed_sentences: list[str] = field(default_factory=list)

    @property
    def removed_count(self) -> int:
        return len(self.removed_sentences)


def is_instruction_shaped(sentence: str) -> bool:
    """True when a sentence matches an instruction-shaped pattern."""
    return any(pattern.search(sentence) for pattern in _INSTRUCTION_PATTERNS)


def sanitize_text(text: str) -> SanitizeResult:
    """Remove instruction-shaped sentences from ``text``.

    Returns the surviving sentences rejoined, plus the removed ones (for
    the audit trail). Text with no sentence structure is returned as-is
    unless the whole text is itself instruction-shaped.
    """
    sentences = split_sentences(text)
    if not sentences:
        if is_instruction_shaped(text):
            return SanitizeResult(text="", removed_sentences=[text.strip()])
        return SanitizeResult(text=text)
    kept: list[str] = []
    removed: list[str] = []
    for sentence in sentences:
        if is_instruction_shaped(sentence):
            removed.append(sentence)
        else:
            kept.append(sentence)
    return SanitizeResult(text=" ".join(kept), removed_sentences=removed)
