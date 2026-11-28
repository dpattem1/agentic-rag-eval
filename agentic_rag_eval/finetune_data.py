"""Fine-tune dataset builder: golden Q&A -> instruction-tuning JSONL.

This is the data half of the evaluation-driven model-improvement loop
(ADR 0006). It converts the golden question set and the corpus into
chat-format instruction examples whose assistant answers are *extractive
and verified*: each reference answer is assembled from sentences of the
expected document and must pass the same sentence-support check the
pipeline's verifier uses. Nothing generative writes the targets — a
fine-tune is only as honest as its labels.

Three controls keep the dataset trustworthy:

* **Quality gates** — an item is rejected (with the reason recorded in
  the build report) when its question is blank, its expected document is
  missing, no sentence in that document supports an answer, the assembled
  answer is too long, or any answer sentence fails the support check.
* **Dedupe** — questions are normalised (case/whitespace/punctuation)
  and duplicates are rejected; the first occurrence wins.
* **Split hygiene** — the train/eval split is a deterministic hash of the
  normalised question, and the builder *enforces* the invariant that no
  normalised question appears in both splits. Eval questions leaking into
  training data is the classic way fine-tune evaluations lie; here it is
  a checked property with a test, not a hope.

The output is data and a build report — this project does not train a
model, and does not claim to. A candidate model trained on this data
would be judged by the experiment-comparison harness before adoption.
"""

from __future__ import annotations

import hashlib
import json
import re
from dataclasses import dataclass, field
from typing import Any

from .corpus import DOCUMENTS, Document
from .evaluation import GoldenItem, load_golden_set
from .metrics import sentence_supported
from .text_utils import content_tokens, split_sentences

SYSTEM_PROMPT = (
    "Answer using only the provided context. Be concise. "
    "If the context does not support an answer, say you don't know."
)

_MAX_ANSWER_CHARS = 800


@dataclass
class RejectedExample:
    """One golden item the builder refused, with the reason."""

    question: str
    reason: str


@dataclass
class DatasetBuild:
    """The builder's output: split examples plus the build report data."""

    train: list[dict[str, Any]] = field(default_factory=list)
    eval: list[dict[str, Any]] = field(default_factory=list)
    rejected: list[RejectedExample] = field(default_factory=list)
    input_count: int = 0

    def report(self) -> dict[str, Any]:
        """Summarise the build: counts, rejections, and the leakage check."""
        train_questions = {_normalise(_example_question(ex)) for ex in self.train}
        eval_questions = {_normalise(_example_question(ex)) for ex in self.eval}
        leaked = train_questions & eval_questions
        return {
            "input_items": self.input_count,
            "built": len(self.train) + len(self.eval),
            "train": len(self.train),
            "eval": len(self.eval),
            "rejected": [
                {"question": item.question, "reason": item.reason} for item in self.rejected
            ],
            "leakage_check": (
                "passed — no normalised question appears in both splits"
                if not leaked
                else f"FAILED — {len(leaked)} question(s) in both splits"
            ),
        }


def _normalise(question: str) -> str:
    """Normalise a question for dedupe/split purposes."""
    return re.sub(r"[^a-z0-9]+", " ", question.lower()).strip()


def _example_question(example: dict[str, Any]) -> str:
    for message in example["messages"]:
        if message["role"] == "user":
            content = str(message["content"])
            return content.rsplit("Question:", 1)[-1].strip()
    return ""


def _reference_answer(item: GoldenItem, doc: Document) -> str | None:
    """Assemble the verified reference answer for one golden item.

    Primary source: sentences of the expected document that contain one of
    the item's key phrases. Fallback: the sentence with the highest
    question-term overlap. Returns ``None`` when neither yields a sentence
    — the item is then rejected rather than labelled with a guess.
    """
    sentences = split_sentences(doc.text)
    keyed = [
        sentence
        for sentence in sentences
        if any(phrase.lower() in sentence.lower() for phrase in item.keywords)
    ]
    if keyed:
        return " ".join(keyed)
    question_terms = content_tokens(item.question)
    best: str | None = None
    best_overlap = 0
    for sentence in sentences:
        overlap = len(question_terms & content_tokens(sentence))
        if overlap > best_overlap:
            best, best_overlap = sentence, overlap
    return best


def _to_example(item: GoldenItem, doc: Document, answer: str) -> dict[str, Any]:
    return {
        "messages": [
            {"role": "system", "content": SYSTEM_PROMPT},
            {
                "role": "user",
                "content": f"Context:\n{doc.title}: {doc.text}\n\nQuestion: {item.question}",
            },
            {"role": "assistant", "content": answer},
        ]
    }


def build_finetune_dataset(
    golden: list[GoldenItem] | None = None,
    documents: list[Document] | None = None,
    *,
    eval_modulus: int = 5,
    max_answer_chars: int = _MAX_ANSWER_CHARS,
) -> DatasetBuild:
    """Build the instruction-tuning dataset from the golden set.

    ``eval_modulus`` controls the split: a question lands in eval when
    ``sha256(normalised question) % eval_modulus == 0`` (default 5 → an
    ~80/20 train/eval split), deterministically, so the split is stable
    across runs and machines.
    """
    golden = golden if golden is not None else load_golden_set()
    documents = documents if documents is not None else DOCUMENTS
    by_id = {doc.doc_id: doc for doc in documents}
    build = DatasetBuild(input_count=len(golden))
    seen: set[str] = set()
    for item in golden:
        normalised = _normalise(item.question)
        if not item.question.strip():
            build.rejected.append(RejectedExample(item.question, "blank question"))
            continue
        if normalised in seen:
            build.rejected.append(RejectedExample(item.question, "duplicate question"))
            continue
        seen.add(normalised)
        doc = by_id.get(item.expected_doc)
        if doc is None:
            build.rejected.append(
                RejectedExample(item.question, f"expected document missing: {item.expected_doc}")
            )
            continue
        answer = _reference_answer(item, doc)
        if answer is None:
            build.rejected.append(
                RejectedExample(item.question, "no supporting sentence in expected document")
            )
            continue
        if len(answer) > max_answer_chars:
            build.rejected.append(
                RejectedExample(item.question, f"reference answer too long ({len(answer)} chars)")
            )
            continue
        if not all(sentence_supported(sentence, [doc]) for sentence in split_sentences(answer)):
            build.rejected.append(
                RejectedExample(item.question, "reference answer sentence failed support check")
            )
            continue
        example = _to_example(item, doc, answer)
        digest = int(hashlib.sha256(normalised.encode("utf-8")).hexdigest(), 16)
        if digest % eval_modulus == 0:
            build.eval.append(example)
        else:
            build.train.append(example)
    # Enforce split hygiene rather than assuming it: the hash split makes
    # leakage impossible by construction, and this assertion keeps it that
    # way if the splitting code ever changes.
    train_questions = {_normalise(_example_question(ex)) for ex in build.train}
    eval_questions = {_normalise(_example_question(ex)) for ex in build.eval}
    overlap = train_questions & eval_questions
    if overlap:
        raise ValueError(f"train/eval leakage: {len(overlap)} question(s) in both splits")
    return build


def to_jsonl(examples: list[dict[str, Any]]) -> str:
    """Serialise examples as JSONL (one chat example per line)."""
    return "".join(json.dumps(example) + "\n" for example in examples)
