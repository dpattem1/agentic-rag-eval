"""Tests for the fine-tune dataset builder (ADR 0006).

The properties under test are the trust properties: verified targets,
quality gates that reject with reasons, dedupe, and — above all — the
train/eval leakage invariant.
"""

import json

from agentic_rag_eval.corpus import Document
from agentic_rag_eval.evaluation import GoldenItem
from agentic_rag_eval.finetune_data import build_finetune_dataset, to_jsonl


def _question_of(example: dict) -> str:
    user = next(m for m in example["messages"] if m["role"] == "user")
    return str(user["content"]).rsplit("Question:", 1)[-1].strip()


def test_build_from_the_golden_set_builds_everything() -> None:
    build = build_finetune_dataset()
    report = build.report()
    assert report["input_items"] == 35
    assert report["built"] == 35
    assert report["rejected"] == []
    assert report["train"] + report["eval"] == 35
    assert report["eval"] >= 1  # the split is real, not train-only
    assert "passed" in report["leakage_check"]


def test_examples_have_the_chat_shape_and_verified_targets() -> None:
    build = build_finetune_dataset()
    for example in build.train + build.eval:
        roles = [message["role"] for message in example["messages"]]
        assert roles == ["system", "user", "assistant"]
        user = example["messages"][1]["content"]
        assert user.startswith("Context:")
        assert "Question:" in user
        assert example["messages"][2]["content"]  # non-empty target


def test_split_is_deterministic_and_leak_free() -> None:
    first = build_finetune_dataset()
    second = build_finetune_dataset()
    assert [_question_of(e) for e in first.train] == [_question_of(e) for e in second.train]
    assert [_question_of(e) for e in first.eval] == [_question_of(e) for e in second.eval]
    train_questions = {_question_of(e).lower() for e in first.train}
    eval_questions = {_question_of(e).lower() for e in first.eval}
    assert train_questions.isdisjoint(eval_questions)


def test_duplicate_questions_are_rejected_case_insensitively() -> None:
    golden = [
        GoldenItem(
            question="What is a bond coupon?", expected_doc="bonds-basics", keywords=["coupon"]
        ),
        GoldenItem(
            question="what is a bond coupon?", expected_doc="bonds-basics", keywords=["coupon"]
        ),
    ]
    build = build_finetune_dataset(golden)
    assert build.report()["built"] == 1
    assert [r.reason for r in build.rejected] == ["duplicate question"]


def test_missing_document_is_rejected_with_a_reason() -> None:
    golden = [
        GoldenItem(
            question="What is a bond coupon?", expected_doc="no-such-doc", keywords=["coupon"]
        )
    ]
    build = build_finetune_dataset(golden)
    assert build.report()["built"] == 0
    assert "expected document missing" in build.rejected[0].reason


def test_item_with_no_supporting_sentence_is_rejected() -> None:
    tiny = Document(doc_id="tiny", title="Tiny", text="Zebra xylophone quasar.")
    golden = [
        GoldenItem(
            question="What is a bond coupon?", expected_doc="tiny", keywords=["nonexistent phrase"]
        )
    ]
    build = build_finetune_dataset(golden, documents=[tiny])
    assert build.report()["built"] == 0
    assert "no supporting sentence" in build.rejected[0].reason


def test_overlong_reference_answers_are_rejected() -> None:
    golden = [
        GoldenItem(
            question="What is a bond coupon?", expected_doc="bonds-basics", keywords=["coupon"]
        )
    ]
    build = build_finetune_dataset(golden, max_answer_chars=10)
    assert build.report()["built"] == 0
    assert "too long" in build.rejected[0].reason


def test_jsonl_round_trips() -> None:
    build = build_finetune_dataset()
    lines = to_jsonl(build.train).splitlines()
    assert len(lines) == len(build.train)
    for line in lines:
        parsed = json.loads(line)
        assert [m["role"] for m in parsed["messages"]] == ["system", "user", "assistant"]
