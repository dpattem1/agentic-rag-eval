"""Tests for the audit trail: completeness, redaction, failure behaviour."""

from pathlib import Path

from agentic_rag_eval.agents import AgentGraph
from agentic_rag_eval.audit import AuditRecord, AuditTrail, read_audit_log
from agentic_rag_eval.baseline import SingleShotRAG


def test_agentic_run_writes_a_complete_audit_record(tmp_path: Path) -> None:
    path = tmp_path / "audit.jsonl"
    graph = AgentGraph(audit=AuditTrail(path))
    result = graph.run("What happens to bond prices when interest rates rise?")

    entries = read_audit_log(path)
    assert len(entries) == 1
    entry = entries[0]
    assert entry["request_id"] == result.request_id
    assert entry["pipeline"] == "agentic"
    assert entry["groundedness"] == 1.0
    assert entry["served_by"]
    # The decision path is in the record: what was retrieved, kept, dropped.
    assert entry["retrieved"]
    assert entry["kept_sentences"]
    assert entry["dropped_sentences"]
    assert all(d["reason"] for d in entry["dropped_sentences"])
    # Accounting rides along.
    assert entry["accounting"]["total_tokens"] > 0
    assert "cost_usd" in entry["accounting"]


def test_audit_record_never_stores_a_raw_question_with_pii(tmp_path: Path) -> None:
    path = tmp_path / "audit.jsonl"
    graph = AgentGraph(audit=AuditTrail(path))
    graph.run("What is an expense ratio? My email is jane.doe@example.com")

    entry = read_audit_log(path)[0]
    assert "jane.doe@example.com" not in entry["question_redacted"]
    assert "[REDACTED:EMAIL]" in entry["question_redacted"]
    assert "jane.doe@example.com" not in entry["answer_redacted"]


def test_baseline_run_is_audited_too(tmp_path: Path) -> None:
    path = tmp_path / "audit.jsonl"
    SingleShotRAG(audit=AuditTrail(path)).run("What is a bond coupon?")
    entries = read_audit_log(path)
    assert len(entries) == 1
    assert entries[0]["pipeline"] == "baseline"
    assert entries[0]["attempts"] == 1


def test_audit_write_failure_is_swallowed_not_raised(tmp_path: Path) -> None:
    # Point the trail at a directory: opening it as a file must fail, and
    # record() must log-and-continue rather than break the answering path.
    trail = AuditTrail(tmp_path)
    trail.record(AuditRecord(request_id="r1", pipeline="agentic", question_redacted="q"))


def test_audit_trail_creates_parent_directories(tmp_path: Path) -> None:
    path = tmp_path / "nested" / "deep" / "audit.jsonl"
    AuditTrail(path).record(AuditRecord(request_id="r2", pipeline="agentic", question_redacted="q"))
    assert len(read_audit_log(path)) == 1
