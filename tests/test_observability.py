"""Tests for CloudWatch EMF metric emission (ADR 0005).

The structural assertions mirror what CloudWatch Logs requires of an EMF
blob: a ``_aws`` block with a namespace, dimension sets whose keys exist
as top-level fields, and a value present for every declared metric.
"""

import json
from typing import Any

import pytest

from agentic_rag_eval.agents import AgentGraph
from agentic_rag_eval.baseline import SingleShotRAG
from agentic_rag_eval.config import Settings
from agentic_rag_eval.observability import build_emf_line, emit_run_metrics

_VALID_UNITS = {"None", "Count", "Milliseconds", "Seconds", "Bytes", "Percent"}


def _parse(line: str) -> dict[str, Any]:
    blob: dict[str, Any] = json.loads(line)
    return blob


def _assert_valid_emf(blob: dict[str, Any], namespace: str) -> None:
    aws = blob["_aws"]
    assert isinstance(aws["Timestamp"], int)
    declarations = aws["CloudWatchMetrics"]
    assert len(declarations) == 1
    declaration = declarations[0]
    assert declaration["Namespace"] == namespace
    for dimension_set in declaration["Dimensions"]:
        for key in dimension_set:
            assert key in blob, f"dimension {key} has no value field"
    for metric in declaration["Metrics"]:
        assert metric["Name"] in blob, f"metric {metric['Name']} has no value"
        assert metric["Unit"] in _VALID_UNITS


def test_build_emf_line_is_structurally_valid() -> None:
    settings = Settings(metrics_namespace="TestNamespace")
    line = build_emf_line(
        pipeline="agentic",
        latency_ms=12.5,
        cost_usd=0.000123,
        total_tokens=456,
        groundedness=1.0,
        fallback_count=2,
        refused=True,
        settings=settings,
        timestamp_ms=1_700_000_000_000,
    )
    blob = _parse(line)
    _assert_valid_emf(blob, "TestNamespace")
    assert blob["Pipeline"] == "agentic"
    assert blob["RequestCount"] == 1
    assert blob["RefusalCount"] == 1
    assert blob["FallbackCount"] == 2
    assert blob["_aws"]["Timestamp"] == 1_700_000_000_000


def test_emission_is_off_by_default_and_silent() -> None:
    lines: list[str] = []
    result = emit_run_metrics(
        pipeline="agentic",
        latency_ms=1.0,
        cost_usd=0.0,
        total_tokens=10,
        groundedness=1.0,
        fallback_count=0,
        refused=False,
        settings=Settings(),  # metrics_enabled defaults to False
        sink=lines.append,
    )
    assert result is None
    assert lines == []


def test_emission_when_enabled_writes_one_line_to_the_sink() -> None:
    lines: list[str] = []
    result = emit_run_metrics(
        pipeline="baseline",
        latency_ms=1.0,
        cost_usd=0.0,
        total_tokens=10,
        groundedness=0.5,
        fallback_count=0,
        refused=False,
        settings=Settings(metrics_enabled=True),
        sink=lines.append,
    )
    assert result is not None
    assert lines == [result]
    _assert_valid_emf(_parse(lines[0]), "AgenticRagEval")


def test_pipelines_emit_metrics_when_enabled() -> None:
    lines: list[str] = []
    settings = Settings(metrics_enabled=True)
    AgentGraph(settings=settings, metrics_sink=lines.append).run("What is a bond coupon?")
    SingleShotRAG(settings=settings, metrics_sink=lines.append).run("What is a bond coupon?")
    assert len(lines) == 2
    pipelines = {_parse(line)["Pipeline"] for line in lines}
    assert pipelines == {"agentic", "baseline"}
    for line in lines:
        _assert_valid_emf(_parse(line), "AgenticRagEval")


def test_pipelines_emit_nothing_by_default() -> None:
    lines: list[str] = []
    AgentGraph(metrics_sink=lines.append).run("What is a bond coupon?")
    assert lines == []


def test_default_sink_writes_the_raw_line(capsys: pytest.CaptureFixture[str]) -> None:
    # With no sink supplied, the EMF line goes to the log stream raw —
    # byte-for-byte, not wrapped in the JSON log format — because that is
    # what a CloudWatch Logs agent extracts.
    result = emit_run_metrics(
        pipeline="agentic",
        latency_ms=1.0,
        cost_usd=0.0,
        total_tokens=10,
        groundedness=1.0,
        fallback_count=0,
        refused=False,
        settings=Settings(metrics_enabled=True),
    )
    assert result is not None
    captured = capsys.readouterr()
    assert result in captured.err
    _assert_valid_emf(_parse(result), "AgenticRagEval")
