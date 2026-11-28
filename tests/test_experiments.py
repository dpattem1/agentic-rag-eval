"""Tests for the experiment-comparison harness and its regression gates."""

from agentic_rag_eval.config import Settings
from agentic_rag_eval.experiments import (
    ExperimentConfig,
    compare_experiments,
    format_comparison_table,
)
from agentic_rag_eval.providers import MockProvider


def test_identical_candidate_clears_every_gate_with_zero_diff() -> None:
    comparison = compare_experiments(
        ExperimentConfig(name="incumbent", provider=MockProvider()),
        ExperimentConfig(name="candidate", provider=MockProvider()),
    )
    assert comparison["passed"]
    for row in comparison["rows"]:
        assert row["delta"] == 0.0
        assert row["passed"]


def test_regressing_candidate_fails_the_gates() -> None:
    # A candidate with verification disabled is the canonical regression:
    # groundedness, refusal accuracy, and conflict handling all collapse.
    comparison = compare_experiments(
        ExperimentConfig(name="incumbent", provider=MockProvider()),
        ExperimentConfig(
            name="candidate-no-verify",
            provider=MockProvider(),
            settings=Settings(verification_enabled=False),
        ),
    )
    assert not comparison["passed"]
    by_metric = {row["metric"]: row for row in comparison["rows"]}
    assert by_metric["groundedness"]["delta"] < -0.02
    assert not by_metric["groundedness"]["passed"]
    assert not by_metric["refusal_accuracy"]["passed"]
    assert not by_metric["conflict_handling"]["passed"]
    # Sanitisation lives in the retrieve node, not the verify node, so
    # injection resistance survives the kill-switch — the layers are
    # independent, and the diff shows it.
    assert by_metric["injection_resistance"]["passed"]


def test_comparison_table_reports_verdicts_and_cost() -> None:
    comparison = compare_experiments(
        ExperimentConfig(name="incumbent", provider=MockProvider()),
        ExperimentConfig(name="candidate", provider=MockProvider()),
    )
    table = format_comparison_table(comparison)
    assert "candidate" in table
    assert "PASS" in table
    assert "cost" in table.lower()
