"""Tests for token estimation, usage arithmetic, and cost pricing."""

from agentic_rag_eval.accounting import (
    CostModel,
    RunAccounting,
    Usage,
    estimate_tokens,
    estimate_usage,
)
from agentic_rag_eval.config import Settings


def test_estimate_tokens_uses_the_documented_heuristic() -> None:
    assert estimate_tokens("") == 0
    assert estimate_tokens("abcd") == 1
    assert estimate_tokens("a" * 9) == 3  # ceil(9 / 4)
    assert estimate_tokens("a" * 400) == 100


def test_usage_addition_accumulates() -> None:
    total = Usage(prompt_tokens=10, completion_tokens=5) + Usage(
        prompt_tokens=3, completion_tokens=2
    )
    assert total == Usage(prompt_tokens=13, completion_tokens=7)
    assert total.total_tokens == 20


def test_estimate_usage_builds_both_sides() -> None:
    usage = estimate_usage("a" * 40, "b" * 8)
    assert usage.prompt_tokens == 10
    assert usage.completion_tokens == 2


def test_cost_model_prices_at_configured_rates() -> None:
    settings = Settings(
        cost_input_per_1m_tokens=1.0,
        cost_output_per_1m_tokens=2.0,
    )
    model = CostModel(settings)
    usage = Usage(prompt_tokens=1_000_000, completion_tokens=500_000)
    assert model.cost_usd(usage) == 2.0  # 1.0 input + 2.0 * 0.5 output


def test_cost_of_empty_usage_is_zero() -> None:
    assert CostModel(Settings()).cost_usd(Usage()) == 0.0


def test_run_accounting_serialises_for_audit_and_api() -> None:
    record = RunAccounting(usage=Usage(10, 5), latency_ms=12.345, cost_usd=0.000001)
    payload = record.to_dict()
    assert payload["prompt_tokens"] == 10
    assert payload["total_tokens"] == 15
    assert payload["latency_ms"] == 12.35 or payload["latency_ms"] == 12.34
    assert payload["cost_usd"] == 0.000001
