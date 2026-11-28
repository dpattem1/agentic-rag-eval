"""Token, latency, and cost accounting.

Quality metrics alone do not run a service — a pipeline that is 40% more
grounded but 10x the cost per query is a business decision, not an obvious
win. This module gives every pipeline run a uniform accounting record:

* **Token usage** — providers report usage when the backend supplies it;
  otherwise usage is estimated with the documented heuristic below.
* **Cost** — usage priced at the reference rates in :class:`Settings`. The
  rates model a small hosted model class so two pipelines can be compared in
  dollars; the offline mock provider itself incurs no actual charge, and
  reports say so rather than pretending the number is an invoice.
* **Latency** — wall-clock per run, measured by the pipelines.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

from .config import Settings, get_settings

# Heuristic for the estimator: English text averages roughly four characters
# per token for the tokenisers in common use. Documented here, in one place,
# because every estimated number in the reports depends on it.
CHARS_PER_TOKEN = 4


def estimate_tokens(text: str) -> int:
    """Estimate the token count of a text (ceil of chars / 4, min 1 if non-empty)."""
    if not text:
        return 0
    return max(1, math.ceil(len(text) / CHARS_PER_TOKEN))


@dataclass(frozen=True)
class Usage:
    """Token usage for one provider call (or one pipeline run, summed)."""

    prompt_tokens: int = 0
    completion_tokens: int = 0

    @property
    def total_tokens(self) -> int:
        return self.prompt_tokens + self.completion_tokens

    def __add__(self, other: Usage) -> Usage:
        return Usage(
            prompt_tokens=self.prompt_tokens + other.prompt_tokens,
            completion_tokens=self.completion_tokens + other.completion_tokens,
        )


def estimate_usage(prompt_text: str, completion_text: str) -> Usage:
    """Build a :class:`Usage` from raw texts using the estimator."""
    return Usage(
        prompt_tokens=estimate_tokens(prompt_text),
        completion_tokens=estimate_tokens(completion_text),
    )


class CostModel:
    """Prices token usage at the configured reference rates."""

    def __init__(self, settings: Settings | None = None) -> None:
        settings = settings or get_settings()
        self._input_rate = settings.cost_input_per_1m_tokens
        self._output_rate = settings.cost_output_per_1m_tokens

    def cost_usd(self, usage: Usage) -> float:
        """Return the reference cost of a usage record, in USD."""
        return (
            usage.prompt_tokens * self._input_rate + usage.completion_tokens * self._output_rate
        ) / 1_000_000


@dataclass(frozen=True)
class RunAccounting:
    """The full accounting record attached to one pipeline run."""

    usage: Usage
    latency_ms: float
    cost_usd: float

    def to_dict(self) -> dict[str, float | int]:
        return {
            "prompt_tokens": self.usage.prompt_tokens,
            "completion_tokens": self.usage.completion_tokens,
            "total_tokens": self.usage.total_tokens,
            "latency_ms": round(self.latency_ms, 2),
            "cost_usd": round(self.cost_usd, 6),
        }
