"""CLI entry point: ``python -m agentic_rag_eval.compare_experiments``.

Runs the experiment comparison (ADR 0006) between the incumbent
configuration and a candidate, prints the regression-diff table, and
exits 0 when the candidate clears every gate, 1 when it does not — so the
command can sit in CI in front of a model rollout.

With no arguments the candidate is the same offline mock configuration as
the incumbent (the expected result is a zero diff and a PASS — the harness
proving it can say "no change"). ``--candidate-verification-off`` builds a
candidate with the verification kill-switch off, which demonstrates a
failing gate: groundedness collapses and the command exits 1.
"""

from __future__ import annotations

import argparse
import sys

from .config import Settings
from .experiments import ExperimentConfig, compare_experiments, format_comparison_table
from .providers import MockProvider


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--candidate-verification-off",
        action="store_true",
        help="Build the candidate with verification disabled (demonstrates a failing gate).",
    )
    args = parser.parse_args(argv)

    base = ExperimentConfig(name="incumbent (mock)", provider=MockProvider())
    if args.candidate_verification_off:
        candidate = ExperimentConfig(
            name="candidate (verification OFF)",
            provider=MockProvider(),
            settings=Settings(verification_enabled=False),
        )
    else:
        candidate = ExperimentConfig(name="candidate (mock)", provider=MockProvider())
    comparison = compare_experiments(base, candidate)
    print(format_comparison_table(comparison))
    return 0 if comparison["passed"] else 1


if __name__ == "__main__":
    sys.exit(main())
