"""CLI entry point: ``python -m agentic_rag_eval.run_eval``.

Runs both evaluation suites with the default (offline mock) providers and
prints the comparison tables: the golden suite (quality + cost) and the
adversarial suite (refusal, injection resistance, conflict handling).
Deterministic — the same quality numbers every run.
"""

from __future__ import annotations

from .evaluation import (
    format_adversarial_table,
    format_markdown_table,
    run_adversarial_evaluation,
    run_evaluation,
)


def main() -> None:
    results = run_evaluation()
    print(format_markdown_table(results))
    print()
    adversarial = run_adversarial_evaluation()
    print(format_adversarial_table(adversarial))


if __name__ == "__main__":
    main()
