"""CLI entry point: ``python -m agentic_rag_eval.build_finetune_data``.

Builds the instruction-tuning dataset from the golden set (see
``finetune_data.py`` and ADR 0006) and writes ``train.jsonl``,
``eval.jsonl``, and ``report.json`` to the output directory (default
``results/finetune/``, which is git-ignored — the dataset is a build
artifact, regenerated from the golden set on demand). Prints the build
report summary.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from .finetune_data import build_finetune_dataset, to_jsonl


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("results/finetune"),
        help="Where to write train.jsonl, eval.jsonl, and report.json.",
    )
    args = parser.parse_args(argv)

    build = build_finetune_dataset()
    report = build.report()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    (args.output_dir / "train.jsonl").write_text(to_jsonl(build.train), encoding="utf-8")
    (args.output_dir / "eval.jsonl").write_text(to_jsonl(build.eval), encoding="utf-8")
    (args.output_dir / "report.json").write_text(
        json.dumps(report, indent=2) + "\n", encoding="utf-8"
    )
    print(
        f"Built {report['built']} examples from {report['input_items']} golden items: "
        f"{report['train']} train / {report['eval']} eval / "
        f"{len(report['rejected'])} rejected."
    )
    print(f"Leakage check: {report['leakage_check']}")
    print(f"Wrote train.jsonl, eval.jsonl, report.json to {args.output_dir}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
