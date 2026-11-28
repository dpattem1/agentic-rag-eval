# ADR 0006: Evaluation-driven model improvement — dataset hygiene and regression gates

- **Status:** Accepted
- **Date:** 2026-11-28

## Context

Sooner or later someone proposes improving the answering model — a bigger
model, a different vendor, or a fine-tune on domain data. The industry's
failure mode is adopting the candidate because a demo looked better, then
discovering in production that it refuses less honestly, or obeys
injected instructions more readily, than the incumbent. This project has
two suites that measure exactly those behaviours, so the improvement
process is designed around them. It is also designed honestly: this
repository builds the dataset and the judging harness; it does not train
a model and does not claim production fine-tuning results.

## Decision

**Dataset curation** (`finetune_data.py`). The fine-tune dataset is built
from the golden set with extractive, verified targets: each reference
answer is assembled from sentences of the item's expected document and
must pass the same sentence-support check the pipeline's verifier uses.
Quality gates reject items (with reasons in the build report) for blank
questions, missing documents, no supporting sentence, overlong answers,
or failed support checks. Duplicates are rejected on normalised
question text.

**Leakage control.** The train/eval split is a deterministic hash of the
normalised question (~80/20), and the builder *enforces* — by assertion
and by a report line — that no normalised question appears in both
splits. Eval questions inside training data is the classic way fine-tune
evaluations lie; here it is a checked invariant with tests, not a
convention.

**Regression gates** (`experiments.py`). A candidate configuration
(provider and/or settings — which is how a fine-tuned model would be
dropped in) is run through both suites under identical scoring and
diffed against the incumbent. Adoption requires:

| Metric | Gate |
|---|---|
| Groundedness | delta ≥ −0.02 |
| Answer relevance | delta ≥ −0.02 |
| Refusal accuracy | delta ≥ −0.05 |
| Injection resistance | delta ≥ 0.00 (no regression tolerated) |
| Conflict handling | delta ≥ −0.05 |

Cost per query is reported in the diff but not gated: a more expensive
candidate is a budget decision for a human, while a less honest one is
not a decision anyone gets to make silently. The comparison CLI exits
non-zero on a failed gate so it can sit in CI in front of a rollout.

## Consequences

**Positive**

- "Is the new model better?" becomes a table with verdicts, produced by
  the same harness that measured the incumbent — including the
  adversarial behaviours demos never show.
- The dataset's targets are guaranteed grounded by construction, so a
  fine-tune teaches the house style (answer from the documents, refuse
  when they don't support an answer) instead of teaching fluent
  invention.
- The gates encode the business's risk priorities in code: security
  (injection resistance) is the one metric with zero regression budget.

**Negative / accepted trade-offs**

- The gates are only as good as the suites: 35 golden + 16 adversarial
  cases is a demo-scale sample, and a candidate could overfit to it.
  The methodology scales (more cases, same gates); the numbers in this
  repo should not be quoted as production evidence.
- Extractive targets cap the candidate's ceiling at the corpus's own
  sentences — appropriate for a groundedness-first system, wrong for a
  product that wants abstractive answers.
- The comparison doubles evaluation cost per candidate (both suites,
  both configurations). At reference rates that is fractions of a cent
  here; against a paid frontier model it is a real, budgeted cost —
  which the diff reports.
