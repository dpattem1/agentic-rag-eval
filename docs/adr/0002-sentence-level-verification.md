# ADR 0002: Sentence-level verification as a pipeline step, not a prompt instruction

- **Status:** Accepted
- **Date:** 2026-11-27

## Context

The core risk in the target setting is the unsupported claim: a fluent
sentence in the answer that the source documents never made. Two candidate
controls:

1. **Prompt-level** — instruct the model to "only use the context" and trust
   compliance. Cheap, but unenforceable and unmeasurable: when it fails,
   nothing in the system knows.
2. **Pipeline-level** — a discrete verification step after generation that
   checks each answer sentence against the retrieved evidence and removes
   the ones it cannot support.

## Decision

Verification is a separate graph node with a hard rule: a sentence survives
only if at least half of its content tokens appear in some retrieved
context sentence (the support threshold lives in `metrics.py`). Dropped
sentences are not silently swallowed — each is recorded with its reason in
the run's trace and in the audit record. If verification empties the answer
entirely, the graph routes back to retrieval once for a second attempt with
an expanded query; it never loops indefinitely.

## Consequences

**Positive**

- The control is enforceable and measurable: groundedness is computed by
  the same function the pipeline enforces, so the evaluation number *is*
  the production behaviour, not a proxy for it.
- Reviewers get the dropped sentences and the reason for each drop — the
  audit trail shows the system working, which is what makes the output
  trustworthy to a compliance audience.
- The failure mode degrades toward silence (a shorter, fully supported
  answer, or a retry) instead of toward confident invention.

**Negative / accepted trade-offs**

- The token-overlap check is lexical, not semantic: a paraphrase that
  restates a supported fact with disjoint vocabulary can be dropped, and a
  cleverly reworded unsupported claim sharing vocabulary could survive. It
  is the right trade at this scale — deterministic, explainable, testable —
  and the seam (`sentence_supported`) is exactly where an embedding- or
  NLI-based checker would slot in for a larger deployment.
- Verification adds a small amount of latency and a second pass over the
  context; the accounting layer reports both, so the cost is visible.
