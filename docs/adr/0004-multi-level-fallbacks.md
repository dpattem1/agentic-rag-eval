# ADR 0004: Multi-level fallbacks — degrade in the open, refuse rather than invent

- **Status:** Accepted
- **Date:** 2026-11-28

## Context

The pipeline has four distinct failure points, each with a different
correct response: the model provider can be down or flaky; retrieval can
find only weak evidence; verification can (correctly) destroy the entire
draft; and in an incident, verification itself may need to be switched off
to restore service. A design that treats all four as "return an error" —
or worse, "return whatever we have" — either takes the service down for
transient faults or ships ungrounded text under pressure. The business
cost asymmetry matters: a degraded or refused answer is a support ticket;
a confident wrong answer in a regulated setting is a complaint or a
finding.

## Decision

Four fallback levels, each observable in the trace, the audit record, and
the operational metrics:

1. **Provider failover** (ADR 0003): a primary failure serves from the
   secondary and records `provider_failover`. The graph detects the
   failover via the chain's counter, so the event is attributed to the
   run that experienced it.
2. **Retrieval fallback**: when the TF-IDF top score falls below
   `retrieval_fallback_threshold`, the keyword-overlap retriever serves
   the query instead and the run is marked degraded
   (`retrieval_keyword_fallback`). The engines fail differently — TF-IDF
   dilutes exact-phrase matches with common terms; keyword overlap does
   not — so the fallback is a genuinely different second opinion, not a
   retry of the same opinion.
3. **Answer-level fallback**: when verification drops every sentence, or
   the verified answer fails the answerability gate (IDF-weighted
   coverage of the question's distinctive terms below
   `min_answer_coverage`), the run returns the explicit
   insufficient-evidence refusal — never an empty string, never the
   unverified draft. A grounded answer to a *different* question is
   still a wrong answer; the gate exists because verification alone
   cannot see that failure mode.
4. **Verification kill-switch**: `verification_enabled=False` passes
   drafts through unverified for incident response. It is deliberately
   loud: a WARNING log per run, a trace entry, and a
   `verification_disabled` event on the audit record and in the metrics,
   so the period of unverified service is exactly delimited afterwards.

Every fallback event lands in the audit record's `fallbacks` list and in
the run's EMF `FallbackCount` (ADR 0005).

## Consequences

**Positive**

- Transient provider and retrieval failures degrade the answer instead
  of failing the request; the degradation is attributed and countable,
  so "how often are we degraded?" is a metric, not an anecdote.
- The refusal path converts the worst failure mode (confident, wrong,
  fluent) into the cheapest one (an honest "I don't know" a human can
  route around). The adversarial suite measures it: refusal accuracy
  1.00 for the agentic pipeline against 0.00 for the baseline.
- The kill-switch makes the incident trade-off explicit and auditable
  instead of an unrecorded code change under pressure.

**Negative / accepted trade-offs**

- The answerability gate is a heuristic. Its threshold was set from
  measured margins on the demo corpus (golden answers cover ≥ 0.58 of
  their questions' weighted terms; unanswerable ones ≤ 0.40), not from
  theory — on a different corpus it must be re-measured, and the
  setting exists precisely so that it can be.
- The keyword fallback's scores are not comparable to TF-IDF's; the
  design accepts that by treating the fallback as a replacement verdict
  ("TF-IDF's evidence was too weak to use"), never by merging rankings.
- Failover to the mock provider produces extractive answers of visibly
  lower fluency. That is the intended trade: a plainer true answer over
  no answer, with `served_by` saying which happened.
