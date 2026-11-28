# ADR 0007: Per-run tracing with OpenInference spans and a dependency-free recording model

- **Status:** Accepted
- **Date:** 2026-11-28

## Context

The observability story had two planes: structured logs plus the audit
trail (what was decided, durably), and CloudWatch EMF metrics (ADR 0005 —
how the fleet is doing, in aggregate). Neither answers the question an
engineer actually asks about one specific bad answer: *what happened
inside this run, step by step?* Which documents did retrieval really
return, and with what scores? What did the provider draft before
verification cut it? Which sentences were dropped, and why? Did a
fallback fire? Reconstructing that from logs means joining fragments by
hand; the audit record has the facts but not the timing or the shape.

The industry shape for this is a **trace**: one timed span per step,
parented under a run span, rendered by tools like Arize Phoenix using
the OpenInference semantic conventions (span kinds such as `RETRIEVER`
and `LLM`, attributes such as `retrieval.documents` and
`llm.token_count.*`). Adopting those conventions — rather than inventing
a private format — is what makes the traces legible to standard tooling.

## Decision

`tracing.py` records one trace per pipeline run when
`Settings.tracing_enabled` is on (off by default):

- a root span (`CHAIN`) carrying the request id — the same correlation
  id as the logs and the audit record, so the three planes join — plus
  the redacted question, the final answer, and the run's outcome
  (groundedness, refusal, attempts, fallback events, cost, total
  tokens);
- one child span per pipeline step: `retrieve` (`RETRIEVER`, with the
  retrieved documents and scores), `generate` (`LLM`, with the serving
  provider and prompt/completion/total token counts), `verify`
  (`CHAIN`, with kept/dropped counts and the post-verification
  groundedness). The baseline traces its two steps the same way;
- span **events** for the moments that explain an outcome: each dropped
  sentence with its reason, sanitised (instruction-shaped) sentences,
  detected conflicts, provider failovers, the retrieval keyword
  fallback, the verification kill-switch, and the gate's refusal.

Exporters sit behind one `TraceExporter` interface:

- `InMemoryTraceExporter` — tests and embedding;
- `JsonlTraceExporter` — one OTLP-shaped JSON object per trace to a file
  or the log stream, **zero dependencies**;
- `OtlpHttpTraceExporter` — materialises the recorded spans as
  OpenTelemetry SDK `ReadableSpan`s (preserving trace id, span ids, and
  parent linkage exactly) and hands them to the stock OTLP HTTP
  exporter, e.g. a local Arize Phoenix at
  `http://localhost:6006/v1/traces`. Requires the optional `tracing`
  extra (`opentelemetry-sdk`, `opentelemetry-exporter-otlp-proto-http`,
  `openinference-semantic-conventions`).

The recording model (span dataclasses, the context-local span stack, the
tracer facade the pipelines call) is deliberately **dependency-free**:
the OTEL SDK is used at export time, not as the recording machinery.

Division of labour with the existing planes, all joined by request id:
**metrics** aggregate every run (alert on rates), **traces** dissect
one run (debug this answer), **audit** is the durable, reviewer-facing
record of the decision. Export is best-effort, like the audit trail: a
failed export is logged and never fails an answer.

## Consequences

**Positive**

- A bad answer is debuggable in one view: retrieval scores, the draft,
  the drops with reasons, the fallbacks, per-step latency — no log
  archaeology.
- Phoenix renders the traces natively (retriever/LLM span kinds, token
  counts) because the conventions are OpenInference's, not invented.
- The project's hard guarantee survives: with no extras installed and
  no keys, everything — including JSONL tracing — still runs offline.
  Tests assert span structure, linkage, attributes, and the OTLP JSON
  shape hermetically, and the OTLP path is tested end-to-end against a
  local HTTP collector parsing real protobuf payloads.
- Privacy posture is unchanged: trace inputs/outputs are the *redacted*
  question and answer, matching the log/audit policy.

**Negative / accepted trade-offs**

- The OTLP replay materialises spans after the run instead of streaming
  them live from a `TracerProvider`; a long-running production service
  would typically instrument with the SDK tracer directly and a batch
  processor. Here the recorded model is the source of truth, which
  keeps tests deterministic and ids exact — the right trade at this
  scale, and the exporter boundary is where it would change.
- Tracing adds a small per-run overhead (span bookkeeping) when
  enabled; it is off by default and a true no-op when disabled.
- Span attributes favour debugging over economy (e.g. the full draft on
  the generate span). In a deployment with real user data, attribute
  volume and retention become a data-governance decision; the redaction
  boundary already limits what can appear.
