# ADR 0005: CloudWatch metrics via Embedded Metric Format, not direct API publishing

- **Status:** Accepted
- **Date:** 2026-11-28

## Context

The service needs operational metrics — request volume, latency, cost per
query, groundedness of served answers, fallback and refusal counts — in
the platform the business already watches (CloudWatch, per the project's
AWS-facing design). Two integration shapes exist: call `PutMetricData`
from the process (direct API publishing), or emit Embedded Metric Format
(EMF) blobs to the log stream and let the CloudWatch Logs agent extract
them. The choice affects credentials, failure modes, and testability.

## Decision

Emit EMF. `observability.py` builds one EMF JSON line per pipeline run —
namespace from `Settings.metrics_namespace`, one dimension (`Pipeline`),
seven metrics (`RequestCount`, `LatencyMs`, `CostUsd`, `TotalTokens`,
`Groundedness`, `FallbackCount`, `RefusalCount`) — and writes it raw to
the log stream (or a caller-supplied sink) when
`Settings.metrics_enabled` is on. Emission is off by default so library
use, tests, and the offline demo stay silent unless configured. A
dashboard template (`docs/cloudwatch-dashboard.json`) is provided as a
starting point and labelled as a template; nothing in the repo creates
AWS resources.

## Consequences

**Positive**

- **No credentials in-process.** The application never holds AWS keys
  for metrics and makes no AWS API calls; the platform's log agent owns
  that identity. A whole class of misconfiguration and exfiltration
  risk disappears.
- **Metrics cannot take the service down.** A failed log write is a lost
  metric line, not a failed answer — unlike a synchronous
  `PutMetricData` call in the request path, which adds a network
  dependency (and its latency and failure modes) to every answer.
- **Hermetic tests.** The EMF blob is just JSON: the test suite
  validates its structure (namespace, dimension keys present as fields,
  every declared metric carrying a value, valid units) with no AWS
  anything.

**Negative / accepted trade-offs**

- Extraction is asynchronous: metrics appear in CloudWatch when the log
  agent ships them, seconds behind the request. Acceptable for
  operational dashboards and alarms at minute granularity; not a
  real-time control signal.
- EMF carries at most 100 metrics and 30 dimensions per blob and bills
  as log ingestion plus metrics; at this project's scale (7 metrics, 1
  dimension) neither limit binds, but a high-cardinality future design
  would need to revisit this ADR.
- Locally, the lines are just log lines — a developer must know to look
  for them. The README's observability section says so.
