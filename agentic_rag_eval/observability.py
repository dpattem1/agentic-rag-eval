"""CloudWatch metrics via the Embedded Metric Format (EMF).

Operational metrics are emitted as EMF blobs: one JSON object per pipeline
run, written to the log stream. A CloudWatch Logs agent extracts the
metrics from the ``_aws`` block automatically — the process itself needs
**no AWS credentials and makes no AWS API calls**, which is why EMF was
chosen over direct ``PutMetricData`` publishing (ADR 0005). Locally and in
tests the lines simply land in the log output (or a caller-supplied sink)
where they can be inspected; in an AWS deployment the same lines become
metrics with no code change.

Emission is off by default (``Settings.metrics_enabled``). Each blob
declares one dimension (``Pipeline``) and seven metrics: request count,
latency, reference cost, total tokens, groundedness of the served answer,
fallback count, and refusal count — the operational shadow of the business
outcomes in ``docs/BUSINESS_CASE.md``.
"""

from __future__ import annotations

import json
import logging
import sys
import time
from collections.abc import Callable
from typing import Any

from .config import Settings, get_settings

# A sink receives one serialised EMF line. Tests pass ``list.append``; the
# default sink writes raw lines (NOT through the JSON log formatter — an
# EMF blob must reach the log stream byte-for-byte to be extracted).
MetricSink = Callable[[str], None]

_emf_logger: logging.Logger | None = None


def _default_sink(line: str) -> None:
    global _emf_logger
    if _emf_logger is None:
        logger = logging.getLogger("agentic_rag_eval.emf")
        handler = logging.StreamHandler(sys.stderr)
        handler.setFormatter(logging.Formatter("%(message)s"))
        logger.handlers = [handler]
        logger.setLevel(logging.INFO)
        logger.propagate = False
        _emf_logger = logger
    _emf_logger.info(line)


# (name, unit) pairs, in declaration order. Units are CloudWatch units.
_METRICS: tuple[tuple[str, str], ...] = (
    ("RequestCount", "Count"),
    ("LatencyMs", "Milliseconds"),
    ("CostUsd", "None"),
    ("TotalTokens", "Count"),
    ("Groundedness", "None"),
    ("FallbackCount", "Count"),
    ("RefusalCount", "Count"),
)


def build_emf_line(
    *,
    pipeline: str,
    latency_ms: float,
    cost_usd: float,
    total_tokens: int,
    groundedness: float,
    fallback_count: int,
    refused: bool,
    settings: Settings | None = None,
    timestamp_ms: int | None = None,
) -> str:
    """Serialise one run's operational metrics as an EMF JSON line."""
    settings = settings or get_settings()
    values: dict[str, float | int] = {
        "RequestCount": 1,
        "LatencyMs": round(latency_ms, 2),
        "CostUsd": round(cost_usd, 6),
        "TotalTokens": total_tokens,
        "Groundedness": round(groundedness, 4),
        "FallbackCount": fallback_count,
        "RefusalCount": 1 if refused else 0,
    }
    blob: dict[str, Any] = {
        "_aws": {
            "Timestamp": timestamp_ms if timestamp_ms is not None else int(time.time() * 1000),
            "CloudWatchMetrics": [
                {
                    "Namespace": settings.metrics_namespace,
                    "Dimensions": [["Pipeline"]],
                    "Metrics": [{"Name": name, "Unit": unit} for name, unit in _METRICS],
                }
            ],
        },
        "Pipeline": pipeline,
        **values,
    }
    return json.dumps(blob)


def emit_run_metrics(
    *,
    pipeline: str,
    latency_ms: float,
    cost_usd: float,
    total_tokens: int,
    groundedness: float,
    fallback_count: int,
    refused: bool,
    settings: Settings | None = None,
    sink: MetricSink | None = None,
) -> str | None:
    """Emit one EMF line for a run, when metrics are enabled.

    Returns the emitted line, or ``None`` when ``metrics_enabled`` is off
    (the default — library and test runs stay silent unless configured).
    """
    settings = settings or get_settings()
    if not settings.metrics_enabled:
        return None
    line = build_emf_line(
        pipeline=pipeline,
        latency_ms=latency_ms,
        cost_usd=cost_usd,
        total_tokens=total_tokens,
        groundedness=groundedness,
        fallback_count=fallback_count,
        refused=refused,
        settings=settings,
    )
    (sink or _default_sink)(line)
    return line
