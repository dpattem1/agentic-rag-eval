"""Per-run tracing in the OpenInference / Arize Phoenix style.

Metrics (ADR 0005) answer "how is the fleet doing?" — aggregates over
every run. A trace answers the other question, the one an engineer asks
at 2 a.m. about *one specific bad answer*: what exactly happened inside
this run, step by step, in order, with the evidence each step saw?

When tracing is enabled (``Settings.tracing_enabled``), every pipeline
run records one trace:

* a root span for the run (kind ``CHAIN``), carrying the request id, the
  final groundedness / refusal / cost outcome, and the redacted question
  and answer;
* one child span per pipeline step — ``retrieve`` (kind ``RETRIEVER``,
  with the retrieved documents and their scores), ``generate`` (kind
  ``LLM``, with the serving provider and token counts), ``verify`` (kind
  ``CHAIN``, with kept/dropped sentence counts) — each with its own
  latency, because a span *is* a timed interval;
* span **events** for the moments that explain an outcome: sentences the
  verifier dropped (with the reason), instruction-shaped sentences the
  sanitiser stripped, cross-document conflicts, provider failovers, the
  retrieval fallback, the answerability gate's refusal.

Span and attribute names follow the OpenInference semantic conventions
(the conventions Arize Phoenix renders), so traces exported to Phoenix
show retriever and LLM spans natively rather than as anonymous boxes.

Exporters sit behind one small interface (:class:`TraceExporter`):

* :class:`InMemoryTraceExporter` — collects traces in-process (tests,
  embedding, the README's captured example);
* :class:`JsonlTraceExporter` — one OTLP-shaped JSON object per trace to
  a sink or file. Zero dependencies: the recording model is deliberately
  dependency-free so the project's offline guarantee never depends on an
  observability add-on;
* :class:`OtlpHttpTraceExporter` — replays the recorded spans through
  the real OpenTelemetry SDK into an OTLP/HTTP endpoint (a local Arize
  Phoenix instance by default). Requires the optional ``tracing`` extra;
  without it, constructing the exporter raises :class:`ConfigurationError`
  with the install instruction.

Export is best-effort, like the audit trail: a failed export is logged
loudly and never fails the answer. See ADR 0007 for the design.
"""

from __future__ import annotations

import json
import logging
import sys
import time
import uuid
from collections.abc import Callable, Iterator, Mapping, Sequence
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Protocol

from .config import Settings, get_settings
from .errors import ConfigurationError

logger = logging.getLogger(__name__)

__all__ = [
    "INPUT_VALUE",
    "KIND_CHAIN",
    "KIND_LLM",
    "KIND_RETRIEVER",
    "LLM_MODEL_NAME",
    "LLM_TOKEN_COUNT_COMPLETION",
    "LLM_TOKEN_COUNT_PROMPT",
    "LLM_TOKEN_COUNT_TOTAL",
    "OUTPUT_VALUE",
    "RETRIEVAL_DOCUMENTS",
    "SPAN_KIND",
    "AttributeValue",
    "InMemoryTraceExporter",
    "JsonlTraceExporter",
    "OtlpHttpTraceExporter",
    "RunTracer",
    "SpanData",
    "SpanEvent",
    "TraceExporter",
    "TraceSink",
    "build_run_tracer",
    "format_span_tree",
    "span_to_otlp_dict",
    "trace_to_otlp_dict",
]

# -- OpenInference semantic conventions -------------------------------------
# Key strings mirror openinference.semconv.trace.SpanAttributes; they are
# declared here (rather than imported) so the recording path stays
# dependency-free. The OTLP exporter uses the real semconv package's
# ecosystem — the wire format is identical either way.
SPAN_KIND = "openinference.span.kind"
INPUT_VALUE = "input.value"
OUTPUT_VALUE = "output.value"
LLM_MODEL_NAME = "llm.model_name"
LLM_TOKEN_COUNT_PROMPT = "llm.token_count.prompt"
LLM_TOKEN_COUNT_COMPLETION = "llm.token_count.completion"
LLM_TOKEN_COUNT_TOTAL = "llm.token_count.total"
RETRIEVAL_DOCUMENTS = "retrieval.documents"

# OpenInference span kinds used by the pipelines.
KIND_CHAIN = "CHAIN"
KIND_RETRIEVER = "RETRIEVER"
KIND_LLM = "LLM"

AttributeValue = (
    str | bool | int | float | Sequence[str] | Sequence[int] | Sequence[float] | Sequence[bool]
)

# A sink receives one serialised OTLP JSON line (mirrors the EMF MetricSink).
TraceSink = Callable[[str], None]


# -- span model ---------------------------------------------------------------


@dataclass
class SpanEvent:
    """A timestamped annotation on a span (a drop, a fallback, a conflict)."""

    name: str
    attributes: dict[str, AttributeValue] = field(default_factory=dict)
    timestamp_unix_nano: int = field(default_factory=time.time_ns)


@dataclass
class SpanData:
    """One completed span. Plain data: serialisable, diffable, testable."""

    name: str
    trace_id: str
    span_id: str
    parent_span_id: str | None
    kind: str
    start_unix_nano: int
    end_unix_nano: int
    attributes: dict[str, AttributeValue] = field(default_factory=dict)
    events: list[SpanEvent] = field(default_factory=list)
    status: str = "OK"

    @property
    def duration_ms(self) -> float:
        return (self.end_unix_nano - self.start_unix_nano) / 1_000_000


@dataclass
class _SpanBuilder:
    """A span under construction (mutable until the context manager exits)."""

    name: str
    trace_id: str
    span_id: str
    parent_span_id: str | None
    kind: str
    start_unix_nano: int
    attributes: dict[str, AttributeValue] = field(default_factory=dict)
    events: list[SpanEvent] = field(default_factory=list)
    status: str = "OK"

    def finish(self) -> SpanData:
        return SpanData(
            name=self.name,
            trace_id=self.trace_id,
            span_id=self.span_id,
            parent_span_id=self.parent_span_id,
            kind=self.kind,
            start_unix_nano=self.start_unix_nano,
            end_unix_nano=time.time_ns(),
            attributes=dict(self.attributes),
            events=list(self.events),
            status=self.status,
        )


class SpanHandle:
    """The caller-facing view of an open span (a no-op when tracing is off)."""

    def __init__(self, builder: _SpanBuilder | None) -> None:
        self._builder = builder

    def set_attribute(self, key: str, value: AttributeValue) -> None:
        if self._builder is not None:
            self._builder.attributes[key] = value

    def set_attributes(self, attributes: Mapping[str, AttributeValue]) -> None:
        if self._builder is not None:
            self._builder.attributes.update(attributes)

    def add_event(self, name: str, attributes: Mapping[str, AttributeValue] | None = None) -> None:
        if self._builder is not None:
            self._builder.events.append(SpanEvent(name=name, attributes=dict(attributes or {})))


_NULL_HANDLE = SpanHandle(None)


# -- exporters ------------------------------------------------------------------


class TraceExporter(Protocol):
    """Where completed traces go. ``export`` must not raise into callers."""

    def export(self, trace_id: str, spans: list[SpanData]) -> None:
        """Export one completed trace (all of its spans, any order)."""
        ...


class InMemoryTraceExporter:
    """Collects traces in a list — tests, embedding, documentation captures."""

    def __init__(self) -> None:
        self.traces: list[list[SpanData]] = []

    def export(self, trace_id: str, spans: list[SpanData]) -> None:
        self.traces.append(list(spans))

    def clear(self) -> None:
        self.traces.clear()


def _default_trace_sink(line: str) -> None:
    # Raw lines on stderr, NOT through the JSON log formatter — an OTLP
    # payload must reach its destination byte-for-byte (same reasoning as
    # the EMF sink in observability.py).
    sys.stderr.write(line + "\n")


class JsonlTraceExporter:
    """Writes one OTLP-shaped JSON object per trace to a sink or a file."""

    def __init__(
        self,
        sink: TraceSink | None = None,
        *,
        path: Path | None = None,
        service_name: str = "agentic-rag-eval",
    ) -> None:
        self._service_name = service_name
        if sink is not None:
            self._sink = sink
        elif path is not None:
            self._sink = self._file_sink(path)
        else:
            self._sink = _default_trace_sink

    @staticmethod
    def _file_sink(path: Path) -> TraceSink:
        def write(line: str) -> None:
            path.parent.mkdir(parents=True, exist_ok=True)
            with path.open("a", encoding="utf-8") as handle:
                handle.write(line + "\n")

        return write

    def export(self, trace_id: str, spans: list[SpanData]) -> None:
        payload = trace_to_otlp_dict(spans, service_name=self._service_name)
        self._sink(json.dumps(payload))


class OtlpHttpTraceExporter:
    """Exports traces to an OTLP/HTTP endpoint (e.g. local Arize Phoenix).

    The recorded spans are materialised as OpenTelemetry SDK
    ``ReadableSpan`` objects — preserving the recorded trace id, span
    ids, and parent linkage exactly — and handed to the stock OTLP HTTP
    exporter, so the wire traffic is genuine OTLP produced by the
    reference implementation while the recording path stays
    dependency-free. Requires the optional ``tracing`` extra.
    """

    def __init__(self, endpoint: str, *, service_name: str = "agentic-rag-eval") -> None:
        try:
            import opentelemetry.sdk.trace  # noqa: F401
        except ImportError as exc:
            raise ConfigurationError(
                "OTLP trace export requires the 'tracing' extra — "
                "pip install 'agentic-rag-eval[tracing]'"
            ) from exc
        self._endpoint = endpoint
        self._service_name = service_name

    def export(self, trace_id: str, spans: list[SpanData]) -> None:
        from opentelemetry import trace as otel_trace
        from opentelemetry.exporter.otlp.proto.http.trace_exporter import (
            OTLPSpanExporter,
        )
        from opentelemetry.sdk.resources import Resource
        from opentelemetry.sdk.trace import Event, ReadableSpan
        from opentelemetry.sdk.util.instrumentation import InstrumentationScope

        resource = Resource.create({"service.name": self._service_name})
        scope = InstrumentationScope("agentic_rag_eval.tracing")
        flags = otel_trace.TraceFlags(otel_trace.TraceFlags.SAMPLED)

        def context_of(span_id_hex: str) -> otel_trace.SpanContext:
            return otel_trace.SpanContext(
                trace_id=int(trace_id, 16),
                span_id=int(span_id_hex, 16),
                is_remote=False,
                trace_flags=flags,
            )

        readable = [
            ReadableSpan(
                name=span.name,
                context=context_of(span.span_id),
                parent=(
                    context_of(span.parent_span_id) if span.parent_span_id is not None else None
                ),
                resource=resource,
                attributes={SPAN_KIND: span.kind, **span.attributes},
                events=[
                    Event(
                        name=event.name,
                        attributes=dict(event.attributes),
                        timestamp=event.timestamp_unix_nano,
                    )
                    for event in span.events
                ],
                kind=otel_trace.SpanKind.INTERNAL,
                status=otel_trace.Status(
                    otel_trace.StatusCode.ERROR
                    if span.status == "ERROR"
                    else otel_trace.StatusCode.OK
                ),
                start_time=span.start_unix_nano,
                end_time=span.end_unix_nano,
                instrumentation_scope=scope,
            )
            for span in spans
        ]
        exporter = OTLPSpanExporter(endpoint=self._endpoint)
        try:
            exporter.export(readable)
        finally:
            exporter.shutdown()


# -- OTLP JSON serialisation ----------------------------------------------------


def _otlp_value(value: AttributeValue) -> dict[str, Any]:
    if isinstance(value, bool):  # before int: bool is an int subclass
        return {"boolValue": value}
    if isinstance(value, str):
        return {"stringValue": value}
    if isinstance(value, int):
        return {"intValue": str(value)}
    if isinstance(value, float):
        return {"doubleValue": value}
    return {"arrayValue": {"values": [_otlp_value(item) for item in value]}}


def _otlp_attributes(attributes: Mapping[str, AttributeValue]) -> list[dict[str, Any]]:
    return [{"key": key, "value": _otlp_value(value)} for key, value in attributes.items()]


def span_to_otlp_dict(span: SpanData) -> dict[str, Any]:
    """Serialise one span in the OTLP/HTTP JSON shape."""
    result: dict[str, Any] = {
        "traceId": span.trace_id,
        "spanId": span.span_id,
        "name": span.name,
        "kind": 1,  # SPAN_KIND_INTERNAL
        "startTimeUnixNano": str(span.start_unix_nano),
        "endTimeUnixNano": str(span.end_unix_nano),
        "attributes": _otlp_attributes({SPAN_KIND: span.kind, **span.attributes}),
        "events": [
            {
                "name": event.name,
                "timeUnixNano": str(event.timestamp_unix_nano),
                "attributes": _otlp_attributes(event.attributes),
            }
            for event in span.events
        ],
        "status": {"code": 2 if span.status == "ERROR" else 1},
    }
    if span.parent_span_id is not None:
        result["parentSpanId"] = span.parent_span_id
    return result


def trace_to_otlp_dict(
    spans: list[SpanData], *, service_name: str = "agentic-rag-eval"
) -> dict[str, Any]:
    """Serialise a whole trace as one OTLP ``ExportTraceServiceRequest``."""
    return {
        "resourceSpans": [
            {
                "resource": {
                    "attributes": [
                        {
                            "key": "service.name",
                            "value": {"stringValue": service_name},
                        }
                    ]
                },
                "scopeSpans": [
                    {
                        "scope": {"name": "agentic_rag_eval.tracing"},
                        "spans": [span_to_otlp_dict(span) for span in spans],
                    }
                ],
            }
        ]
    }


def format_span_tree(spans: list[SpanData]) -> str:
    """Render a trace as an indented tree (README captures, debugging)."""
    by_id = {span.span_id: span for span in spans}
    children: dict[str, list[SpanData]] = {}
    roots: list[SpanData] = []
    for span in spans:
        if span.parent_span_id is not None and span.parent_span_id in by_id:
            children.setdefault(span.parent_span_id, []).append(span)
        else:
            roots.append(span)
    lines: list[str] = []

    def render(span: SpanData, depth: int) -> None:
        indent = "  " * depth
        lines.append(f"{indent}{span.name} [{span.kind}] {span.duration_ms:.2f} ms")
        for event in span.events:
            lines.append(f"{indent}  ↳ {event.name}")
        for child in sorted(children.get(span.span_id, []), key=lambda s: s.start_unix_nano):
            render(child, depth + 1)

    for root in sorted(roots, key=lambda s: s.start_unix_nano):
        render(root, 0)
    return "\n".join(lines)


# -- the tracer facade ------------------------------------------------------------


@dataclass
class _TraceState:
    """Bookkeeping for the trace currently being recorded (context-local)."""

    trace_id: str
    spans: list[SpanData] = field(default_factory=list)
    stack: list[_SpanBuilder] = field(default_factory=list)


_TRACE_STATE: ContextVar[_TraceState | None] = ContextVar("agentic_rag_trace_state", default=None)


class RunTracer:
    """Records pipeline runs as traces; a true no-op when disabled.

    Pipelines hold one tracer and open spans unconditionally — the
    enabled/disabled decision lives here, not at every call site (the
    same pattern as the metrics sink in :mod:`observability`).
    """

    def __init__(self, exporter: TraceExporter | None = None, *, enabled: bool = True) -> None:
        self._exporter = exporter
        self._enabled = enabled and exporter is not None

    @property
    def enabled(self) -> bool:
        return self._enabled

    @contextmanager
    def run(
        self,
        *,
        pipeline: str,
        request_id: str,
        attributes: Mapping[str, AttributeValue] | None = None,
    ) -> Iterator[SpanHandle]:
        """Open the root span of a trace for one pipeline run."""
        if not self._enabled or _TRACE_STATE.get() is not None:
            # Disabled — or a nested run inside an active trace, which the
            # step spans already cover.
            yield _NULL_HANDLE
            return
        state = _TraceState(trace_id=uuid.uuid4().hex)
        token = _TRACE_STATE.set(state)
        root_attributes: dict[str, AttributeValue] = {
            "agentic.pipeline": pipeline,
            "agentic.request_id": request_id,
        }
        root_attributes.update(attributes or {})
        try:
            with self._open_span(state, f"{pipeline}.run", KIND_CHAIN, root_attributes) as handle:
                yield handle
        finally:
            _TRACE_STATE.reset(token)
            self._export(state)

    @contextmanager
    def span(
        self,
        name: str,
        *,
        kind: str,
        attributes: Mapping[str, AttributeValue] | None = None,
    ) -> Iterator[SpanHandle]:
        """Open a child span inside the active trace (no-op outside one)."""
        state = _TRACE_STATE.get()
        if not self._enabled or state is None:
            yield _NULL_HANDLE
            return
        with self._open_span(state, name, kind, dict(attributes or {})) as handle:
            yield handle

    @contextmanager
    def _open_span(
        self,
        state: _TraceState,
        name: str,
        kind: str,
        attributes: dict[str, AttributeValue],
    ) -> Iterator[SpanHandle]:
        builder = _SpanBuilder(
            name=name,
            trace_id=state.trace_id,
            span_id=uuid.uuid4().hex[:16],
            parent_span_id=state.stack[-1].span_id if state.stack else None,
            kind=kind,
            start_unix_nano=time.time_ns(),
            attributes=dict(attributes),
        )
        state.stack.append(builder)
        try:
            yield SpanHandle(builder)
        except Exception as exc:
            builder.status = "ERROR"
            builder.events.append(
                SpanEvent(
                    name="exception",
                    attributes={
                        "exception.type": type(exc).__name__,
                        "exception.message": str(exc),
                    },
                )
            )
            raise
        finally:
            state.stack.pop()
            state.spans.append(builder.finish())

    def _export(self, state: _TraceState) -> None:
        if self._exporter is None or not state.spans:
            return
        try:
            self._exporter.export(state.trace_id, list(state.spans))
        except Exception:
            # Best-effort, like the audit trail: a broken exporter must
            # never fail an answer, but the failure itself is logged.
            logger.exception("trace export failed", extra={"event": "trace_export_failed"})


def build_run_tracer(
    settings: Settings | None = None,
    exporter: TraceExporter | None = None,
) -> RunTracer:
    """Build the tracer for a pipeline from settings (or an injected exporter).

    An explicitly injected exporter always wins (tests, embedding). From
    settings: tracing off → disabled tracer; an OTLP endpoint configured
    → :class:`OtlpHttpTraceExporter`; otherwise JSONL lines to
    ``trace_log_path`` or the log stream.
    """
    settings = settings or get_settings()
    if exporter is not None:
        return RunTracer(exporter, enabled=True)
    if not settings.tracing_enabled:
        return RunTracer(None, enabled=False)
    if settings.tracing_otlp_endpoint:
        return RunTracer(
            OtlpHttpTraceExporter(
                settings.tracing_otlp_endpoint,
                service_name=settings.tracing_service_name,
            ),
            enabled=True,
        )
    return RunTracer(
        JsonlTraceExporter(
            path=settings.trace_log_path,
            service_name=settings.tracing_service_name,
        ),
        enabled=True,
    )
