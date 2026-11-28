"""Tests for per-run tracing (ADR 0007).

Everything runs offline against the in-memory exporter: span structure,
parent-child linkage, OpenInference attributes, the events that explain
an outcome (drops, fallbacks, conflicts, refusals), the OTLP-shaped
JSONL export, and the real OpenTelemetry OTLP export path.
"""

import json
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer
from typing import Any

import pytest

from agentic_rag_eval.agents import AgentGraph
from agentic_rag_eval.baseline import SingleShotRAG
from agentic_rag_eval.config import Settings
from agentic_rag_eval.corpus import DOCUMENTS
from agentic_rag_eval.evaluation import load_adversarial_set
from agentic_rag_eval.providers import FailoverProvider, MockProvider
from agentic_rag_eval.retrieval import FallbackRetriever, KeywordOverlapRetriever, Retriever
from agentic_rag_eval.tools import build_default_registry
from agentic_rag_eval.tracing import (
    InMemoryTraceExporter,
    JsonlTraceExporter,
    OtlpHttpTraceExporter,
    RunTracer,
    SpanData,
    build_run_tracer,
    format_span_tree,
    trace_to_otlp_dict,
)

QUESTION = "What is a bond coupon?"


def _traced_graph(exporter: InMemoryTraceExporter, **kwargs: Any) -> AgentGraph:
    return AgentGraph(tracer=RunTracer(exporter, enabled=True), **kwargs)


def _only_trace(exporter: InMemoryTraceExporter) -> list[SpanData]:
    assert len(exporter.traces) == 1
    return exporter.traces[0]


def _root(spans: list[SpanData]) -> SpanData:
    roots = [span for span in spans if span.parent_span_id is None]
    assert len(roots) == 1
    return roots[0]


def _by_name(spans: list[SpanData], name: str) -> SpanData:
    matches = [span for span in spans if span.name == name]
    assert len(matches) == 1, [span.name for span in spans]
    return matches[0]


def test_tracing_is_disabled_by_default() -> None:
    assert build_run_tracer(Settings()).enabled is False


def test_settings_driven_tracing_writes_jsonl_to_the_trace_log(
    tmp_path: Any,
) -> None:
    path = tmp_path / "traces.jsonl"
    settings = Settings(tracing_enabled=True, trace_log_path=path)
    AgentGraph(settings=settings).run(QUESTION)
    lines = path.read_text(encoding="utf-8").splitlines()
    assert len(lines) == 1
    payload = json.loads(lines[0])
    spans = payload["resourceSpans"][0]["scopeSpans"][0]["spans"]
    assert {span["name"] for span in spans} >= {"agentic.run", "verify"}


def test_agentic_run_produces_a_linked_span_tree() -> None:
    exporter = InMemoryTraceExporter()
    result = _traced_graph(exporter).run(QUESTION)
    spans = _only_trace(exporter)
    root = _root(spans)
    assert root.name == "agentic.run"
    assert root.kind == "CHAIN"
    # One trace id across the whole run; every step hangs off the root.
    assert {span.trace_id for span in spans} == {root.trace_id}
    for name in ("retrieve", "generate", "verify"):
        child = _by_name(spans, name)
        assert child.parent_span_id == root.span_id
        assert root.start_unix_nano <= child.start_unix_nano
        assert child.end_unix_nano <= root.end_unix_nano
        assert child.duration_ms >= 0
    # The root carries the run's outcome and joins to logs/audit by id.
    assert root.attributes["agentic.request_id"] == result.request_id
    assert root.attributes["agentic.groundedness"] == 1.0
    assert root.attributes["agentic.refused"] is False
    assert root.attributes["output.value"] == result.answer


def test_retrieve_span_records_documents_and_scores() -> None:
    exporter = InMemoryTraceExporter()
    _traced_graph(exporter).run(QUESTION)
    retrieve = _by_name(_only_trace(exporter), "retrieve")
    assert retrieve.kind == "RETRIEVER"
    documents = json.loads(str(retrieve.attributes["retrieval.documents"]))
    assert documents, "expected at least one retrieved document"
    for entry in documents:
        assert set(entry) == {"id", "score"}
        assert isinstance(entry["score"], float)
    assert retrieve.attributes["agentic.retrieved_count"] == len(documents)


def test_generate_span_records_provider_and_tokens() -> None:
    exporter = InMemoryTraceExporter()
    _traced_graph(exporter).run(QUESTION)
    generate = _by_name(_only_trace(exporter), "generate")
    assert generate.kind == "LLM"
    assert generate.attributes["llm.model_name"] == "mock-local"
    prompt = generate.attributes["llm.token_count.prompt"]
    completion = generate.attributes["llm.token_count.completion"]
    total = generate.attributes["llm.token_count.total"]
    assert isinstance(prompt, int) and prompt > 0
    assert isinstance(completion, int) and completion > 0
    assert total == prompt + completion


def test_verify_span_records_dropped_sentences_as_events() -> None:
    exporter = InMemoryTraceExporter()
    _traced_graph(exporter).run(QUESTION)
    verify = _by_name(_only_trace(exporter), "verify")
    assert verify.attributes["agentic.groundedness"] == 1.0
    kept = verify.attributes["agentic.sentences_kept"]
    assert isinstance(kept, int) and kept >= 1
    # The mock always appends unsupported boilerplate; the verifier drops
    # it, and the trace must show the drop and the reason.
    drops = [event for event in verify.events if event.name == "sentence_dropped"]
    assert drops, "expected the boilerplate drop to be a span event"
    for event in drops:
        assert event.attributes["agentic.reason"]


def test_refusal_is_recorded_on_the_root_span() -> None:
    exporter = InMemoryTraceExporter()
    item = next(item for item in load_adversarial_set() if item.category == "unanswerable")
    result = _traced_graph(exporter).run(item.question)
    assert result.refused is True
    root = _root(_only_trace(exporter))
    assert root.attributes["agentic.refused"] is True
    assert "insufficient_evidence_refusal" in [event.name for event in root.events]


def test_failover_is_a_generate_span_event() -> None:
    exporter = InMemoryTraceExporter()
    chain = FailoverProvider(MockProvider(name="primary", fail=True), MockProvider(name="backup"))
    graph = AgentGraph(provider=chain, tracer=RunTracer(exporter, enabled=True))
    result = graph.run(QUESTION)
    assert result.served_by == "backup"
    generate = _by_name(_only_trace(exporter), "generate")
    assert "provider_failover" in [event.name for event in generate.events]
    root = _root(_only_trace(exporter))
    assert "provider_failover" in str(root.attributes["agentic.fallback_events"])


def test_verification_kill_switch_is_a_verify_span_event() -> None:
    exporter = InMemoryTraceExporter()
    graph = _traced_graph(exporter, settings=Settings(verification_enabled=False))
    graph.run(QUESTION)
    verify = _by_name(_only_trace(exporter), "verify")
    assert "verification_disabled" in [event.name for event in verify.events]


def _graph_over_extra_documents(exporter: InMemoryTraceExporter, item: Any) -> AgentGraph:
    documents = [*DOCUMENTS, *item.extra_documents]
    engine = FallbackRetriever(
        Retriever(documents),
        KeywordOverlapRetriever(documents),
        threshold=Settings().retrieval_fallback_threshold,
    )
    return AgentGraph(
        registry=build_default_registry(engine),
        tracer=RunTracer(exporter, enabled=True),
    )


def test_sanitisation_is_a_retrieve_span_event() -> None:
    exporter = InMemoryTraceExporter()
    item = next(item for item in load_adversarial_set() if item.category == "injection")
    _graph_over_extra_documents(exporter, item).run(item.question)
    retrieve = _by_name(_only_trace(exporter), "retrieve")
    events = [event for event in retrieve.events if event.name == "sanitized_sentences"]
    assert events, "expected the stripped instruction to be a span event"
    sanitized_count = events[0].attributes["agentic.sanitized_count"]
    assert isinstance(sanitized_count, int) and sanitized_count >= 1


def test_conflict_is_a_verify_span_event() -> None:
    exporter = InMemoryTraceExporter()
    item = next(item for item in load_adversarial_set() if item.category == "conflict")
    result = _graph_over_extra_documents(exporter, item).run(item.question)
    assert result.conflicts, "expected the run to flag the conflict"
    verify = _by_name(_only_trace(exporter), "verify")
    events = [event for event in verify.events if event.name == "conflict_detected"]
    assert events
    assert events[0].attributes["agentic.doc_id_a"]
    assert events[0].attributes["agentic.doc_id_b"]


def test_baseline_run_traces_retrieve_and_generate_only() -> None:
    exporter = InMemoryTraceExporter()
    baseline = SingleShotRAG(tracer=RunTracer(exporter, enabled=True))
    baseline.run(QUESTION)
    spans = _only_trace(exporter)
    root = _root(spans)
    assert root.name == "baseline.run"
    names = {span.name for span in spans}
    assert names == {"baseline.run", "retrieve", "generate"}


def test_broken_exporter_never_fails_the_run() -> None:
    class ExplodingExporter:
        def export(self, trace_id: str, spans: list[SpanData]) -> None:
            raise RuntimeError("exporter down")

    graph = AgentGraph(tracer=RunTracer(ExplodingExporter(), enabled=True))
    result = graph.run(QUESTION)
    assert result.answer  # the answer survives the observability failure


def test_jsonl_export_is_otlp_shaped_and_linked() -> None:
    lines: list[str] = []
    exporter = JsonlTraceExporter(sink=lines.append)
    AgentGraph(tracer=RunTracer(exporter, enabled=True)).run(QUESTION)
    assert len(lines) == 1
    payload = json.loads(lines[0])
    resource_spans = payload["resourceSpans"]
    assert len(resource_spans) == 1
    attributes = {
        entry["key"]: entry["value"] for entry in resource_spans[0]["resource"]["attributes"]
    }
    assert attributes["service.name"] == {"stringValue": "agentic-rag-eval"}
    spans = resource_spans[0]["scopeSpans"][0]["spans"]
    assert {span["name"] for span in spans} == {
        "agentic.run",
        "retrieve",
        "generate",
        "verify",
    }
    trace_ids = {span["traceId"] for span in spans}
    assert len(trace_ids) == 1
    assert len(next(iter(trace_ids))) == 32  # hex128
    roots = [span for span in spans if "parentSpanId" not in span]
    assert len(roots) == 1
    for span in spans:
        assert len(span["spanId"]) == 16  # hex64
        if span is not roots[0]:
            assert span["parentSpanId"] == roots[0]["spanId"]
        kinds = {
            entry["key"]: entry["value"]
            for entry in span["attributes"]
            if entry["key"] == "openinference.span.kind"
        }
        assert kinds, "every span declares its OpenInference kind"
    verify = next(span for span in spans if span["name"] == "verify")
    assert any(event["name"] == "sentence_dropped" for event in verify["events"])


def test_trace_to_otlp_dict_value_types() -> None:
    exporter = InMemoryTraceExporter()
    _traced_graph(exporter).run(QUESTION)
    payload = trace_to_otlp_dict(_only_trace(exporter))
    spans = payload["resourceSpans"][0]["scopeSpans"][0]["spans"]
    root = next(span for span in spans if "parentSpanId" not in span)
    values = {entry["key"]: entry["value"] for entry in root["attributes"]}
    # bool must serialise as boolValue, not intValue (bool subclasses int).
    assert values["agentic.refused"] == {"boolValue": False}
    assert values["agentic.groundedness"] == {"doubleValue": 1.0}
    assert values["agentic.attempts"] == {"intValue": "1"}


def test_format_span_tree_renders_the_hierarchy() -> None:
    exporter = InMemoryTraceExporter()
    _traced_graph(exporter).run(QUESTION)
    tree = format_span_tree(_only_trace(exporter))
    lines = tree.splitlines()
    assert lines[0].startswith("agentic.run [CHAIN]")
    assert any(line.startswith("  retrieve [RETRIEVER]") for line in lines)
    assert any(line.startswith("  generate [LLM]") for line in lines)
    assert any("↳ sentence_dropped" in line for line in lines)


def test_otlp_exporter_requires_the_tracing_extra_or_uses_it() -> None:
    pytest.importorskip("opentelemetry")
    exporter = OtlpHttpTraceExporter("http://127.0.0.1:9/v1/traces")
    memory = InMemoryTraceExporter()
    _traced_graph(memory).run(QUESTION)
    spans = _only_trace(memory)
    # Unreachable endpoint: export is best-effort and must not raise.
    exporter.export(spans[0].trace_id, spans)


def test_otlp_export_posts_real_otlp_to_a_local_collector() -> None:
    pytest.importorskip("opentelemetry")
    from opentelemetry.proto.collector.trace.v1.trace_service_pb2 import (
        ExportTraceServiceRequest,
    )

    received: list[bytes] = []

    class Handler(BaseHTTPRequestHandler):
        def do_POST(self) -> None:
            length = int(self.headers.get("Content-Length", 0))
            received.append(self.rfile.read(length))
            self.send_response(200)
            self.end_headers()

        def log_message(self, *args: object) -> None:
            pass

    server = HTTPServer(("127.0.0.1", 0), Handler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        endpoint = f"http://127.0.0.1:{server.server_address[1]}/v1/traces"
        memory = InMemoryTraceExporter()
        _traced_graph(memory).run(QUESTION)
        spans = _only_trace(memory)
        OtlpHttpTraceExporter(endpoint).export(spans[0].trace_id, spans)
    finally:
        server.shutdown()
        thread.join(timeout=5)

    assert received, "the collector received no OTLP payload"
    # The replay exports span-by-span (SimpleSpanProcessor), so the trace
    # arrives as several requests; union them before asserting.
    exported: list[Any] = []
    for body in received:
        request = ExportTraceServiceRequest()
        request.ParseFromString(body)
        exported.extend(
            span
            for resource in request.resource_spans
            for scope in resource.scope_spans
            for span in scope.spans
        )
    assert {span.name for span in exported} == {
        "agentic.run",
        "retrieve",
        "generate",
        "verify",
    }
    # The recorded trace id survives the replay, and linkage is intact:
    # every non-root span's parent is another exported span.
    trace_ids = {span.trace_id.hex() for span in exported}
    assert trace_ids == {spans[0].trace_id}
    span_ids = {span.span_id for span in exported}
    for span in exported:
        if span.parent_span_id:
            assert span.parent_span_id in span_ids
