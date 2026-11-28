"""The single-shot RAG baseline the agent graph is compared against.

Baseline behaviour: retrieve the single best document, hand it to the
provider, return whatever comes back — no multi-document context, no
verification, no second attempt, no answerability gate, and no
prompt-injection sanitisation of the retrieved document (context curation
is part of the agentic design under test, so the naive pipeline does not
get it). This is the "before" in the evaluation — including the adversarial
one, where its structural limits are the finding.

The baseline deliberately receives the *same* surrounding plumbing as the
agentic pipeline — redaction at both boundaries, the retrieval fallback,
the document-length policy, full token/cost/latency accounting, and (when
enabled) tracing with retrieve/generate spans (ADR 0007) — so the
evaluation isolates the variables under test (verification, gating,
sanitisation, multi-document context) instead of confounding them with
plumbing.
"""

from __future__ import annotations

import json
import time
from dataclasses import dataclass, field, replace

from .accounting import CostModel, RunAccounting, Usage, estimate_usage
from .audit import AuditRecord, AuditTrail
from .config import Settings, get_settings
from .corpus import Document
from .errors import InvalidInputError
from .logging_config import ensure_request_id, get_logger, question_fingerprint
from .metrics import groundedness, is_refusal
from .observability import MetricSink, emit_run_metrics
from .providers import Provider, default_provider
from .redaction import redact_text
from .text_utils import truncate_to_sentences
from .tools import ToolRegistry, build_fallback_registry
from .tracing import (
    INPUT_VALUE,
    KIND_LLM,
    KIND_RETRIEVER,
    LLM_MODEL_NAME,
    LLM_TOKEN_COUNT_COMPLETION,
    LLM_TOKEN_COUNT_PROMPT,
    LLM_TOKEN_COUNT_TOTAL,
    OUTPUT_VALUE,
    RETRIEVAL_DOCUMENTS,
    RunTracer,
    build_run_tracer,
)

logger = get_logger(__name__)


@dataclass
class BaselineResult:
    question: str
    answer: str
    sources: list[str]
    request_id: str = ""
    accounting: RunAccounting = field(default_factory=lambda: RunAccounting(Usage(), 0.0, 0.0))
    redactions: dict[str, int] = field(default_factory=dict)
    refused: bool = False
    fallback_events: list[str] = field(default_factory=list)


class SingleShotRAG:
    """Top-1 retrieval plus one unverified generation."""

    def __init__(
        self,
        provider: Provider | None = None,
        registry: ToolRegistry | None = None,
        settings: Settings | None = None,
        audit: AuditTrail | None = None,
        metrics_sink: MetricSink | None = None,
        tracer: RunTracer | None = None,
    ) -> None:
        self._settings = settings or get_settings()
        self._provider = provider or default_provider(self._settings)
        self._registry = registry or build_fallback_registry(self._settings)
        self._cost_model = CostModel(self._settings)
        self._audit = audit
        self._metrics_sink = metrics_sink
        self._tracer = tracer if tracer is not None else build_run_tracer(self._settings)

    def run(self, question: str) -> BaselineResult:
        if not question or not question.strip():
            raise InvalidInputError("question must not be blank")
        request_id = ensure_request_id()
        started = time.perf_counter()
        with self._tracer.run(
            pipeline="baseline",
            request_id=request_id,
            attributes={INPUT_VALUE: redact_text(question).text},
        ) as root:
            with self._tracer.span("retrieve", kind=KIND_RETRIEVER) as span:
                hits = self._registry.call("search_documents", query=question, k=1)
                fallback_events: list[str] = []
                if hits and hits[0].get("engine") == "keyword":
                    fallback_events.append("retrieval_keyword_fallback")
                    span.add_event("retrieval_keyword_fallback")
                span.set_attribute(
                    RETRIEVAL_DOCUMENTS,
                    json.dumps(
                        [
                            {
                                "id": hit["doc_id"],
                                "score": round(float(hit["score"]), 4),
                            }
                            for hit in hits
                        ]
                    ),
                )
                redactions: dict[str, int] = {}
                context: list[Document] = []
                if hits:
                    doc = self._registry.document(hits[0]["doc_id"])
                    truncated = truncate_to_sentences(doc.text, self._settings.max_doc_chars)
                    scrubbed = redact_text(truncated)
                    for key, value in scrubbed.counts.items():
                        redactions[key] = redactions.get(key, 0) + value
                    context = [replace(doc, text=scrubbed.text)]
            with self._tracer.span("generate", kind=KIND_LLM) as span:
                draft = self._provider.generate(question, context)
                usage = getattr(self._provider, "last_usage", None)
                if usage is None:
                    usage = estimate_usage(question, draft)
                span.set_attributes(
                    {
                        LLM_MODEL_NAME: str(
                            getattr(self._provider, "last_served_by", None)
                            or getattr(self._provider, "name", "unknown")
                        ),
                        LLM_TOKEN_COUNT_PROMPT: usage.prompt_tokens,
                        LLM_TOKEN_COUNT_COMPLETION: usage.completion_tokens,
                        LLM_TOKEN_COUNT_TOTAL: usage.total_tokens,
                        OUTPUT_VALUE: redact_text(draft).text,
                    }
                )
            outbound = redact_text(draft)
            for key, value in outbound.counts.items():
                redactions[key] = redactions.get(key, 0) + value
            refused = is_refusal(outbound.text)
            served_groundedness = groundedness(outbound.text, context)

            latency_ms = (time.perf_counter() - started) * 1000
            accounting = RunAccounting(
                usage=usage,
                latency_ms=latency_ms,
                cost_usd=self._cost_model.cost_usd(usage),
            )
            fingerprint, q_length = question_fingerprint(question)
            logger.info(
                "baseline run completed",
                extra={
                    "event": "run_completed",
                    "pipeline": "baseline",
                    "latency_ms": round(latency_ms, 2),
                    "cost_usd": round(accounting.cost_usd, 6),
                    "prompt_tokens": usage.prompt_tokens,
                    "completion_tokens": usage.completion_tokens,
                    "question_hash": fingerprint,
                    "question_length": q_length,
                },
            )
            if self._audit is not None:
                self._audit.record(
                    AuditRecord(
                        request_id=request_id,
                        pipeline="baseline",
                        question_redacted=redact_text(question).text,
                        retrieved=[
                            {"doc_id": hit["doc_id"], "score": hit["score"]} for hit in hits
                        ],
                        kept_sentences=[],
                        dropped_sentences=[],
                        answer_redacted=outbound.text,
                        groundedness=0.0,
                        attempts=1,
                        served_by=getattr(self._provider, "last_served_by", None)
                        or getattr(self._provider, "name", None),
                        redactions=dict(redactions),
                        accounting=accounting.to_dict(),
                        fallbacks=list(fallback_events),
                        refused=refused,
                    )
                )
            emit_run_metrics(
                pipeline="baseline",
                latency_ms=latency_ms,
                cost_usd=accounting.cost_usd,
                total_tokens=usage.total_tokens,
                groundedness=served_groundedness,
                fallback_count=len(fallback_events),
                refused=refused,
                settings=self._settings,
                sink=self._metrics_sink,
            )
            root.set_attributes(
                {
                    OUTPUT_VALUE: outbound.text,
                    "agentic.groundedness": round(served_groundedness, 4),
                    "agentic.refused": refused,
                    "agentic.cost_usd": round(accounting.cost_usd, 6),
                    LLM_TOKEN_COUNT_TOTAL: usage.total_tokens,
                }
            )
            return BaselineResult(
                question=question,
                answer=outbound.text,
                sources=[doc.doc_id for doc in context],
                request_id=request_id,
                accounting=accounting,
                redactions=redactions,
                refused=refused,
                fallback_events=fallback_events,
            )
