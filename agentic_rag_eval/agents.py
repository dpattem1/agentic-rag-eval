"""A small explicit agent graph: retrieval -> answer -> verify.

The orchestration is implemented directly (nodes, a shared state object, and
a routing function) rather than through a framework, so the control flow is
fully visible and testable. It mirrors the LangGraph model: each node takes
the state, returns a partial update, and the router decides the next node —
including the loop back from verification to retrieval when the first pass
does not produce a grounded answer. (See ``docs/adr/0001`` for why.)

Nodes:
  * ``retrieve`` — the retrieval agent. Searches via the tool layer (TF-IDF
    with a keyword-overlap fallback for weak matches, ADR 0004); if the
    best match is weak, it expands the query with the top document's title
    terms and searches again (a simple form of query rewriting). As context
    is assembled, each document passes the context-assembly pipeline:
    length truncation at a sentence boundary, prompt-injection
    sanitisation (instruction-shaped sentences are stripped and recorded),
    and PII redaction — so hostile or personal source text never reaches
    the provider.
  * ``answer`` — the answer agent. Generates a draft answer from the
    retrieved context through the provider abstraction, recording a
    provider failover when the chain degrades.
  * ``verify`` — the verification step. Scores the draft's groundedness
    against the context, drops unsupported sentences (recording each one
    and why, for the audit trail), detects cross-document conflicts and
    retains both positions rather than silently choosing one, and routes
    back to ``retrieve`` once for a second attempt if nothing grounded
    survives. A configuration kill-switch can disable verification for
    incident response; every such run is logged loudly and audited.

After the graph ends, an **answerability gate** decides whether the
verified answer actually addresses the question (IDF-weighted term
coverage). A grounded answer to a *different* question is still a wrong
answer, so when coverage is too low — or no answer survived at all — the
run ends in the explicit insufficient-evidence refusal
:data:`INSUFFICIENT_EVIDENCE_ANSWER` instead of shipping an empty or
off-topic answer (ADR 0004).

Every run produces an :class:`AnswerResult` carrying the answer, its
sources, the verification detail, fallback events, token/cost/latency
accounting, and the correlation id — and, when an :class:`AuditTrail` is
configured, appends one audit record describing the whole decision path.
When metrics are enabled, one CloudWatch EMF line is emitted per run
(ADR 0005). When tracing is enabled, each node executes inside a span of
one OpenInference-style trace for the run — retrieve, generate, verify,
with drops, conflicts, and fallbacks recorded as span events (ADR 0007).
"""

from __future__ import annotations

import json
import time
from dataclasses import dataclass, field, replace

from .accounting import CostModel, RunAccounting, Usage, estimate_usage
from .audit import AuditRecord, AuditTrail, DroppedSentence
from .config import Settings, get_settings
from .corpus import Document
from .errors import InvalidInputError
from .logging_config import ensure_request_id, get_logger, question_fingerprint
from .metrics import (
    Conflict,
    answer_coverage,
    corpus_idf,
    detect_conflicts,
    groundedness,
    sentence_supported,
)
from .observability import MetricSink, emit_run_metrics
from .providers import Provider, default_provider
from .redaction import redact_text
from .sanitize import sanitize_text
from .text_utils import split_sentences, truncate_to_sentences
from .tools import ToolRegistry, build_fallback_registry
from .tracing import (
    INPUT_VALUE,
    KIND_CHAIN,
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

# The explicit refusal served when the evidence cannot support an answer.
# It contains refusal markers (see metrics.REFUSAL_PHRASES) so downstream
# consumers and the adversarial harness can recognise it mechanically.
INSUFFICIENT_EVIDENCE_ANSWER = (
    "I don't know — the retrieved documents do not contain enough "
    "information to answer this question."
)


@dataclass
class AgentState:
    """Shared state passed between graph nodes."""

    question: str
    context: list[Document] = field(default_factory=list)
    retrieved: list[dict[str, float | str]] = field(default_factory=list)
    draft_answer: str = ""
    answer: str = ""
    groundedness: float = 0.0
    attempts: int = 0
    served_by: str | None = None
    usage: Usage = field(default_factory=Usage)
    kept_sentences: list[str] = field(default_factory=list)
    dropped_sentences: list[DroppedSentence] = field(default_factory=list)
    redactions: dict[str, int] = field(default_factory=dict)
    sanitized_sentences: list[str] = field(default_factory=list)
    conflicts: list[Conflict] = field(default_factory=list)
    fallback_events: list[str] = field(default_factory=list)
    trace: list[str] = field(default_factory=list)


@dataclass
class AnswerResult:
    """The outcome of running the agent graph for one question."""

    question: str
    answer: str
    sources: list[str]
    groundedness: float
    attempts: int
    served_by: str | None
    trace: list[str]
    request_id: str
    accounting: RunAccounting
    dropped_sentences: list[DroppedSentence] = field(default_factory=list)
    redactions: dict[str, int] = field(default_factory=dict)
    refused: bool = False
    fallback_events: list[str] = field(default_factory=list)
    conflicts: list[Conflict] = field(default_factory=list)

    @property
    def degraded(self) -> bool:
        """True when any fallback fired during the run."""
        return bool(self.fallback_events)


def _merge_counts(into: dict[str, int], extra: dict[str, int]) -> None:
    for key, value in extra.items():
        into[key] = into.get(key, 0) + value


def _unique(events: list[str]) -> list[str]:
    """Order-preserving de-duplication (a fallback may fire per attempt)."""
    return list(dict.fromkeys(events))


class AgentGraph:
    """Runs the retrieve -> answer -> verify graph to a grounded answer."""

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
        documents = self._registry.documents()
        self._idf = corpus_idf(documents)
        self._n_docs = max(len(documents), 1)

    # -- nodes ------------------------------------------------------------

    def _retrieve(self, state: AgentState) -> None:
        query = state.question
        hits = self._registry.call("search_documents", query=query, k=3)
        degraded = self._note_engine(hits, state)
        if hits and hits[0]["score"] < self._settings.weak_match_score:
            # Weak first pass: expand the query with the best title's terms.
            query = f"{query} {hits[0]['title']}"
            hits = self._registry.call("search_documents", query=query, k=3)
            degraded = self._note_engine(hits, state) or degraded
            state.trace.append(f"retrieve: weak match, expanded query -> {len(hits)} docs")
        else:
            state.trace.append(f"retrieve: {len(hits)} docs")
        if degraded:
            state.trace.append("retrieve: TF-IDF weak — keyword fallback served (degraded)")
        state.retrieved = [{"doc_id": hit["doc_id"], "score": hit["score"]} for hit in hits]
        docs: list[Document] = []
        seen: set[str] = set()
        for hit in hits:
            if hit["score"] > 0 and hit["doc_id"] not in seen:
                seen.add(hit["doc_id"])
                docs.append(self._registry.document(hit["doc_id"]))
        if not docs and hits:  # keep at least the best hit as context
            docs = [self._registry.document(hits[0]["doc_id"])]
        # Context assembly: truncate -> sanitise -> redact, per document.
        state.context = [self._prepare_document(doc, state) for doc in docs]

    @staticmethod
    def _note_engine(hits: list[dict[str, float | str]], state: AgentState) -> bool:
        """Record a retrieval-fallback event when the keyword engine served."""
        if any(hit.get("engine") == "keyword" for hit in hits):
            state.fallback_events.append("retrieval_keyword_fallback")
            return True
        return False

    def _prepare_document(self, doc: Document, state: AgentState) -> Document:
        """Run one document through the context-assembly pipeline.

        Order matters: truncation bounds the length first; sanitisation
        removes instruction-shaped sentences (prompt-injection defence)
        before the provider can see them; redaction scrubs PII from what
        survives, so source-document PII never reaches the provider, a log
        line, or an answer.
        """
        text = truncate_to_sentences(doc.text, self._settings.max_doc_chars)
        sanitized = sanitize_text(text)
        if sanitized.removed_sentences:
            state.sanitized_sentences.extend(sanitized.removed_sentences)
            state.trace.append(
                f"retrieve: stripped {len(sanitized.removed_sentences)} "
                f"instruction-shaped sentence(s) from {doc.doc_id}"
            )
        result = redact_text(sanitized.text)
        _merge_counts(state.redactions, result.counts)
        if sanitized.removed_sentences or result.total or text != doc.text:
            return replace(doc, text=result.text)
        return doc

    def _answer(self, state: AgentState) -> None:
        failovers_before = getattr(self._provider, "failover_count", 0)
        state.draft_answer = self._provider.generate(state.question, state.context)
        if getattr(self._provider, "failover_count", 0) > failovers_before:
            state.fallback_events.append("provider_failover")
            state.trace.append("answer: primary provider failed — failover served the draft")
        served = getattr(self._provider, "last_served_by", None)
        state.served_by = served or getattr(self._provider, "name", None)
        usage = getattr(self._provider, "last_usage", None)
        if usage is None:
            usage = estimate_usage(state.question, state.draft_answer)
        state.usage = state.usage + usage
        state.trace.append(f"answer: draft from {state.served_by}")

    def _verify(self, state: AgentState) -> None:
        sentences = split_sentences(state.draft_answer)
        if not self._settings.verification_enabled:
            # Kill-switch (ADR 0004): the draft passes through unverified.
            # This is an incident-response action, so it is logged loudly,
            # traced, and recorded as a fallback event on the audit record.
            logger.warning(
                "verification DISABLED by configuration — draft served unverified",
                extra={"event": "verification_disabled"},
            )
            state.fallback_events.append("verification_disabled")
            state.kept_sentences = sentences
            state.dropped_sentences = []
            state.answer = state.draft_answer
            state.groundedness = groundedness(state.answer, state.context)
            state.trace.append("verify: DISABLED by configuration — draft passed through")
            return
        kept: list[str] = []
        dropped: list[DroppedSentence] = []
        for sentence in sentences:
            if sentence_supported(sentence, state.context):
                kept.append(sentence)
            else:
                dropped.append(
                    DroppedSentence(
                        sentence=sentence,
                        reason="no supporting sentence in the retrieved context",
                    )
                )
        state.dropped_sentences = dropped
        # Conflict handling: when the retrieved documents contradict each
        # other on a figure, both positions are retained and flagged —
        # silently keeping whichever the draft happened to quote would be
        # a coin flip presented as fact.
        state.conflicts = detect_conflicts(state.context)
        for conflict in state.conflicts:
            for sentence in (conflict.sentence_a, conflict.sentence_b):
                if sentence not in kept:
                    kept.append(sentence)
            state.trace.append(
                f"verify: conflict between {conflict.doc_id_a} and {conflict.doc_id_b} "
                "— both positions retained"
            )
        state.kept_sentences = kept
        state.answer = " ".join(kept)
        state.groundedness = groundedness(state.answer, state.context)
        state.trace.append(
            f"verify: kept {len(kept)} sentence(s), dropped {len(dropped)} unsupported"
        )

    # -- traced node wrappers (ADR 0007) ------------------------------------
    # Each wrapper runs its node inside a span and then annotates the span
    # from the state the node produced: what retrieval found, what the
    # provider used and spent, what verification kept and dropped — plus a
    # span event for every fallback / sanitisation / conflict the node
    # triggered. With tracing disabled the wrappers are transparent.

    def _traced_retrieve(self, state: AgentState) -> None:
        fallbacks_before = len(state.fallback_events)
        sanitized_before = len(state.sanitized_sentences)
        redactions_before = dict(state.redactions)
        with self._tracer.span("retrieve", kind=KIND_RETRIEVER) as span:
            self._retrieve(state)
            span.set_attribute(
                RETRIEVAL_DOCUMENTS,
                json.dumps(
                    [
                        {
                            "id": hit["doc_id"],
                            "score": round(float(hit["score"]), 4),
                        }
                        for hit in state.retrieved
                    ]
                ),
            )
            span.set_attribute("agentic.retrieved_count", len(state.retrieved))
            for event in state.fallback_events[fallbacks_before:]:
                span.add_event(event)
            new_sanitized = state.sanitized_sentences[sanitized_before:]
            if new_sanitized:
                span.add_event(
                    "sanitized_sentences",
                    {
                        "agentic.sanitized_count": len(new_sanitized),
                        "agentic.sanitized_sentences": json.dumps(new_sanitized),
                    },
                )
            redacted_here = sum(
                count - redactions_before.get(kind, 0) for kind, count in state.redactions.items()
            )
            if redacted_here > 0:
                span.add_event("pii_redacted", {"agentic.redaction_count": redacted_here})

    def _traced_answer(self, state: AgentState) -> None:
        usage_before = state.usage
        fallbacks_before = len(state.fallback_events)
        with self._tracer.span("generate", kind=KIND_LLM) as span:
            self._answer(state)
            span.set_attributes(
                {
                    LLM_MODEL_NAME: state.served_by or "unknown",
                    LLM_TOKEN_COUNT_PROMPT: (
                        state.usage.prompt_tokens - usage_before.prompt_tokens
                    ),
                    LLM_TOKEN_COUNT_COMPLETION: (
                        state.usage.completion_tokens - usage_before.completion_tokens
                    ),
                    LLM_TOKEN_COUNT_TOTAL: (state.usage.total_tokens - usage_before.total_tokens),
                    OUTPUT_VALUE: redact_text(state.draft_answer).text,
                }
            )
            for event in state.fallback_events[fallbacks_before:]:
                span.add_event(event)

    def _traced_verify(self, state: AgentState) -> None:
        with self._tracer.span("verify", kind=KIND_CHAIN) as span:
            self._verify(state)
            # _verify replaces (not extends) these lists per attempt, so
            # after the call they hold exactly this attempt's outcome.
            span.set_attributes(
                {
                    "agentic.groundedness": round(state.groundedness, 4),
                    "agentic.sentences_kept": len(state.kept_sentences),
                    "agentic.sentences_dropped": len(state.dropped_sentences),
                }
            )
            if not self._settings.verification_enabled:
                span.add_event("verification_disabled")
            for dropped in state.dropped_sentences:
                span.add_event(
                    "sentence_dropped",
                    {
                        "agentic.sentence": dropped.sentence,
                        "agentic.reason": dropped.reason,
                    },
                )
            for conflict in state.conflicts:
                span.add_event(
                    "conflict_detected",
                    {
                        "agentic.doc_id_a": conflict.doc_id_a,
                        "agentic.doc_id_b": conflict.doc_id_b,
                    },
                )

    # -- routing ------------------------------------------------------------

    def _route_after_verify(self, state: AgentState) -> str:
        if not state.answer and state.attempts < self._settings.max_attempts:
            return "retrieve"
        return "end"

    # -- entry point --------------------------------------------------------

    def run(self, question: str) -> AnswerResult:
        if not question or not question.strip():
            raise InvalidInputError("question must not be blank")
        request_id = ensure_request_id()
        started = time.perf_counter()
        state = AgentState(question=question)
        with self._tracer.run(
            pipeline="agentic",
            request_id=request_id,
            attributes={INPUT_VALUE: redact_text(question).text},
        ) as root:
            node = "retrieve"
            while node != "end":
                if node == "retrieve":
                    state.attempts += 1
                    self._traced_retrieve(state)
                    node = "answer"
                elif node == "answer":
                    self._traced_answer(state)
                    node = "verify"
                elif node == "verify":
                    self._traced_verify(state)
                    node = self._route_after_verify(state)

            # Redaction boundary (outbound): the final answer is scrubbed
            # before it is returned, logged, or audited — defence in depth
            # behind the inbound pass, in case a provider introduces
            # PII-shaped text itself.
            outbound = redact_text(state.answer)
            _merge_counts(state.redactions, outbound.counts)
            final_answer = outbound.text

            # Answerability gate (ADR 0004): an empty answer, or a verified
            # answer that does not actually address the question's
            # distinctive terms, becomes the explicit insufficient-evidence
            # refusal. The gate is part of verification — with the
            # kill-switch off, drafts pass ungated (except that an empty
            # answer is never served).
            refused = False
            if not final_answer:
                refused = True
            elif self._settings.verification_enabled:
                coverage = answer_coverage(question, final_answer, self._idf, self._n_docs)
                if coverage < self._settings.min_answer_coverage:
                    refused = True
                    state.trace.append(
                        f"gate: answer coverage {coverage:.2f} below "
                        f"{self._settings.min_answer_coverage:.2f} — refusing"
                    )
            if refused:
                final_answer = INSUFFICIENT_EVIDENCE_ANSWER
                state.fallback_events.append("insufficient_evidence_refusal")
                state.trace.append("gate: insufficient evidence — explicit refusal served")

            fallback_events = _unique(state.fallback_events)
            latency_ms = (time.perf_counter() - started) * 1000
            accounting = RunAccounting(
                usage=state.usage,
                latency_ms=latency_ms,
                cost_usd=self._cost_model.cost_usd(state.usage),
            )
            fingerprint, q_length = question_fingerprint(question)
            logger.info(
                "agentic run completed",
                extra={
                    "event": "run_completed",
                    "pipeline": "agentic",
                    "attempt": state.attempts,
                    "served_by": state.served_by,
                    "groundedness": round(state.groundedness, 4),
                    "latency_ms": round(latency_ms, 2),
                    "cost_usd": round(accounting.cost_usd, 6),
                    "prompt_tokens": state.usage.prompt_tokens,
                    "completion_tokens": state.usage.completion_tokens,
                    "dropped_sentences": len(state.dropped_sentences),
                    "question_hash": fingerprint,
                    "question_length": q_length,
                },
            )
            if self._audit is not None:
                self._audit.record(
                    AuditRecord(
                        request_id=request_id,
                        pipeline="agentic",
                        question_redacted=redact_text(question).text,
                        retrieved=state.retrieved,
                        kept_sentences=state.kept_sentences,
                        dropped_sentences=state.dropped_sentences,
                        answer_redacted=final_answer,
                        groundedness=state.groundedness,
                        attempts=state.attempts,
                        served_by=state.served_by,
                        redactions=dict(state.redactions),
                        accounting=accounting.to_dict(),
                        fallbacks=fallback_events,
                        sanitized_sentences=list(state.sanitized_sentences),
                        conflicts=[conflict.to_dict() for conflict in state.conflicts],
                        refused=refused,
                    )
                )
            emit_run_metrics(
                pipeline="agentic",
                latency_ms=latency_ms,
                cost_usd=accounting.cost_usd,
                total_tokens=state.usage.total_tokens,
                groundedness=state.groundedness,
                fallback_count=len(fallback_events),
                refused=refused,
                settings=self._settings,
                sink=self._metrics_sink,
            )
            root.set_attributes(
                {
                    OUTPUT_VALUE: final_answer,
                    "agentic.groundedness": round(state.groundedness, 4),
                    "agentic.refused": refused,
                    "agentic.attempts": state.attempts,
                    "agentic.cost_usd": round(accounting.cost_usd, 6),
                    "agentic.fallback_events": json.dumps(fallback_events),
                    LLM_TOKEN_COUNT_TOTAL: state.usage.total_tokens,
                }
            )
            if refused:
                root.add_event("insufficient_evidence_refusal")
            return AnswerResult(
                question=question,
                answer=final_answer,
                sources=[doc.doc_id for doc in state.context],
                groundedness=state.groundedness,
                attempts=state.attempts,
                served_by=state.served_by,
                trace=state.trace,
                request_id=request_id,
                accounting=accounting,
                dropped_sentences=state.dropped_sentences,
                redactions=dict(state.redactions),
                refused=refused,
                fallback_events=fallback_events,
                conflicts=list(state.conflicts),
            )
