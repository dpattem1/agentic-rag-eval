"""FastAPI service exposing the agent graph and the evaluation harness.

Run locally with::

    uvicorn agentic_rag_eval.api:app --reload

Endpoints:
  * ``POST /ask``       — run the agentic pipeline for one question. The
    response carries the answer, its sources, the sentences verification
    dropped, and token/cost/latency accounting.
  * ``POST /evaluate``  — run the full evaluation (golden suite plus the
    adversarial suite) and return the baseline-vs-agentic comparison
    (quality, adversarial behaviour, *and* cost).
  * ``GET  /health``    — liveness check.

Cross-cutting behaviour, the way a production service is expected to have:

* every request gets a correlation id (honouring an inbound
  ``X-Request-ID``), echoed in the response header and attached to every
  log line and audit record for that request;
* deliberate application errors are mapped to HTTP statuses by type
  (provider failure -> 502, unknown document -> 404, ...) with a uniform
  error body — stack traces never leak to clients;
* auditing is deployment configuration: when ``AGENTIC_RAG_AUDIT_LOG_PATH``
  is set, every answered question appends one record to that JSONL trail.
"""

from __future__ import annotations

from collections.abc import Awaitable, Callable
from typing import Any

from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse
from pydantic import BaseModel, Field, field_validator

from .agents import AgentGraph
from .audit import AuditTrail
from .config import get_settings
from .errors import AgenticRagError, ProviderError, ToolError, UnknownDocumentError
from .evaluation import run_adversarial_evaluation, run_evaluation
from .logging_config import (
    configure_logging,
    get_logger,
    get_request_id,
    new_request_id,
    reset_request_id,
    set_request_id,
)

settings = get_settings()
configure_logging(settings.log_level)
logger = get_logger(__name__)

app = FastAPI(title="agentic-rag-eval", version="0.4.0")
_audit = AuditTrail(settings.audit_log_path) if settings.audit_log_path else None
_graph = AgentGraph(settings=settings, audit=_audit)


# -- correlation + error handling -------------------------------------------


@app.middleware("http")
async def request_id_middleware(
    request: Request, call_next: Callable[[Request], Awaitable[Any]]
) -> Any:
    """Bind a correlation id to the request context and echo it back."""
    request_id = request.headers.get("x-request-id") or new_request_id()
    token = set_request_id(request_id)
    try:
        response = await call_next(request)
    finally:
        reset_request_id(token)
    response.headers["X-Request-ID"] = request_id
    return response


def _error_response(status: int, code: str, message: str) -> JSONResponse:
    return JSONResponse(
        status_code=status,
        content={
            "error": {
                "code": code,
                "message": message,
                "request_id": get_request_id(),
            }
        },
    )


@app.exception_handler(ProviderError)
async def provider_error_handler(_: Request, exc: ProviderError) -> JSONResponse:
    logger.warning("provider failure", extra={"event": "provider_error"})
    return _error_response(502, "provider_unavailable", str(exc))


@app.exception_handler(UnknownDocumentError)
async def unknown_document_handler(_: Request, exc: UnknownDocumentError) -> JSONResponse:
    return _error_response(404, "unknown_document", str(exc))


@app.exception_handler(ToolError)
async def tool_error_handler(_: Request, exc: ToolError) -> JSONResponse:
    logger.warning("tool failure", extra={"event": "tool_error"})
    return _error_response(500, "tool_error", str(exc))


@app.exception_handler(AgenticRagError)
async def application_error_handler(_: Request, exc: AgenticRagError) -> JSONResponse:
    logger.exception("unhandled application error", extra={"event": "app_error"})
    return _error_response(500, "internal_error", str(exc))


# -- models -------------------------------------------------------------------


class AskRequest(BaseModel):
    question: str = Field(min_length=1, max_length=2000)

    @field_validator("question")
    @classmethod
    def _strip_and_reject_blank(cls, value: str) -> str:
        stripped = value.strip()
        if not stripped:
            raise ValueError("question must not be blank")
        return stripped


class UsageOut(BaseModel):
    prompt_tokens: int
    completion_tokens: int
    total_tokens: int


class DroppedSentenceOut(BaseModel):
    sentence: str
    reason: str


class ConflictOut(BaseModel):
    doc_id_a: str
    sentence_a: str
    doc_id_b: str
    sentence_b: str


class AskResponse(BaseModel):
    question: str
    answer: str
    sources: list[str]
    groundedness: float
    attempts: int
    served_by: str | None
    trace: list[str]
    request_id: str
    dropped_sentences: list[DroppedSentenceOut]
    usage: UsageOut
    latency_ms: float
    cost_usd: float
    redactions: dict[str, int]
    refused: bool
    fallback_events: list[str]
    conflicts: list[ConflictOut]


# -- endpoints ------------------------------------------------------------------


@app.get("/health")
def health() -> dict[str, str]:
    return {"status": "ok"}


@app.post("/ask", response_model=AskResponse)
def ask(request: AskRequest) -> AskResponse:
    result = _graph.run(request.question)
    return AskResponse(
        question=result.question,
        answer=result.answer,
        sources=result.sources,
        groundedness=result.groundedness,
        attempts=result.attempts,
        served_by=result.served_by,
        trace=result.trace,
        request_id=result.request_id,
        dropped_sentences=[
            DroppedSentenceOut(sentence=d.sentence, reason=d.reason)
            for d in result.dropped_sentences
        ],
        usage=UsageOut(
            prompt_tokens=result.accounting.usage.prompt_tokens,
            completion_tokens=result.accounting.usage.completion_tokens,
            total_tokens=result.accounting.usage.total_tokens,
        ),
        latency_ms=round(result.accounting.latency_ms, 2),
        cost_usd=round(result.accounting.cost_usd, 6),
        redactions=result.redactions,
        refused=result.refused,
        fallback_events=result.fallback_events,
        conflicts=[
            ConflictOut(
                doc_id_a=c.doc_id_a,
                sentence_a=c.sentence_a,
                doc_id_b=c.doc_id_b,
                sentence_b=c.sentence_b,
            )
            for c in result.conflicts
        ],
    )


@app.post("/evaluate")
def evaluate() -> dict[str, Any]:
    results = run_evaluation(agentic=_graph)
    results["adversarial"] = run_adversarial_evaluation()
    return results
