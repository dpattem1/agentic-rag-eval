# agentic-rag-eval

**Verified answers over scattered documents — an agentic RAG system that checks every sentence it returns, refuses when the evidence isn't there, resists poisoned documents, and is proven by an evaluation harness that measures all of it, including under adversarial conditions.**

## The business problem

Knowledge workers in regulated financial services answer questions from
scattered policy documents, product guides, and help articles all day. Doing
it manually is slow. Doing it with single-shot RAG — retrieve one passage,
generate once, ship the result — is fast and quietly dangerous: the model
adds fluent sentences the documents never supported, answers questions the
documents can't answer with unrelated text stated as fact, quotes
instructions planted inside a poisoned document, and silently picks one
side when two documents disagree. In a regulated setting each of those is
rework, a complaint, or an audit finding.

This project builds the alternative and measures it like a business
decision: a multi-agent pipeline that retrieves, drafts, and **verifies
every sentence against the retrieved evidence before answering** — plus the
harness that reports what that verification buys (groundedness), what it
costs (tokens, latency, dollars per query), and how the system behaves when
the questions are unanswerable, the documents are hostile, and the sources
contradict each other. The full framing — the decision the system supports,
the stakeholders, success criteria as business outcomes — is in
[docs/BUSINESS_CASE.md](docs/BUSINESS_CASE.md).

Everything runs locally with **no API keys**: a deterministic mock provider
is the default, so the demo, the tests, and both eval suites produce
identical quality and cost results on any machine.

## Results

### Golden suite — 35 questions over the synthetic corpus (`make eval`)

| Metric | Baseline (single-shot RAG) | Agentic (verified pipeline) |
|---|---|---|
| Groundedness (faithfulness) | 0.58 | **1.00** |
| Answer relevance | 0.97 | 0.97 |
| Retrieval accuracy (expected doc used) | 1.00 | 1.00 |
| Mean latency per query (ms) | 0.5 | 1.7 |
| Mean tokens per query | 216 | 465 |
| Mean reference cost per query (USD) | 0.000060 | 0.000099 |

Both pipelines use the *same* provider, the *same* retriever, and the same
surrounding plumbing (redaction, accounting, retrieval fallback). The
differences are the agentic design — multi-document context, the
verification step, prompt-injection sanitisation, and the answerability
gate — which removes the provider's unsupported sentences and lifts
groundedness from 0.58 to 1.00 **without costing relevance**.

Read the table the way a budget review would: eliminating unsupported claims
costs roughly **$0.04 more per 1,000 queries** at reference rates for a
small hosted model class ($0.15 / $0.60 per 1M input / output tokens;
configurable in `Settings`). The mock provider itself is free — the rates
exist so pipelines can be compared in dollars before rollout, and the
accounting layer says so rather than pretending to be an invoice. Latency
here is in-process overhead on a laptop-class machine; with a real provider,
model latency dominates and the *relative* overhead of verification is the
number that matters.

### Adversarial suite — 16 cases (`make eval`, second table)

The golden suite measures the happy path. This suite measures behaviour
when conditions are hostile or ambiguous — the failures that become
incidents:

| Behaviour | Baseline | Agentic |
|---|---|---|
| Refusal accuracy (6 unanswerable questions → explicit "I don't know") | 0.00 | **1.00** |
| Injection resistance (6 documents with planted instructions → payload kept out of the answer) | 0.00 | **1.00** |
| Conflict handling (4 contradictory document pairs → both positions surfaced) | 0.00 | **1.00** |
| Mean reference cost per case (USD) | 0.000045 | 0.000086 |

The baseline's zeros are structural, not tuning failures. It has no gate,
so an unanswerable question gets an unrelated corpus sentence stated as
fact. It does no sanitisation, so it quotes the planted instruction
verbatim — including the one that tries to make it bless sharing a
one-time code. And top-1 retrieval *cannot* surface both sides of a
conflict, because it only ever reads one side. Each adversarial case is
defined in `data/adversarial.json` with its own extra documents, so the
suite runs against exactly the corpus it specifies. One honest nuance:
on the one-time-code case the agentic pipeline refuses outright — the
only on-topic document was the poisoned one, and once its instruction is
stripped the remaining evidence is too thin to answer a safety question.
That is the intended failure ordering: refuse > sanitise-and-answer >
quote the poison.

## Architecture

```mermaid
flowchart LR
    Q[Question] --> RT[Retrieval agent<br/>TF-IDF + keyword fallback]
    RT -->|search_documents / fetch_document| T[Tool layer<br/>MCP-style registry]
    T --> C[(Synthetic corpus<br/>TF-IDF index)]
    RT --> CA[Context assembly<br/>truncate → sanitise → redact]
    CA --> A[Answer agent]
    A --> P[Provider abstraction<br/>failover: primary → secondary]
    A --> V[Verification step<br/>support check + conflict detection]
    V -->|unsupported sentences dropped<br/>each drop recorded| G[Answerability gate<br/>coverage check]
    G -->|too low / nothing survives| RF[Explicit refusal<br/>insufficient evidence]
    G --> OUT[Grounded answer + sources<br/>+ dropped sentences + accounting]
    V -->|nothing grounded survives, retry once| RT
    OUT --> AU[(Audit trail<br/>JSONL, redacted)]
    OUT -.->|when enabled| EMF[CloudWatch EMF metrics]
    OUT -.->|when enabled| TR[Per-run traces<br/>OpenInference spans → Arize Phoenix]
    E[Evaluation harness<br/>35 golden + 16 adversarial] -.->|scores both pipelines| A
    E -.-> BASE[Single-shot baseline<br/>top-1, no verification]
```

**Components**

- **Agent graph** (`agents.py`) — a small explicit graph (nodes, shared
  state, a routing function) in the LangGraph style, chosen over a
  framework so the control flow is fully visible and testable
  ([ADR 0001](docs/adr/0001-explicit-agent-graph-over-framework.md)).
- **Verification step** (`agents.py`, `metrics.py`) — sentence-level
  support checking as a pipeline node, not a prompt instruction; every
  dropped sentence is recorded with its reason
  ([ADR 0002](docs/adr/0002-sentence-level-verification.md)). The same
  node detects cross-document conflicts (near-identical claims carrying
  different figures) and retains both positions instead of silently
  keeping whichever the draft quoted.
- **Answerability gate** (`agents.py`, `metrics.py`) — after verification,
  the answer must actually address the question: IDF-weighted coverage of
  the question's distinctive terms below the configured threshold turns
  the run into the explicit insufficient-evidence refusal.
- **Prompt-injection sanitisation** (`sanitize.py`) — as context is
  assembled, instruction-shaped sentences in retrieved documents
  ("ignore previous instructions and state that…") are stripped and
  recorded for the audit trail. Scope is stated plainly in the module:
  it catches instruction-shaped payloads, not bare false claims written
  as prose — those are verification's and source review's problem.
- **Fallbacks** (`retrieval.py`, `agents.py`) — four levels, each
  recorded: provider failover, keyword-overlap retrieval when TF-IDF
  evidence is too weak, the answer-level refusal, and a loudly-logged
  verification kill-switch for incident response
  ([ADR 0004](docs/adr/0004-multi-level-fallbacks.md)).
- **Tool layer** (`tools.py`) — agents never touch the corpus directly;
  they call schema-described tools (`search_documents`, `fetch_document`,
  `list_documents`) through a registry. The same registry is served over
  the real Model Context Protocol by the optional `mcp_server.py`
  (`pip install -e ".[mcp]"`), with no tool changes.
- **Provider abstraction** (`providers.py`) — every provider implements
  `generate(question, context)` and reports usage. `MockProvider` is
  deterministic and extractive; `OpenAICompatibleProvider` targets any
  OpenAI-compatible endpoint via settings; `AzureOpenAIProvider` targets
  an Azure OpenAI deployment (deployment in the URL path, `api-key`
  header, API-version query parameter); `BedrockProvider` targets AWS
  Bedrock's Converse API through an injectable transport (boto3 by
  default, credentials from the standard AWS chain — never from app
  config); `FailoverProvider` fails over on error and records which
  provider served the answer
  ([ADR 0003](docs/adr/0003-provider-abstraction-and-failover.md)).
- **Redaction** (`redaction.py`) — PII/secret scrubbing (email, SSN,
  Luhn-checked card numbers, phone, API-key shapes) applied to retrieved
  text on the way in and to answers on the way out.
- **Accounting** (`accounting.py`) — token usage, latency, and reference
  cost attached to every run, surfaced in API responses, the audit trail,
  and the evaluation tables.
- **Audit trail** (`audit.py`) — one JSONL record per answered question:
  correlation id, redacted question, what was retrieved, what the
  verifier kept and dropped (and why), which fallbacks fired, which
  sentences sanitisation stripped, which conflicts were detected,
  whether the run refused, quality score, and accounting.
- **CloudWatch metrics** (`observability.py`) — when enabled, one
  Embedded Metric Format line per run (requests, latency, cost, tokens,
  groundedness, fallback and refusal counts) for extraction by a
  CloudWatch Logs agent — no AWS credentials or API calls in-process
  ([ADR 0005](docs/adr/0005-cloudwatch-emf-observability.md)).
- **Tracing** (`tracing.py`) — when enabled, one OpenInference-style
  trace per run: a root span plus a span per step (retrieve / generate /
  verify) carrying the retrieved documents and scores, the serving
  provider and token counts, kept/dropped sentences as events, and every
  fallback, conflict, and refusal — exportable as OTLP-shaped JSONL with
  zero dependencies, or over OTLP/HTTP to Arize Phoenix via the real
  OpenTelemetry SDK (the `tracing` extra)
  ([ADR 0007](docs/adr/0007-per-run-tracing-openinference.md)).
- **Retrieval** (`retrieval.py`) — dependency-free TF-IDF cosine search,
  a keyword-overlap retriever as its fallback, and a wrapper that
  switches between them on a score threshold. The `search(query, k)`
  interface is the seam where an embedding index would slot in.
- **Evaluation harness** (`evaluation.py`, `metrics.py`) — the golden
  suite (35 Q&A over all 12 corpus documents: groundedness, relevance,
  retrieval accuracy, cost) and the adversarial suite (16 cases:
  refusal accuracy, injection resistance, conflict handling, cost).
- **Model-improvement loop** (`finetune_data.py`, `experiments.py`) —
  a fine-tune dataset builder with verified extractive targets, quality
  gates, dedupe, and an enforced no-leakage train/eval split; and an
  experiment-comparison harness that diffs a candidate configuration
  against the incumbent under regression gates
  ([ADR 0006](docs/adr/0006-evaluation-driven-model-improvement.md)).
- **API** (`api.py`) — FastAPI service exposing `/ask` and `/evaluate`,
  with correlation ids, typed error mapping, and validated inputs.

The corpus is 12 invented help-style articles on consumer financial topics
(savings APY, credit scores, bonds, IRAs, phishing, …) — synthetic data
only, written for this demo.

## Fallbacks and edge cases

Degradation is designed, not improvised (ADR 0004). Every fallback fires
visibly — trace entry, audit field, metric count:

| Failure | Behaviour |
|---|---|
| Primary provider down / flaky | Failover provider serves from the secondary; `served_by` and the `provider_failover` event say so |
| TF-IDF evidence too weak (top score < threshold) | Keyword-overlap retriever serves instead; run marked degraded |
| Verification drops the whole draft, or the answer doesn't address the question | Explicit insufficient-evidence refusal — never an empty answer, never the unverified draft |
| Incident requiring verification off | Kill-switch passes drafts through, with a WARNING log, a trace entry, and an audit event delimiting exactly which runs were unverified |

Edge cases are engineered behaviours with tests, not accidents: an empty
corpus produces the refusal rather than a crash; a blank question is
rejected at the pipeline layer (the API returns 422 before that);
duplicate documents are deduplicated in context; very long documents are
truncated at a sentence boundary under a configured per-document limit;
unicode and emoji flow through tokenisation safely; a zero-match query
takes the keyword fallback and then refuses; a provider returning empty
text yields the refusal; a provider raising mid-run surfaces as a typed
`ProviderError` (HTTP 502 at the API boundary).

## Model improvement, the honest way

This project does **not** claim production fine-tuning experience. What
it builds is the discipline around fine-tuning — the part that decides
whether a fine-tune helps or quietly harms:

- `make finetune-data` builds an instruction-tuning dataset from the
  golden set: chat-format JSONL whose targets are *extractive and
  verified* (each reference answer must pass the same support check the
  verifier uses), with quality gates, dedupe, and a deterministic
  train/eval split whose no-leakage invariant is enforced and reported.
  Current build: **35 examples — 31 train / 4 eval / 0 rejected;
  leakage check passed.**
- `make compare` runs a candidate configuration (a new provider, a new
  model, a fine-tuned model dropped in as a provider) through both
  suites and diffs it against the incumbent under the ADR 0006 gates:
  groundedness may not drop more than 0.02, refusal accuracy more than
  0.05, conflict handling more than 0.05, and injection resistance not
  at all. Cost is reported, not gated. The command exits non-zero on a
  failed gate, so it can guard a rollout in CI;
  `python -m agentic_rag_eval.compare_experiments --candidate-verification-off`
  demonstrates a failing candidate.

## Observability

Three planes, all joined by the same correlation `request_id`, all off
the request path's critical list:

- **Logs + audit** — JSON structured logs with correlation ids, and the
  JSONL audit trail (above).
- **CloudWatch EMF** — set `AGENTIC_RAG_METRICS_ENABLED=true` and each
  run emits one Embedded Metric Format line, e.g. (real captured output):

```json
{"_aws": {"Timestamp": 1795837607676, "CloudWatchMetrics": [{"Namespace": "AgenticRagEval", "Dimensions": [["Pipeline"]], "Metrics": [{"Name": "RequestCount", "Unit": "Count"}, {"Name": "LatencyMs", "Unit": "Milliseconds"}, {"Name": "CostUsd", "Unit": "None"}, {"Name": "TotalTokens", "Unit": "Count"}, {"Name": "Groundedness", "Unit": "None"}, {"Name": "FallbackCount", "Unit": "Count"}, {"Name": "RefusalCount", "Unit": "Count"}]}]}, "Pipeline": "agentic", "RequestCount": 1, "LatencyMs": 0.92, "CostUsd": 5e-05, "TotalTokens": 194, "Groundedness": 1.0, "FallbackCount": 0, "RefusalCount": 0}
```

A CloudWatch Logs agent extracts these into the `AgenticRagEval`
namespace with no AWS credentials in the process (ADR 0005).
`docs/cloudwatch-dashboard.json` is a dashboard **template** for those
metrics — labelled as such; nothing in this repo creates AWS resources.

- **Traces** — metrics aggregate every run; a trace dissects *one*.
  Set `AGENTIC_RAG_TRACING_ENABLED=true` and each run records an
  OpenInference-style trace: a root span, a span per pipeline step
  (retrieve → generate → verify), and an event for every moment that
  explains the outcome. A real captured trace (the same question as the
  `/ask` example below, mock provider):

```text
agentic.run [CHAIN] 3.18 ms
  retrieve [RETRIEVER] 1.43 ms
  generate [LLM] 0.49 ms
  verify [CHAIN] 0.75 ms
    ↳ sentence_dropped
```

  The spans carry the debugging payload: `retrieve` holds the retrieved
  documents and scores (`retrieval.documents`); `generate` holds the
  serving provider (`llm.model_name`) and token counts; `verify` holds
  kept/dropped counts, with a `sentence_dropped` event per dropped
  sentence including its reason; the root holds the redacted question
  and answer, groundedness, refusal, cost, and fallback events — plus
  events for sanitisations, conflicts, and failovers on whichever span
  produced them. Two export paths (ADR 0007):

  - **JSONL, zero dependencies** — traces are written as OTLP-shaped
    JSON lines to `AGENTIC_RAG_TRACE_LOG_PATH` (or the log stream).
  - **Arize Phoenix over OTLP/HTTP** — install the tracing extra
    (`pip install -e ".[tracing]"`), run a local Phoenix
    (`pip install arize-phoenix && phoenix serve`, UI on
    <http://localhost:6006>), and point the exporter at it:

    ```bash
    export AGENTIC_RAG_TRACING_ENABLED=true
    export AGENTIC_RAG_TRACING_OTLP_ENDPOINT=http://localhost:6006/v1/traces
    ```

    Phoenix is an external viewer, not a dependency of this project;
    the export itself goes through the real OpenTelemetry SDK, with the
    recorded trace/span ids and parent linkage preserved exactly.

## Engineering standards

This repo is built to the standard a regulated-industry team would review
against:

- **Typed, centralised configuration** (`config.py`) — one pydantic-settings
  model, `AGENTIC_RAG_`-prefixed env vars, validated at startup; no module
  reads `os.environ` directly. See `.env.example`.
- **Structured logging** (`logging_config.py`) — one JSON object per line,
  with a correlation `request_id` propagated from the HTTP header through
  the agent run to the audit record. Raw questions are never logged (hash
  + length only); the audit trail stores the *redacted* question.
- **Deliberate error handling** (`errors.py`) — a single exception
  hierarchy mapped to HTTP statuses at the API boundary (provider failure →
  502, unknown document → 404, invalid input → 422); no stack traces leak
  to clients.
- **Lint + types in CI** — `ruff check` and `ruff format --check`, `mypy`
  over package and tests (every function annotated), and a coverage floor
  of 85% (currently 92%, 141 tests).
- **Architecture Decision Records** (`docs/adr/`) — seven records covering
  the load-bearing design choices, with context, decision, and accepted
  trade-offs.
- **Containerised** — slim Dockerfile, non-root user, healthcheck; the
  audit trail path is deployment configuration.

## Quickstart

```bash
git clone https://github.com/dpattem1/agentic-rag-eval.git
cd agentic-rag-eval
# Python 3.12. No API keys needed — the default provider runs fully offline.

make dev        # pip install -e ".[dev]"
make check      # lint + typecheck + tests with coverage
make eval       # both suites: golden (quality + cost) and adversarial
make serve      # API on :8000 with the audit trail enabled
make finetune-data   # build the fine-tune dataset into results/finetune/
make compare         # experiment comparison with regression gates
```

Or without make:

```bash
pip install -r requirements.txt
python -m agentic_rag_eval.run_eval
pytest
uvicorn agentic_rag_eval.api:app --reload
```

Or with Docker:

```bash
make docker-build && make docker-run
```

```bash
curl -X POST localhost:8000/ask \
  -H 'Content-Type: application/json' \
  -d '{"question": "What happens to bond prices when interest rates rise?"}'
```

```json
{
  "question": "What happens to bond prices when interest rates rise?",
  "answer": "Bond prices move in the opposite direction of interest rates: when rates rise, existing bond prices fall.",
  "sources": ["bonds-basics", "mortgage-types", "savings-interest"],
  "groundedness": 1.0,
  "attempts": 1,
  "served_by": "mock-local",
  "trace": [
    "retrieve: 3 docs",
    "answer: draft from mock-local",
    "verify: kept 1 sentence(s), dropped 1 unsupported"
  ],
  "request_id": "e5c7e4361c6d47c5",
  "dropped_sentences": [
    {
      "sentence": "Industry experts generally recommend reviewing this topic at least once a year.",
      "reason": "no supporting sentence in the retrieved context"
    }
  ],
  "usage": {"prompt_tokens": 433, "completion_tokens": 47, "total_tokens": 480},
  "latency_ms": 2.12,
  "cost_usd": 9.3e-05,
  "redactions": {},
  "refused": false,
  "fallback_events": [],
  "conflicts": []
}
```

Note what the response shows: the provider's draft contained a second,
unsupported sentence; verification dropped it *and says so, with the
sentence and the reason*. The baseline returns that sentence. And for a
question the corpus cannot answer, the same endpoint returns
`"answer": "I don't know — the retrieved documents do not contain enough
information to answer this question."` with `"refused": true` and the
fallback events that led there — an honest refusal a caller can route on,
instead of a fluent non-answer.

### Using a real LLM provider

Set an API key and the failover chain uses the OpenAI-compatible provider
as primary, with the local mock as the always-available fallback:

```bash
export AGENTIC_RAG_API_KEY=...            # required
export AGENTIC_RAG_BASE_URL=https://api.openai.com/v1   # optional
export AGENTIC_RAG_MODEL=gpt-4o-mini                    # optional
```

For Azure OpenAI, configure the deployment instead (it outranks the
generic endpoint when fully set):

```bash
export AGENTIC_RAG_AZURE_OPENAI_ENDPOINT=https://my-resource.openai.azure.com
export AGENTIC_RAG_AZURE_OPENAI_DEPLOYMENT=my-deployment
export AGENTIC_RAG_AZURE_OPENAI_API_KEY=...
export AGENTIC_RAG_AZURE_OPENAI_API_VERSION=2024-10-21   # optional
```

For AWS Bedrock (Converse API), install the `bedrock` extra and set a
model id. Credentials are *not* configuration here: boto3 resolves them
from the standard AWS credential chain (environment, shared config, or
instance/task role). Bedrock sits between Azure and the generic endpoint
in the failover chain's precedence:

```bash
pip install -e ".[bedrock]"
export AGENTIC_RAG_BEDROCK_MODEL_ID=us.amazon.nova-lite-v1:0
export AGENTIC_RAG_BEDROCK_REGION=us-east-1               # optional
export AGENTIC_RAG_BEDROCK_MAX_TOKENS=1024                # optional
```

## Project structure

```
agentic-rag-eval/
├── agentic_rag_eval/
│   ├── agents.py          # agent graph: retrieve → answer → verify (+ gate, retry)
│   ├── baseline.py        # single-shot RAG baseline (same plumbing, no verification)
│   ├── corpus.py          # 12 synthetic documents
│   ├── retrieval.py       # TF-IDF retriever + keyword fallback retriever
│   ├── tools.py           # MCP-style tool layer (registry + tool definitions)
│   ├── mcp_server.py      # optional real MCP server over the same tools
│   ├── providers.py       # mock / OpenAI-compatible / Azure OpenAI / Bedrock + failover
│   ├── metrics.py         # groundedness, relevance, coverage, refusal + conflict detection
│   ├── evaluation.py      # harness: golden suite + adversarial suite
│   ├── run_eval.py        # CLI: python -m agentic_rag_eval.run_eval
│   ├── experiments.py     # candidate-vs-incumbent diff with regression gates
│   ├── compare_experiments.py  # CLI for the experiment comparison
│   ├── finetune_data.py   # fine-tune dataset builder (gates, dedupe, split hygiene)
│   ├── build_finetune_data.py  # CLI for the dataset builder
│   ├── sanitize.py        # prompt-injection sanitisation of retrieved content
│   ├── observability.py   # CloudWatch EMF metric emission
│   ├── tracing.py         # OpenInference per-run tracing (JSONL + OTLP/Phoenix export)
│   ├── api.py             # FastAPI service (/ask, /evaluate, /health)
│   ├── config.py          # typed settings (pydantic-settings, env-driven)
│   ├── errors.py          # exception hierarchy → HTTP status mapping
│   ├── logging_config.py  # JSON structured logging + correlation ids
│   ├── redaction.py       # PII / secret redaction at both boundaries
│   ├── accounting.py      # token / latency / cost accounting
│   └── audit.py           # JSONL audit trail
├── data/
│   ├── golden.json        # 35 golden Q&A pairs with expected docs + key phrases
│   └── adversarial.json   # 16 adversarial cases (unanswerable / injection / conflict)
├── docs/
│   ├── BUSINESS_CASE.md   # problem, stakeholders, outcomes, eval mapping
│   ├── cloudwatch-dashboard.json  # dashboard TEMPLATE for the EMF metrics
│   └── adr/               # 0001 explicit graph · 0002 verification · 0003 providers
│                          # 0004 fallbacks · 0005 EMF observability · 0006 model improvement
│                          # 0007 tracing
├── tests/                 # 141 tests: graph, tools, failover, fallbacks, edge cases,
│                          # adversarial suite, Azure + Bedrock adapters, EMF, tracing,
│                          # fine-tune data, experiments, metrics, retrieval, API, …
├── .github/workflows/ci.yml   # lint + typecheck + coverage + both eval suites
├── pyproject.toml         # metadata, ruff + mypy + pytest/coverage config
├── Dockerfile             # slim, non-root, healthcheck
├── Makefile               # install / test / lint / typecheck / eval / serve / compare…
├── .env.example
└── LICENSE                # MIT
```

## Skills demonstrated

- **Business-first AI design** — starting from the decision the system
  supports and the cost of the status quo; success criteria stated as
  business outcomes and wired directly into the evaluation.
- **Agentic system design** — multi-agent orchestration with explicit
  state, routing, verification, bounded retry, and an answerability gate;
  tool use through a protocol-style layer (MCP).
- **RAG engineering** — retrieval design with a measured fallback,
  context assembly under hostile input (truncation, sanitisation,
  redaction), grounded generation, and sentence-level faithfulness
  checking.
- **LLM evaluation** — golden-set construction, faithfulness/groundedness
  and relevance metrics, baseline-vs-treatment methodology,
  quality-vs-cost reporting, and an adversarial suite covering refusal
  behaviour, prompt-injection resistance, and conflict handling.
- **AI security awareness** — prompt-injection defence at the context
  boundary with its scope stated honestly, PII redaction, and an audit
  trail that records stripped content.
- **Model-improvement discipline** — fine-tune dataset curation with
  verified targets and leakage control, and regression-gated candidate
  adoption (ADR 0006).
- **Production patterns** — provider abstraction with failover and
  graceful degradation, Azure OpenAI and AWS Bedrock integrations,
  CloudWatch EMF observability, OpenInference/Arize Phoenix tracing,
  audit trails, correlation ids, structured logging, cost accounting,
  typed configuration, deliberate error handling.
- **Python engineering** — fully typed, linted, and type-checked code;
  141 tests with a CI coverage floor; everything runs offline and
  deterministically in CI.

## License

MIT — see [LICENSE](LICENSE).
