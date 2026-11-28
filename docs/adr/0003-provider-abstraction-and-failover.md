# ADR 0003: Provider abstraction with dual-provider failover and graceful degradation

- **Status:** Accepted
- **Date:** 2026-11-27

## Context

The answering step depends on a language model, which in production means
depending on an external service's availability, latency, pricing, and
model roadmap. Two failure modes matter to the business: the provider is
down (answers stop), and the provider changes (answers change character or
price overnight). A hard-coded integration suffers both. Additionally, the
project must be runnable and testable by anyone with no API keys at all —
a portfolio artefact and a CI pipeline cannot depend on a paid external
service.

## Decision

All generation goes through a one-method `Provider` protocol
(`generate(question, context) -> str`, plus a `last_usage` report for the
accounting layer). Three implementations:

- a deterministic **mock provider** — the offline default, used by tests,
  CI, and the evaluation harness, so results are reproducible on any
  machine;
- an **OpenAI-compatible provider** — any endpoint speaking the
  chat-completions shape, configured purely through settings;
- a **failover provider** — wraps a primary and a secondary; on
  `ProviderError` it serves from the secondary and records which provider
  answered (`last_served_by`), so degradation is observable rather than
  silent.

The default chain puts the remote provider first when a key is configured
and the local mock behind it; with no key, the chain is mock → mock-backup.

## Consequences

**Positive**

- A provider outage degrades the service to offline answers instead of
  errors; the failover event is counted and surfaced in the API response.
- Swapping models or vendors is a configuration change, and the evaluation
  harness can A/B a new provider against the incumbent with identical
  scoring before rollout.
- Tests and CI are hermetic: the whole suite runs against the mock with
  deterministic outputs, and failover itself is unit-tested with a
  deliberately failing provider.

**Negative / accepted trade-offs**

- The mock's answers are extractive, not generative — it demonstrates the
  pipeline's control flow and failure modes (including simulated
  unsupported filler for the verifier to catch), not a real model's answer
  quality. The harness measures the *pipeline design*; model quality is
  measured by pointing the same harness at a real provider.
- Failover can mask a chronic primary outage if nobody watches
  `failover_count` / `served_by`; the fields exist precisely so monitoring
  can alert on them.

## Addendum (2026-11-28): Azure OpenAI provider

A fourth implementation, `AzureOpenAIProvider`, was added under this
ADR's decision. Azure's chat-completions payload is shape-compatible
with the OpenAI one, but its addressing is not: the deployment name is in
the URL path, the API version is a query parameter, authentication uses
an `api-key` header instead of a bearer token, and no `model` field is
sent. The adapter isolates exactly those differences behind the same
`Provider` protocol, so failover chains and the evaluation harness treat
it identically. In the default chain, a fully configured Azure
deployment outranks the generic OpenAI-compatible endpoint — an
explicitly provisioned enterprise deployment is a stronger signal of
intent than a bare API key.

## Addendum (2026-11-28): AWS Bedrock provider

A fifth implementation, `BedrockProvider`, talks to AWS Bedrock through
the Converse API — a genuinely different shape (`modelId`, content-block
messages, a `system` block list, `inferenceConfig`, `inputTokens` /
`outputTokens` usage fields), isolated behind the same protocol. Two
design points differ from the HTTP adapters and are deliberate:

- **Transport seam, not a hard SDK dependency.** The provider builds the
  Converse request dict and hands it to an injectable transport
  callable. The default transport calls boto3's `bedrock-runtime`
  client (the optional `bedrock` extra, imported lazily); tests inject
  a fake and verify request shape, response parsing, usage mapping, and
  error mapping with no AWS anything.
- **Credentials are not configuration.** Only the model id, region, and
  max tokens live in `Settings`. Credentials resolve through the
  standard AWS credential chain inside boto3 (environment, shared
  config, instance/task role) — the application never holds an AWS key
  in its own config, the same no-credentials-in-process stance as the
  EMF decision in ADR 0005.

Chain precedence is now: Azure (explicit enterprise deployment) →
Bedrock (explicitly configured model id) → OpenAI-compatible (bare API
key) → mock.
