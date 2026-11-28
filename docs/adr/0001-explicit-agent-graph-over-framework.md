# ADR 0001: Explicit agent graph over an orchestration framework

- **Status:** Accepted
- **Date:** 2026-11-27

## Context

The pipeline is a three-step workflow — retrieve, answer, verify — with one
conditional loop back to retrieval. Mature frameworks (LangGraph and peers)
exist for exactly this shape and would provide state management, routing,
and persistence out of the box. The workflow here is small, fixed, and —
critically — the artefact whose behaviour the evaluation harness must be
able to attribute: when groundedness moves, we need to know it was the
verification step, not a framework default.

## Decision

Implement the orchestration directly: node functions, a shared typed state
object, and an explicit routing function, mirroring the LangGraph model
(nodes return state updates; a router picks the next node) without depending
on it.

## Consequences

**Positive**

- The entire control flow is ~100 lines, readable in one sitting, and unit
  testable without framework fixtures or graph-compilation steps.
- No framework version churn, no transitive dependency weight, and nothing
  between the harness and the behaviour it measures.
- The seams are the same ones a framework would use (state, nodes, router),
  so migrating later is a mechanical exercise, not a redesign.

**Negative / accepted trade-offs**

- Features a framework provides free — checkpointing, streaming,
  human-in-the-loop interrupts — would be hand-built if ever needed. None
  are required for this workflow today.
- The pattern does not scale to dozens of nodes with complex branching; if
  the workflow grows past a handful of steps, this decision should be
  revisited and the framework adopted behind the same node functions.
