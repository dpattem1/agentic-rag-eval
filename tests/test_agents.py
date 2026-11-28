"""End-to-end tests for the agent graph and the tool layer."""

from agentic_rag_eval.agents import AgentGraph
from agentic_rag_eval.tools import build_default_registry


def test_graph_returns_a_grounded_answer_with_sources() -> None:
    result = AgentGraph().run("What is credit utilization and how much is too much?")
    assert result.answer
    assert "credit-scores" in result.sources
    # Verification guarantees every sentence in the final answer is supported.
    assert result.groundedness == 1.0
    assert result.attempts >= 1
    assert any(step.startswith("verify:") for step in result.trace)


def test_graph_strips_the_providers_unsupported_boilerplate() -> None:
    result = AgentGraph().run(
        "How many months of essential living expenses should an emergency fund cover?"
    )
    assert "three to six months" in result.answer
    assert "best practice" not in result.answer
    assert "recommend reviewing" not in result.answer


def test_tool_registry_exposes_mcp_style_definitions() -> None:
    registry = build_default_registry()
    definitions = registry.definitions()
    names = {definition["name"] for definition in definitions}
    assert names == {"search_documents", "fetch_document", "list_documents"}
    for definition in definitions:
        assert "inputSchema" in definition
        assert definition["inputSchema"]["type"] == "object"


def test_tool_registry_search_and_fetch_round_trip() -> None:
    registry = build_default_registry()
    hits = registry.call("search_documents", query="what is an expense ratio", k=1)
    assert hits[0]["doc_id"] == "index-funds"
    doc = registry.call("fetch_document", doc_id=hits[0]["doc_id"])
    assert "expense ratio" in doc["text"].lower()
