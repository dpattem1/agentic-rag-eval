"""Optional MCP server exposing the tool layer over the Model Context Protocol.

This module is only used when the ``mcp`` package is installed
(``pip install mcp``); the core project runs entirely without it. It exists to
show that the tool layer in ``tools.py`` maps one-to-one onto real MCP tools:
the same registry that the agent graph calls in-process is served here over
stdio for any MCP client.

Run with::

    python -m agentic_rag_eval.mcp_server
"""

from __future__ import annotations

from typing import Any, cast

from .tools import build_default_registry


def main() -> None:
    try:
        from mcp.server.fastmcp import FastMCP
    except ImportError as exc:  # pragma: no cover - optional dependency
        raise SystemExit(
            "The 'mcp' package is not installed. Install it with: pip install mcp"
        ) from exc

    registry = build_default_registry()
    server = FastMCP("agentic-rag-eval")

    @server.tool()
    def search_documents(query: str, k: int = 3) -> list[dict[str, Any]]:
        """Search the document corpus for passages relevant to a query."""
        result = registry.call("search_documents", query=query, k=k)
        return cast("list[dict[str, Any]]", result)

    @server.tool()
    def fetch_document(doc_id: str) -> dict[str, Any]:
        """Fetch the full text of one document by its id."""
        result = registry.call("fetch_document", doc_id=doc_id)
        return cast("dict[str, Any]", result)

    @server.tool()
    def list_documents() -> list[dict[str, Any]]:
        """List every document in the corpus with its id and title."""
        result = registry.call("list_documents")
        return cast("list[dict[str, Any]]", result)

    server.run()


if __name__ == "__main__":
    main()
