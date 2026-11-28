"""MCP-style tool layer.

Agents never touch the corpus or the retriever directly — they call tools.
Each tool is a small object with a ``name``, a ``description``, a JSON-schema
for its input (the same shape an MCP tool definition uses), and a ``call``
method. :class:`ToolRegistry` dispatches calls by name, so the same tools can
be exposed over a real MCP server (see ``mcp_server.py``) or used in-process
by the agent graph without changes.

The registry also carries the document collection its search engine
indexes, exposed via :meth:`ToolRegistry.document` and
:meth:`ToolRegistry.documents`. Pipelines fetch document text through the
registry — never through a global — so a pipeline built over an extended
corpus (the adversarial evaluation does exactly this) reads the documents
it actually searched.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any

from .config import Settings
from .corpus import DOCUMENTS, Document
from .errors import ToolError, UnknownDocumentError
from .redaction import redact_text
from .retrieval import (
    FallbackRetriever,
    KeywordOverlapRetriever,
    Retriever,
    SearchEngine,
)


@dataclass
class Tool:
    """A named, schema-described callable — the unit of the tool layer."""

    name: str
    description: str
    input_schema: dict[str, Any]
    handler: Callable[..., Any] = field(repr=False)

    def call(self, **kwargs: Any) -> Any:
        return self.handler(**kwargs)

    def definition(self) -> dict[str, Any]:
        """Return the MCP-style tool definition for this tool."""
        return {
            "name": self.name,
            "description": self.description,
            "inputSchema": self.input_schema,
        }


class ToolRegistry:
    """Holds the tools available to agents and dispatches calls by name."""

    def __init__(self, tools: list[Tool], documents: list[Document] | None = None) -> None:
        self._tools = {tool.name: tool for tool in tools}
        docs = documents if documents is not None else DOCUMENTS
        self._documents = {doc.doc_id: doc for doc in docs}

    def call(self, name: str, **kwargs: Any) -> Any:
        if name not in self._tools:
            raise ToolError(f"unknown tool: {name}")
        return self._tools[name].call(**kwargs)

    def definitions(self) -> list[dict[str, Any]]:
        return [tool.definition() for tool in self._tools.values()]

    def names(self) -> list[str]:
        return list(self._tools)

    def document(self, doc_id: str) -> Document:
        """Return one document from this registry's collection by id."""
        try:
            return self._documents[doc_id]
        except KeyError:
            raise UnknownDocumentError(f"unknown document id: {doc_id}") from None

    def documents(self) -> list[Document]:
        """Return every document in this registry's collection."""
        return list(self._documents.values())


def build_default_registry(retriever: SearchEngine | None = None) -> ToolRegistry:
    """Create the standard tool set: search, fetch, and list documents."""
    engine: SearchEngine = retriever or Retriever()
    documents = engine.documents()
    by_id = {doc.doc_id: doc for doc in documents}

    def search_documents(query: str, k: int = 3) -> list[dict[str, Any]]:
        return [
            {
                "doc_id": result.document.doc_id,
                "title": result.document.title,
                "score": round(result.score, 4),
                "engine": result.engine,
            }
            for result in engine.search(query, k=k)
        ]

    def fetch_document(doc_id: str) -> dict[str, Any]:
        try:
            doc: Document = by_id[doc_id]
        except KeyError:
            raise UnknownDocumentError(f"unknown document id: {doc_id}") from None
        # Document text crosses the tool boundary here, so it passes the
        # redaction layer: a source document must never hand raw PII to a
        # model or an external MCP client.
        return {"doc_id": doc.doc_id, "title": doc.title, "text": redact_text(doc.text).text}

    def list_documents() -> list[dict[str, str]]:
        return [{"doc_id": doc.doc_id, "title": doc.title} for doc in documents]

    return ToolRegistry(
        [
            Tool(
                name="search_documents",
                description="Search the document corpus for passages relevant to a query.",
                input_schema={
                    "type": "object",
                    "properties": {
                        "query": {"type": "string"},
                        "k": {"type": "integer", "default": 3},
                    },
                    "required": ["query"],
                },
                handler=search_documents,
            ),
            Tool(
                name="fetch_document",
                description="Fetch the full text of one document by its id.",
                input_schema={
                    "type": "object",
                    "properties": {"doc_id": {"type": "string"}},
                    "required": ["doc_id"],
                },
                handler=fetch_document,
            ),
            Tool(
                name="list_documents",
                description="List every document in the corpus with its id and title.",
                input_schema={"type": "object", "properties": {}},
                handler=list_documents,
            ),
        ],
        documents=documents,
    )


def build_fallback_registry(settings: Settings) -> ToolRegistry:
    """The pipelines' default registry: TF-IDF with the keyword fallback.

    This is the registry the agent graph and the baseline run with when the
    caller does not supply one — retrieval degradation (ADR 0004) is part
    of the standard plumbing, configured by
    ``Settings.retrieval_fallback_threshold``.
    """
    engine = FallbackRetriever(
        Retriever(),
        KeywordOverlapRetriever(),
        threshold=settings.retrieval_fallback_threshold,
    )
    return build_default_registry(engine)
