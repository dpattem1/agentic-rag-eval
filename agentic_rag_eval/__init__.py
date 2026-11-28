"""agentic-rag-eval: a production-style agentic RAG system with an evaluation harness.

The package demonstrates a multi-agent retrieval workflow (retrieval agent,
answer agent, verification step) over a small synthetic corpus of
financial-services-style documents, fronted by an MCP-style tool layer and a
provider abstraction with dual-provider failover. Everything runs locally
with a deterministic mock provider — no API keys required.
"""

__version__ = "0.3.0"
