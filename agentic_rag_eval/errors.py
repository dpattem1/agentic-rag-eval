"""Application exception hierarchy.

Every error the system raises deliberately is a subclass of
:class:`AgenticRagError`, so the API boundary can map failures to HTTP
statuses by type instead of string-matching messages, and callers can catch
one base class without swallowing genuine bugs (``TypeError``, ``KeyError``
from unrelated code, ...).

Mapping used by the API layer:

============================  ======  =======================================
Exception                     HTTP    Meaning
============================  ======  =======================================
``ValidationError`` (pydantic)  422   Malformed or out-of-range request input
``UnknownDocumentError``        404   A document id that is not in the corpus
``ProviderError``               502   The upstream model provider failed
``ToolError``                   500   A tool call failed inside the pipeline
``ConfigurationError``          500   The service is misconfigured
============================  ======  =======================================
"""

from __future__ import annotations


class AgenticRagError(Exception):
    """Base class for every deliberate error raised by this package."""


class ConfigurationError(AgenticRagError):
    """Raised when configuration is missing or invalid at startup."""


class InvalidInputError(AgenticRagError, ValueError):
    """Raised when caller input fails validation at the pipeline layer.

    The API layer rejects bad input earlier (pydantic -> HTTP 422); this is
    the same check for direct library callers, so a blank question can never
    silently flow through the agent graph. Also subclasses
    :class:`ValueError` so ``except ValueError`` call sites keep working.
    """


class ProviderError(AgenticRagError):
    """Raised when a model provider cannot produce a completion."""


class RetrievalError(AgenticRagError):
    """Raised when retrieval cannot be performed at all."""


class UnknownDocumentError(AgenticRagError, KeyError):
    """Raised when a document id is not present in the corpus.

    Also subclasses :class:`KeyError` so existing mapping-style call sites
    (``except KeyError``) keep working.
    """


class ToolError(AgenticRagError, KeyError):
    """Raised when a tool call names an unknown tool or fails in dispatch.

    Also subclasses :class:`KeyError` for backward compatibility with the
    registry's original mapping-style contract.
    """
