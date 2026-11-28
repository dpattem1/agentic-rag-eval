"""LLM provider abstraction with dual-provider failover.

Every provider implements one method: ``generate(question, context) -> str``
and reports the token usage of its most recent call on ``last_usage`` so the
accounting layer can price each run uniformly.

* :class:`MockProvider` — deterministic, extractive, needs no API keys. It is
  the default so the whole project runs offline. Like a real free-running
  LLM, it sometimes appends a plausible-sounding boilerplate sentence that
  the context does not support — which is exactly what the verification step
  in the agent graph exists to catch.
* :class:`OpenAICompatibleProvider` — talks to any OpenAI-compatible
  chat-completions endpoint, configured through :class:`Settings`
  (environment variables, never read directly here).
* :class:`AzureOpenAIProvider` — talks to an Azure OpenAI deployment. The
  request/response *shape* matches the OpenAI chat-completions API, but
  the addressing does not: the deployment name lives in the URL path, the
  API version is a query parameter, and the key travels in an ``api-key``
  header rather than a bearer token. It implements the same protocol, so
  it participates in failover chains unchanged.
* :class:`BedrockProvider` — talks to AWS Bedrock through the Converse
  API, whose request/response shape is its own (``modelId``, content
  blocks, ``inferenceConfig``). The actual call goes through an injectable
  transport seam; the default transport is boto3 (the optional ``bedrock``
  extra), resolving credentials from the standard AWS chain.
* :class:`FailoverProvider` — wraps a primary and a secondary provider and
  fails over transparently when the primary raises :class:`ProviderError`.
"""

from __future__ import annotations

import hashlib
import json
import math
import urllib.request
from collections import Counter
from collections.abc import Callable
from typing import Any, Protocol

from .accounting import Usage, estimate_usage
from .config import Settings, get_settings
from .corpus import DOCUMENTS, Document
from .errors import ProviderError
from .text_utils import content_tokens, split_sentences

__all__ = [
    "AzureOpenAIProvider",
    "BedrockProvider",
    "BedrockTransport",
    "FailoverProvider",
    "MockProvider",
    "OpenAICompatibleProvider",
    "Provider",
    "ProviderError",
    "default_provider",
]


def _corpus_idf() -> dict[str, float]:
    """Inverse document frequency over the demo corpus.

    Used to weight question terms when ranking candidate sentences: a rare
    term (``apy``) is a much stronger relevance signal than a common one
    (``account``).
    """
    doc_freq: Counter[str] = Counter()
    for doc in DOCUMENTS:
        for term in content_tokens(f"{doc.title} {doc.text}"):
            doc_freq[term] += 1
    n = max(len(DOCUMENTS), 1)
    return {term: math.log((n + 1) / (freq + 1)) + 1.0 for term, freq in doc_freq.items()}


class Provider(Protocol):
    """Structural interface every provider satisfies."""

    name: str

    @property
    def last_usage(self) -> Usage | None:
        """Token usage of the most recent call (read-only to callers)."""
        ...

    def generate(self, question: str, context: list[Document]) -> str:
        """Produce an answer to ``question`` grounded in ``context``."""
        ...


_BOILERPLATE = [
    "Industry experts generally recommend reviewing this topic at least once a year.",
    "This is widely considered a standard best practice for most households.",
    "Many advisors suggest discussing the details with a qualified professional first.",
]


def _prompt_text(question: str, context: list[Document]) -> str:
    """The text a provider is effectively 'charged' for reading."""
    return question + "\n\n" + "\n\n".join(f"{doc.title}: {doc.text}" for doc in context)


class MockProvider:
    """Deterministic extractive provider — the offline default.

    Answers are assembled from the sentences in the supplied context that
    best match the question. To simulate a real model's tendency to add
    unsupported filler, one boilerplate sentence (chosen deterministically
    from the question) is appended. The verification step in the agent graph
    removes it; the single-shot baseline does not.
    """

    def __init__(self, name: str = "mock-local", fail: bool = False) -> None:
        self.name = name
        self.last_usage: Usage | None = None
        self._fail = fail
        self._idf = _corpus_idf()

    def generate(self, question: str, context: list[Document]) -> str:
        if self._fail:
            raise ProviderError(f"{self.name} is unavailable (simulated outage)")
        if not context:
            answer = "I could not find relevant information in the provided documents."
            self.last_usage = estimate_usage(_prompt_text(question, context), answer)
            return answer
        question_terms = content_tokens(question)
        candidates: list[tuple[str, set[str]]] = []
        for doc in context:
            for sentence in split_sentences(doc.text):
                candidates.append((sentence, question_terms & content_tokens(sentence)))

        # Greedy coverage selection: repeatedly take the sentence that adds
        # the most not-yet-covered question terms (IDF-weighted). This keeps
        # a multi-document context from crowding out the one sentence that
        # answers the question's most distinctive term.
        selected: list[str] = []
        covered: set[str] = set()
        remaining = list(candidates)
        while len(selected) < 3 and remaining:

            def rank(
                item: tuple[str, set[str]], _covered: set[str] = covered
            ) -> tuple[float, float]:
                # ``covered`` is bound as a default argument on purpose: the
                # ranking must snapshot the coverage at this iteration, not
                # whatever it becomes later (ruff B023).
                new_terms = item[1] - _covered
                return (
                    sum(self._idf.get(term, 1.0) for term in new_terms),
                    sum(self._idf.get(term, 1.0) for term in item[1]),
                )

            best_item = max(remaining, key=rank)
            if rank(best_item)[0] <= 0 and selected:
                break
            selected.append(best_item[0])
            covered |= best_item[1]
            remaining.remove(best_item)
        best = selected or [split_sentences(context[0].text)[0]]
        digest = hashlib.sha256(question.encode("utf-8")).hexdigest()
        filler = _BOILERPLATE[int(digest, 16) % len(_BOILERPLATE)]
        answer = " ".join(best + [filler])
        self.last_usage = estimate_usage(_prompt_text(question, context), answer)
        return answer


class OpenAICompatibleProvider:
    """Provider backed by an OpenAI-compatible chat-completions API.

    Configuration comes from :class:`Settings` (``AGENTIC_RAG_API_KEY``,
    ``AGENTIC_RAG_BASE_URL``, ``AGENTIC_RAG_MODEL``). When the backend
    returns a ``usage`` block it is used verbatim; otherwise usage is
    estimated from the texts actually sent and received.
    """

    def __init__(self, settings: Settings | None = None, name: str = "openai-compatible") -> None:
        self.name = name
        self.last_usage: Usage | None = None
        self._settings = settings or get_settings()

    def generate(self, question: str, context: list[Document]) -> str:
        settings = self._settings
        if not settings.has_remote_provider or settings.api_key is None:
            raise ProviderError("AGENTIC_RAG_API_KEY is not set")
        context_text = "\n\n".join(f"{doc.title}: {doc.text}" for doc in context)
        payload = {
            "model": settings.model,
            "messages": [
                {
                    "role": "system",
                    "content": "Answer using only the provided context. Be concise.",
                },
                {"role": "user", "content": f"Context:\n{context_text}\n\nQuestion: {question}"},
            ],
            "temperature": 0,
        }
        request = urllib.request.Request(
            f"{settings.base_url.rstrip('/')}/chat/completions",
            data=json.dumps(payload).encode("utf-8"),
            headers={
                "Authorization": f"Bearer {settings.api_key.get_secret_value()}",
                "Content-Type": "application/json",
            },
            method="POST",
        )
        try:
            with urllib.request.urlopen(
                request, timeout=settings.provider_timeout_seconds
            ) as response:
                body = json.loads(response.read().decode("utf-8"))
            answer = str(body["choices"][0]["message"]["content"]).strip()
        except Exception as exc:  # network, HTTP, or malformed response
            raise ProviderError(f"{self.name} request failed: {exc}") from exc
        usage = body.get("usage") or {}
        if "prompt_tokens" in usage and "completion_tokens" in usage:
            self.last_usage = Usage(
                prompt_tokens=int(usage["prompt_tokens"]),
                completion_tokens=int(usage["completion_tokens"]),
            )
        else:
            self.last_usage = estimate_usage(_prompt_text(question, context), answer)
        return answer


class AzureOpenAIProvider:
    """Provider backed by an Azure OpenAI deployment.

    Configuration comes from :class:`Settings` (``AGENTIC_RAG_AZURE_OPENAI_*``:
    endpoint, deployment, API key, API version). The transport is the same
    ``urllib`` seam the OpenAI-compatible provider uses, so tests exercise
    the full request construction — URL, headers, payload — with a fake
    transport and no network. When the backend returns a ``usage`` block
    it is used verbatim; otherwise usage is estimated.
    """

    def __init__(self, settings: Settings | None = None, name: str = "azure-openai") -> None:
        self.name = name
        self.last_usage: Usage | None = None
        self._settings = settings or get_settings()

    def _url(self) -> str:
        settings = self._settings
        endpoint = (settings.azure_openai_endpoint or "").rstrip("/")
        deployment = settings.azure_openai_deployment or ""
        return (
            f"{endpoint}/openai/deployments/{deployment}/chat/completions"
            f"?api-version={settings.azure_openai_api_version}"
        )

    def generate(self, question: str, context: list[Document]) -> str:
        settings = self._settings
        if not settings.has_azure_provider or settings.azure_openai_api_key is None:
            raise ProviderError(
                "Azure OpenAI is not configured (endpoint, deployment, and API key required)"
            )
        context_text = "\n\n".join(f"{doc.title}: {doc.text}" for doc in context)
        payload = {
            # No "model" field: on Azure the deployment in the URL selects
            # the model.
            "messages": [
                {
                    "role": "system",
                    "content": "Answer using only the provided context. Be concise.",
                },
                {"role": "user", "content": f"Context:\n{context_text}\n\nQuestion: {question}"},
            ],
            "temperature": 0,
        }
        request = urllib.request.Request(
            self._url(),
            data=json.dumps(payload).encode("utf-8"),
            headers={
                "api-key": settings.azure_openai_api_key.get_secret_value(),
                "Content-Type": "application/json",
            },
            method="POST",
        )
        try:
            with urllib.request.urlopen(
                request, timeout=settings.provider_timeout_seconds
            ) as response:
                body = json.loads(response.read().decode("utf-8"))
            answer = str(body["choices"][0]["message"]["content"]).strip()
        except Exception as exc:  # network, HTTP, or malformed response
            raise ProviderError(f"{self.name} request failed: {exc}") from exc
        usage = body.get("usage") or {}
        if "prompt_tokens" in usage and "completion_tokens" in usage:
            self.last_usage = Usage(
                prompt_tokens=int(usage["prompt_tokens"]),
                completion_tokens=int(usage["completion_tokens"]),
            )
        else:
            self.last_usage = estimate_usage(_prompt_text(question, context), answer)
        return answer


# A Bedrock transport takes the Converse request dict (exactly the kwargs
# of boto3's ``bedrock-runtime.converse``) and returns the parsed Converse
# response dict. Tests inject a fake; production uses boto3.
BedrockTransport = Callable[[dict[str, Any]], dict[str, Any]]

_BEDROCK_SYSTEM_PROMPT = "Answer using only the provided context. Be concise."


class BedrockProvider:
    """Provider backed by AWS Bedrock (Converse API).

    Configuration comes from :class:`Settings` (``AGENTIC_RAG_BEDROCK_*``:
    model id, region, max tokens). Credentials are never read here — the
    default boto3 transport resolves them from the standard AWS credential
    chain. boto3 is an optional extra (``pip install .[bedrock]``) imported
    lazily on first use; tests inject a fake ``transport`` and exercise the
    full request construction and response parsing with no AWS anything.
    """

    def __init__(
        self,
        settings: Settings | None = None,
        transport: BedrockTransport | None = None,
        name: str = "aws-bedrock",
    ) -> None:
        self.name = name
        self.last_usage: Usage | None = None
        self._settings = settings or get_settings()
        self._transport = transport

    def _default_transport(self) -> BedrockTransport:
        """Build the boto3 transport on first use (memoised by the caller)."""
        try:
            import boto3
        except ImportError as exc:
            raise ProviderError(
                "boto3 is not installed — install the 'bedrock' extra "
                "(pip install 'agentic-rag-eval[bedrock]') or inject a transport"
            ) from exc
        client = boto3.client("bedrock-runtime", region_name=self._settings.bedrock_region)

        def call(request: dict[str, Any]) -> dict[str, Any]:
            response: dict[str, Any] = client.converse(**request)
            return response

        return call

    def build_request(self, question: str, context: list[Document]) -> dict[str, Any]:
        """Assemble the Converse request for one question (exposed for tests)."""
        settings = self._settings
        context_text = "\n\n".join(f"{doc.title}: {doc.text}" for doc in context)
        return {
            "modelId": settings.bedrock_model_id,
            "messages": [
                {
                    "role": "user",
                    "content": [{"text": f"Context:\n{context_text}\n\nQuestion: {question}"}],
                }
            ],
            "system": [{"text": _BEDROCK_SYSTEM_PROMPT}],
            "inferenceConfig": {
                "temperature": 0,
                "maxTokens": settings.bedrock_max_tokens,
            },
        }

    def generate(self, question: str, context: list[Document]) -> str:
        settings = self._settings
        if not settings.has_bedrock_provider:
            raise ProviderError("AGENTIC_RAG_BEDROCK_MODEL_ID is not set")
        if self._transport is None:
            self._transport = self._default_transport()
        request = self.build_request(question, context)
        try:
            response = self._transport(request)
        except ProviderError:
            raise
        except Exception as exc:  # transport, credentials, throttling, ...
            raise ProviderError(f"{self.name} request failed: {exc}") from exc
        try:
            blocks = response["output"]["message"]["content"]
            answer = "".join(
                str(block["text"])
                for block in blocks
                if isinstance(block, dict) and "text" in block
            ).strip()
        except (KeyError, TypeError, AttributeError) as exc:
            raise ProviderError(f"{self.name} returned a malformed response: {exc}") from exc
        if not answer:
            raise ProviderError(f"{self.name} returned no text content")
        usage = response.get("usage") or {}
        if "inputTokens" in usage and "outputTokens" in usage:
            self.last_usage = Usage(
                prompt_tokens=int(usage["inputTokens"]),
                completion_tokens=int(usage["outputTokens"]),
            )
        else:
            self.last_usage = estimate_usage(_prompt_text(question, context), answer)
        return answer


class FailoverProvider:
    """Try the primary provider; on ProviderError, fail over to the secondary.

    ``last_served_by`` records which provider produced the most recent answer,
    which the API surfaces so callers can observe failovers. ``last_usage``
    delegates to whichever provider actually served the call.
    """

    def __init__(self, primary: Provider, secondary: Provider) -> None:
        self.primary = primary
        self.secondary = secondary
        self.name = f"failover({primary.name}->{secondary.name})"
        self.last_served_by: str | None = None
        self.failover_count = 0

    @property
    def last_usage(self) -> Usage | None:
        if self.last_served_by == self.secondary.name:
            return self.secondary.last_usage
        return self.primary.last_usage

    def generate(self, question: str, context: list[Document]) -> str:
        try:
            answer = self.primary.generate(question, context)
            self.last_served_by = self.primary.name
            return answer
        except ProviderError:
            self.failover_count += 1
            answer = self.secondary.generate(question, context)
            self.last_served_by = self.secondary.name
            return answer


def default_provider(settings: Settings | None = None) -> Provider:
    """Build the default failover chain.

    Primary, in precedence order: Azure OpenAI when fully configured (an
    explicitly provisioned enterprise deployment outranks the rest), then
    AWS Bedrock when a model id is configured, then the OpenAI-compatible
    provider when an API key is configured, else a local mock. Secondary:
    always a local mock, so a remote outage degrades to offline answers
    instead of an error.
    """
    settings = settings or get_settings()
    local = MockProvider()
    if settings.has_azure_provider:
        return FailoverProvider(AzureOpenAIProvider(settings), local)
    if settings.has_bedrock_provider:
        return FailoverProvider(BedrockProvider(settings), local)
    if settings.has_remote_provider:
        return FailoverProvider(OpenAICompatibleProvider(settings), local)
    return FailoverProvider(local, MockProvider(name="mock-backup"))
