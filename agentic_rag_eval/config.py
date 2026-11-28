"""Centralised, typed configuration.

All runtime configuration lives in one pydantic-settings model, populated
from ``AGENTIC_RAG_``-prefixed environment variables (or a local ``.env``
file). Modules never read ``os.environ`` directly — they take a
:class:`Settings` instance — which keeps configuration testable, validated
at startup, and discoverable in one place. See ``.env.example`` for the full
list of variables.

Cost rates are *reference rates* for a small hosted model class. They exist
so pipelines can be compared in dollars per query; the offline mock provider
incurs no actual charge, and the accounting layer is explicit about that.
"""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path

from pydantic import Field, SecretStr
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Runtime settings, validated at process start."""

    model_config = SettingsConfigDict(
        env_prefix="AGENTIC_RAG_",
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    # -- provider -----------------------------------------------------------
    api_key: SecretStr | None = Field(
        default=None,
        description="API key for the OpenAI-compatible provider. Unset = offline mock.",
    )
    base_url: str = Field(
        default="https://api.openai.com/v1",
        description="Base URL of the OpenAI-compatible chat-completions endpoint.",
    )
    model: str = Field(
        default="gpt-4o-mini",
        description="Model name sent to the OpenAI-compatible provider.",
    )
    provider_timeout_seconds: float = Field(
        default=30.0,
        gt=0,
        description="HTTP timeout for provider calls.",
    )

    # -- Azure OpenAI (optional second remote provider) ----------------------
    azure_openai_endpoint: str | None = Field(
        default=None,
        description="Azure OpenAI resource endpoint, e.g. https://my-resource.openai.azure.com.",
    )
    azure_openai_deployment: str | None = Field(
        default=None,
        description="Azure OpenAI deployment name to route chat completions to.",
    )
    azure_openai_api_key: SecretStr | None = Field(
        default=None,
        description="Azure OpenAI API key (sent as the 'api-key' header, not a bearer token).",
    )
    azure_openai_api_version: str = Field(
        default="2024-10-21",
        description="Azure OpenAI API version query parameter.",
    )

    # -- AWS Bedrock (optional third remote provider) -------------------------
    bedrock_model_id: str | None = Field(
        default=None,
        description=(
            "Bedrock model or inference-profile id for the Converse API, "
            "e.g. a foundation-model id. Unset = Bedrock not configured."
        ),
    )
    bedrock_region: str = Field(
        default="us-east-1",
        description="AWS region of the Bedrock runtime endpoint.",
    )
    bedrock_max_tokens: int = Field(
        default=1024,
        ge=1,
        description="Max output tokens requested in the Converse inference config.",
    )

    # -- pipeline -----------------------------------------------------------
    max_attempts: int = Field(
        default=2,
        ge=1,
        le=5,
        description="Maximum retrieve/answer/verify attempts per question.",
    )
    weak_match_score: float = Field(
        default=0.08,
        ge=0.0,
        le=1.0,
        description="Retrieval score below which the retrieval agent rewrites the query.",
    )
    retrieval_fallback_threshold: float = Field(
        default=0.10,
        ge=0.0,
        le=1.0,
        description=(
            "TF-IDF top score below which retrieval falls back to the "
            "keyword-overlap retriever and the run is marked degraded (ADR 0004)."
        ),
    )
    min_answer_coverage: float = Field(
        default=0.5,
        ge=0.0,
        le=1.0,
        description=(
            "Answerability gate: IDF-weighted share of the question's content "
            "terms the verified answer must cover, or the pipeline refuses "
            "with an explicit insufficient-evidence response (ADR 0004)."
        ),
    )
    max_doc_chars: int = Field(
        default=6000,
        ge=100,
        description=(
            "Context-assembly policy: each document is truncated to at most "
            "this many characters, at a sentence boundary, before use."
        ),
    )
    verification_enabled: bool = Field(
        default=True,
        description=(
            "Kill-switch for the verification step. Setting this to False is "
            "an incident-response action: drafts pass through unverified and "
            "every such run is logged loudly and marked in the audit trail."
        ),
    )

    # -- observability --------------------------------------------------------
    log_level: str = Field(
        default="INFO",
        description="Root log level for the package (DEBUG, INFO, WARNING, ...).",
    )
    audit_log_path: Path | None = Field(
        default=None,
        description=(
            "Where to append the JSONL audit trail. Set by the service entry "
            "points; library use leaves auditing to the caller."
        ),
    )
    metrics_enabled: bool = Field(
        default=False,
        description=(
            "Emit one CloudWatch Embedded Metric Format (EMF) line per run "
            "for the operational metrics (requests, latency, cost, "
            "groundedness, fallback and refusal counts). Off by default; "
            "see ADR 0005."
        ),
    )
    metrics_namespace: str = Field(
        default="AgenticRagEval",
        description="CloudWatch namespace declared in the EMF metric blobs.",
    )
    tracing_enabled: bool = Field(
        default=False,
        description=(
            "Record an OpenInference-style trace per pipeline run (one span "
            "per pipeline step, joined by the request id). Off by default; "
            "see ADR 0007."
        ),
    )
    tracing_otlp_endpoint: str | None = Field(
        default=None,
        description=(
            "OTLP/HTTP traces endpoint to export to when tracing is enabled "
            "(e.g. http://localhost:6006/v1/traces for a local Arize Phoenix "
            "instance). When set it outranks the JSONL trace log; requires "
            "the 'tracing' extra (opentelemetry-sdk)."
        ),
    )
    trace_log_path: Path | None = Field(
        default=None,
        description=(
            "Where to append OTLP-shaped JSONL trace lines when tracing is "
            "enabled and no OTLP endpoint is set. Unset = trace lines go to "
            "the log stream."
        ),
    )
    tracing_service_name: str = Field(
        default="agentic-rag-eval",
        description="service.name resource attribute declared on exported traces.",
    )

    # -- cost accounting (reference rates, USD per 1M tokens) -----------------
    cost_input_per_1m_tokens: float = Field(
        default=0.15,
        ge=0,
        description="Reference input-token rate used for cost-per-query accounting.",
    )
    cost_output_per_1m_tokens: float = Field(
        default=0.60,
        ge=0,
        description="Reference output-token rate used for cost-per-query accounting.",
    )

    @property
    def has_remote_provider(self) -> bool:
        """True when an API key is configured and a remote provider can run."""
        return self.api_key is not None and bool(self.api_key.get_secret_value())

    @property
    def has_azure_provider(self) -> bool:
        """True when endpoint, deployment, and key for Azure OpenAI are all set."""
        return bool(
            self.azure_openai_endpoint
            and self.azure_openai_deployment
            and self.azure_openai_api_key is not None
            and self.azure_openai_api_key.get_secret_value()
        )

    @property
    def has_bedrock_provider(self) -> bool:
        """True when a Bedrock model id is configured.

        Credentials are deliberately NOT a settings field: the boto3
        transport resolves them from the standard AWS credential chain
        (environment, shared config, instance/task role), so no AWS key
        ever lives in application configuration.
        """
        return bool(self.bedrock_model_id)


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    """Return the process-wide settings singleton (cached)."""
    return Settings()
