# Slim, non-root, single-process service image.
FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    AGENTIC_RAG_AUDIT_LOG_PATH=/app/results/audit.jsonl

WORKDIR /app

# Install dependencies first for layer caching, then the package itself.
COPY pyproject.toml README.md ./
COPY agentic_rag_eval ./agentic_rag_eval
COPY data ./data
RUN pip install --no-cache-dir .

# Run as an unprivileged user; the audit trail directory must be writable.
RUN useradd --create-home appuser \
    && mkdir -p /app/results \
    && chown -R appuser:appuser /app
USER appuser

EXPOSE 8000

HEALTHCHECK --interval=30s --timeout=3s --start-period=5s \
    CMD python -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8000/health', timeout=2)"

CMD ["uvicorn", "agentic_rag_eval.api:app", "--host", "0.0.0.0", "--port", "8000"]
