.PHONY: install dev test coverage lint format typecheck check eval serve docker-build docker-run clean finetune-data compare

PYTHON ?= python3

install: ## Install runtime dependencies
	$(PYTHON) -m pip install -e .

dev: ## Install runtime + development dependencies
	$(PYTHON) -m pip install -e ".[dev]"

test: ## Run the test suite
	$(PYTHON) -m pytest

coverage: ## Run tests with coverage (fails below 85%)
	$(PYTHON) -m pytest --cov=agentic_rag_eval --cov-report=term-missing --cov-fail-under=85

lint: ## Ruff: lint + format check
	ruff check .
	ruff format --check .

format: ## Apply ruff formatting
	ruff format .

typecheck: ## mypy over the package and tests
	mypy agentic_rag_eval tests

check: lint typecheck coverage ## Everything CI runs

eval: ## Run both evaluation suites (golden quality + cost, adversarial behaviour)
	$(PYTHON) -m agentic_rag_eval.run_eval

finetune-data: ## Build the fine-tune dataset (train/eval JSONL + report) into results/finetune
	$(PYTHON) -m agentic_rag_eval.build_finetune_data

compare: ## Diff a candidate configuration against the incumbent (regression gates, ADR 0006)
	$(PYTHON) -m agentic_rag_eval.compare_experiments

serve: ## Run the API with the audit trail enabled
	AGENTIC_RAG_AUDIT_LOG_PATH=results/audit.jsonl uvicorn agentic_rag_eval.api:app --reload

docker-build: ## Build the service image
	docker build -t agentic-rag-eval .

docker-run: ## Run the service image on :8000
	docker run --rm -p 8000:8000 agentic-rag-eval

clean: ## Remove caches and generated artifacts
	rm -rf .pytest_cache .mypy_cache .ruff_cache htmlcov .coverage results
	find . -type d -name __pycache__ -not -path './.venv/*' -exec rm -rf {} +
