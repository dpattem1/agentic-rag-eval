"""Tests for the FastAPI service and the evaluation harness."""

from fastapi.testclient import TestClient

from agentic_rag_eval.api import app
from agentic_rag_eval.evaluation import load_golden_set, run_evaluation

client = TestClient(app)


def test_health_endpoint() -> None:
    response = client.get("/health")
    assert response.status_code == 200
    assert response.json() == {"status": "ok"}


def test_ask_endpoint_returns_answer_and_trace() -> None:
    response = client.post(
        "/ask", json={"question": "What happens to bond prices when interest rates rise?"}
    )
    assert response.status_code == 200
    body = response.json()
    assert "opposite direction" in body["answer"]
    assert body["sources"]
    assert body["groundedness"] == 1.0
    assert body["trace"]


def test_evaluate_endpoint_reports_both_pipelines() -> None:
    response = client.post("/evaluate")
    assert response.status_code == 200
    body = response.json()
    assert body["questions"] == len(load_golden_set())
    assert body["agentic"]["groundedness"] >= body["baseline"]["groundedness"]


def test_golden_set_has_at_least_30_questions() -> None:
    golden = load_golden_set()
    assert len(golden) >= 30
    doc_ids = {item.expected_doc for item in golden}
    assert len(doc_ids) >= 10  # the set spans the corpus, not one document


def test_agentic_pipeline_beats_baseline_on_groundedness() -> None:
    results = run_evaluation()
    assert results["agentic"]["groundedness"] > results["baseline"]["groundedness"]
    assert results["agentic"]["relevance"] >= results["baseline"]["relevance"]
