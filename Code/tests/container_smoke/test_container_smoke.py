"""Container smoke tests (Issue #35).

They run against an already-started deployment, so a normal ``pytest`` run skips them.
CI starts the published-image candidates with ``docker compose`` in fixture mode
(30 bundled chunks, mock LLMs, BM25: no corpus, credentials or paid calls) and then runs:

    ER_SMOKE_API_URL=http://127.0.0.1:8000 ER_SMOKE_FRONTEND_URL=http://127.0.0.1:8501 \
        python -m pytest -q Code/tests/container_smoke

These are fixture-mode checks of startup and wiring, not full-corpus or live validation.
"""

import os
import time

import pytest

httpx = pytest.importorskip("httpx")

API = os.environ.get("ER_SMOKE_API_URL")
FRONTEND = os.environ.get("ER_SMOKE_FRONTEND_URL")

pytestmark = pytest.mark.skipif(
    not API, reason="container smoke tests: set ER_SMOKE_API_URL to a running backend"
)

TERMINAL = {"completed", "failed", "cancelled"}


@pytest.fixture(scope="module")
def api():
    with httpx.Client(base_url=API, timeout=15.0) as client:
        yield client


def _wait(api, query_id, key="status", nested=None, timeout=120):
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        job = api.get(f"/api/v1/research/{query_id}").json()
        value = job[nested][key] if nested else job[key]
        if value in TERMINAL:
            return job
        time.sleep(0.5)
    pytest.fail(f"job {query_id} did not finish within {timeout}s")


def test_backend_health(api):
    response = api.get("/health")
    assert response.status_code == 200 and response.json() == {"status": "ok"}


def test_backend_ready_in_fixture_mode(api):
    response = api.get("/ready")
    body = response.json()
    assert response.status_code == 200, body
    assert body["corpus_ready"] is True and body["research_ready"] is True
    assert body["provider"] == "mock"


def test_fixture_corpus_is_loaded(api):
    response = api.get("/api/v1/corpus")
    assert response.status_code == 200
    summary = response.json()
    assert summary["mode"] == "fixture" and summary["chunks"] == 30


def test_offline_research_citations_evidence_and_mock_verification(api):
    submitted = api.post("/api/v1/research",
                         json={"question": "What risks did NVIDIA disclose?", "strategy": "rag"})
    assert submitted.status_code == 202, submitted.text
    query_id = submitted.json()["query_id"]

    job = _wait(api, query_id)
    assert job["status"] == "completed", job
    response = job["response"]
    assert response["answer"]
    citations = response["citations"]
    assert citations, "mock research returned no citations"
    for citation in citations:
        for field in ("chunk_id", "company_name", "fiscal_year", "section_name", "text", "source_url"):
            assert field in citation, f"citation is missing {field}"
        evidence = api.get(f"/api/v1/evidence/{citation['chunk_id']}")
        assert evidence.status_code == 200
        assert evidence.json()["text"] == citation["text"]

    assert api.post(f"/api/v1/research/{query_id}/verify").status_code == 202
    job = _wait(api, query_id, nested="verification")
    assert job["verification"]["status"] == "completed", job["verification"]
    assert job["verification"]["report"]["usage"]["model_calls"] == 0   # no paid calls
    assert job["response"]["answer"] == response["answer"]              # answer preserved


def test_automatic_routing_runs_offline(api):
    submitted = api.post("/api/v1/research",
                         json={"question": "What risks did NVIDIA disclose in fiscal 2024?", "strategy": "auto"})
    assert submitted.status_code == 202, submitted.text
    job = _wait(api, submitted.json()["query_id"])
    assert job["status"] in {"completed", "failed"}, job


def test_unknown_evidence_is_404(api):
    assert api.get("/api/v1/evidence/does-not-exist").status_code == 404


@pytest.mark.skipif(not FRONTEND, reason="set ER_SMOKE_FRONTEND_URL to check the Streamlit container")
def test_frontend_available():
    with httpx.Client(timeout=15.0) as client:
        assert client.get(f"{FRONTEND}/_stcore/health").status_code == 200
        page = client.get(FRONTEND)
        assert page.status_code == 200 and "streamlit" in page.text.lower()
