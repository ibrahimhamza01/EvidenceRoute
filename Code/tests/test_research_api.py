"""Offline application regression tests."""

import time
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from evidenceroute.api.main import create_app
from evidenceroute.api.settings import AppSettings


FIXTURE = (
    Path(__file__).parent
    / "fixtures"
    / "research_chunks.jsonl"
)


@pytest.fixture
def client():
    settings = AppSettings(
        provider="mock",
        corpus_mode="fixture",
        chunks=FIXTURE,
        retrieval="bm25",
    )

    with TestClient(create_app(settings)) as c:
        yield c


def wait_for_job(client, query_id):
    for _ in range(200):
        response = client.get(
            f"/api/v1/research/{query_id}"
        )

        assert response.status_code == 200
        job = response.json()

        if job["status"] in {
            "completed", "failed", "cancelled"
        }:
            return job

        time.sleep(0.05)

    pytest.fail("Research polling timed out")


def test_health_and_readiness(client):
    assert client.get("/health").status_code == 200

    response = client.get("/ready")

    assert response.status_code == 200
    assert response.json()["research_ready"] is True


def test_fixture_corpus(client):
    response = client.get("/api/v1/corpus")

    assert response.status_code == 200

    data = response.json()

    assert data["mode"] == "fixture"
    assert 0 < data["chunks"] <= 30


@pytest.mark.parametrize("question", ["", " ", "x" * 2001])
def test_invalid_question(client, question):
    response = client.post(
        "/api/v1/research",
        json={"question": question},
    )

    assert response.status_code == 422


def test_invalid_strategy(client):
    response = client.post(
        "/api/v1/research",
        json={
            "question": "Financial risks?",
            "strategy": "invalid",
        },
    )

    assert response.status_code == 422


@pytest.mark.parametrize("strategy", ["auto", "rag", "agentic"])
def test_research(client, strategy):
    response = client.post(
        "/api/v1/research",
        json={
            "question": "What export control risks did NVIDIA disclose?",
            "strategy": strategy,
        },
    )

    assert response.status_code == 202

    job = wait_for_job(
        client, response.json()["query_id"]
    )

    assert job["status"] == "completed"
    assert job["research_status"] == "success"
    assert job["response"] is not None
    assert job["metadata"]["requested_strategy"] == strategy
    assert job["metadata"]["provider"] == "mock"
    assert job["metadata"]["corpus_mode"] == "fixture"

    if strategy == "auto":
        assert job["metadata"]["routing"]["mode"] == "auto"
        assert job["metadata"]["routing"]["predicted_scope"]


@pytest.mark.parametrize("strategy", ["rag", "agentic"])
def test_execution_details_not_duplicated(client, strategy):
    response = client.post(
        "/api/v1/research",
        json={
            "question": "What export control risks did NVIDIA disclose?",
            "strategy": strategy,
        },
    )

    assert response.status_code == 202

    job = wait_for_job(
        client, response.json()["query_id"]
    )
    metadata = job["metadata"]

    assert job["status"] == "completed"
    # Execution details appear once, flattened at the top level.
    assert "execution_details" not in metadata
    assert isinstance(metadata["retrieved_evidence_ids"], list)
    assert metadata["retrieved_evidence_ids"]


def test_unknown_query(client):
    assert client.get(
        "/api/v1/research/unknown"
    ).status_code == 404


def test_unknown_evidence(client):
    assert client.get(
        "/api/v1/evidence/unknown"
    ).status_code == 404


def test_mock_rlm_unavailable(client):
    response = client.post(
        "/api/v1/research",
        json={
            "question": "Compare risks across all companies.",
            "strategy": "rlm",
        },
    )

    assert response.status_code == 409


def test_evidence_and_verification(client):
    response = client.post(
        "/api/v1/research",
        json={
            "question": "What risks did NVIDIA disclose?",
            "strategy": "rag",
        },
    )

    assert response.status_code == 202

    query_id = response.json()["query_id"]
    job = wait_for_job(client, query_id)

    assert job["status"] == "completed"

    original = job["response"]["answer"]
    citations = job["response"]["citations"]

    assert citations
    assert job["verification"] is None

    for citation in citations:
        evidence = client.get(
            "/api/v1/evidence/" + citation["chunk_id"]
        )

        assert evidence.status_code == 200
        assert evidence.json()["text"] == citation["text"]

    path = f"/api/v1/research/{query_id}"

    assert client.post(
        path + "/verify"
    ).status_code == 202

    for _ in range(200):
        job = client.get(path).json()

        if job["verification"]["status"] in {
            "completed", "failed"
        }:
            break

        time.sleep(0.05)

    assert job["verification"]["status"] == "completed"

    report = job["verification"]["report"]

    assert report["usage"]["model_calls"] == 0
    assert report["overall_status"] == "not_checked"
    assert report["context_status"] == "not_checked"
    assert job["response"]["answer"] == original

    duplicate = client.post(path + "/verify").json()

    assert duplicate["verification"] == job["verification"]


def test_missing_corpus(tmp_path):
    settings = AppSettings(
        chunks=tmp_path / "missing.jsonl"
    )

    with TestClient(create_app(settings)) as c:
        assert c.get("/health").status_code == 200
        assert c.get("/ready").status_code == 503
