"""Job lifecycle tests without paid execution."""

import time
from threading import Event

import pytest

from evidenceroute.api.jobs import JobManager
from evidenceroute.api.schemas import ResearchRequest
from evidenceroute.api.settings import AppSettings


class FakeService:
    def __init__(self):
        self.settings = AppSettings(provider="claude")
        self.calls = 0
        self.started = Event()
        self.release = Event()

    def preview(self, request):
        return {
            "mode": (
                "auto" if request.strategy == "auto"
                else "forced"
            ),
            "chosen_strategy": "rlm",
            "predicted_scope": (
                "corpus_wide"
                if request.strategy == "auto" else None
            ),
            "confidence": (
                0.95 if request.strategy == "auto" else None
            ),
        }

    def available(self):
        return {"rag": True, "agentic": True, "rlm": True}

    def run(self, request, *, confirmed=False, decision=None):
        assert confirmed is True

        self.calls += 1
        self.started.set()
        self.release.wait(timeout=5)

        return {
            "response": None,
            "research_status": "incomplete_budget",
            "metadata": {"routing": decision},
            "error": None,
        }


@pytest.mark.parametrize("strategy", ["auto", "rlm"])
def test_confirmation_once(strategy):
    service = FakeService()
    manager = JobManager(service)

    try:
        request = ResearchRequest(
            question="Compare all companies.",
            strategy=strategy,
        )

        job = manager.submit(request)

        assert job.status == "awaiting_confirmation"
        assert service.calls == 0

        duplicate = manager.submit(request)
        assert duplicate.query_id == job.query_id

        manager.confirm(job.query_id)

        assert service.started.wait(timeout=5)

        manager.confirm(job.query_id)
        manager.confirm(job.query_id)

        assert service.calls == 1

        with pytest.raises(ValueError):
            manager.cancel(job.query_id)

        service.release.set()

        for _ in range(100):
            result = manager.get(job.query_id)

            if result.status == "completed":
                break

            time.sleep(0.05)

        assert result.status == "completed"
        assert result.research_status == "incomplete_budget"
        assert result.metadata["routing"] == service.preview(request)

        manager.confirm(job.query_id)
        assert service.calls == 1

    finally:
        service.release.set()
        manager.close()


def test_refused_confirmation():
    service = FakeService()
    manager = JobManager(service)

    try:
        job = manager.submit(
            ResearchRequest(
                question="Compare all companies.",
                strategy="rlm",
            )
        )

        cancelled = manager.cancel(job.query_id)

        assert cancelled.status == "cancelled"

        with pytest.raises(ValueError):
            manager.confirm(job.query_id)

        assert service.calls == 0

    finally:
        manager.close()
