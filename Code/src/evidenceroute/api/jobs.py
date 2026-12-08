"""Bounded, single-worker research job manager."""

import logging
import json
from concurrent.futures import ThreadPoolExecutor
from threading import RLock
from time import perf_counter
from uuid import uuid4

from evidenceroute.api.schemas import JobResponse, ResearchRequest
from evidenceroute.api.verification import verify_research
from evidenceroute.routing.guardrails import GUARDRAIL_RULES

logger = logging.getLogger(__name__)

TERMINAL = {"completed", "failed", "cancelled"}

RLM_LIMITS = {
    "standard": (40, 150, 200000),
    "corpus": (60, 350, 350000),
    "large": (110, 600, 700000),
}


class JobManager:
    def __init__(self, service):
        self.service = service
        self.jobs = {}
        self.lock = RLock()
        self.executor = ThreadPoolExecutor(max_workers=1)
        self.max_jobs = service.settings.max_jobs

    def get(self, query_id):
        with self.lock:
            if query_id not in self.jobs:
                raise KeyError(query_id)
            return self.jobs[query_id].model_copy(deep=True)

    def submit(self, request: ResearchRequest):
        with self.lock:
            for job in self.jobs.values():
                if job.request == request and job.status not in TERMINAL:
                    return job.model_copy(deep=True)

            routing_started = perf_counter()
            decision = self.service.preview(request)
            routing_seconds = perf_counter() - routing_started
            chosen = decision["chosen_strategy"]
            # A guardrail refusal runs no strategy, so it needs neither availability nor
            # paid-RLM confirmation, whatever strategy was requested.
            refused = decision.get("guardrail") is not None

            if not refused and not self.service.available()[chosen]:
                raise ValueError(
                    f"{chosen} is unavailable in the current mode."
                )

            if len(self.jobs) >= self.max_jobs:
                for key, job in list(self.jobs.items()):
                    if job.status in TERMINAL and (
                        not job.verification
                        or job.verification.get("status")
                        not in {"pending", "running"}
                    ):
                        del self.jobs[key]
                        break
                else:
                    raise RuntimeError("Research queue is full.")

            query_id = uuid4().hex
            needs_confirmation = chosen == "rlm" and not refused

            confirmation = None

            if needs_confirmation:
                preset = self.service.settings.rlm_preset
                attempts, operations, tokens = RLM_LIMITS[preset]

                confirmation = {
                    "strategy": "rlm",
                    "preset": preset,
                    "max_provider_attempts": attempts,
                    "max_corpus_operations": operations,
                    "max_tokens": tokens,
                    "deadline_seconds": 1200,
                    "warning": (
                        "Paid research may take several minutes "
                        "and incur significant API costs."
                    ),
                }

            job = JobResponse(
                query_id=query_id,
                request=request.model_copy(deep=True),
                status=(
                    "awaiting_confirmation"
                    if needs_confirmation else "pending"
                ),
                metadata={"routing": decision, "router_seconds": routing_seconds},
                confirmation=confirmation,
            )

            self.jobs[query_id] = job

            if not needs_confirmation:
                self.executor.submit(self._run, query_id, False)

            return job.model_copy(deep=True)

    def confirm(self, query_id):
        with self.lock:
            job = self.jobs[query_id]

            if job.confirmation is None:
                raise ValueError("This job does not require confirmation.")

            if job.status == "cancelled":
                raise ValueError("This job was cancelled.")

            if job.status == "awaiting_confirmation":
                job.status = "pending"
                self.executor.submit(self._run, query_id, True)

            return job.model_copy(deep=True)

    def cancel(self, query_id):
        with self.lock:
            job = self.jobs[query_id]

            if job.status == "cancelled":
                return job.model_copy(deep=True)

            if job.status not in {"awaiting_confirmation", "pending"}:
                raise ValueError("Only unstarted jobs can be cancelled.")

            job.status = "cancelled"
            return job.model_copy(deep=True)

    def _run(self, query_id, confirmed):
        with self.lock:
            job = self.jobs.get(query_id)

            if job is None or job.status != "pending":
                return

            job.status = "running"
            request = job.request.model_copy(deep=True)

        try:
            result = self.service.run(
                request,
                confirmed=confirmed,
                decision=job.metadata["routing"].copy(),
            )

            with self.lock:
                job.response = result["response"]
                job.research_status = result["research_status"]
                routing_seconds = job.metadata["router_seconds"]
                job.metadata = result["metadata"]
                job.metadata["router_seconds"] = routing_seconds
                if job.confirmation:
                    job.metadata["execution_limits"] = (
                        job.confirmation.copy()
                    )
                job.error = (
                    "Research execution failed."
                    if result["error"] else None
                )
                job.status = (
                    "failed"
                    if result["research_status"] in {
                        "error", "llm_error", "retrieval_error", "generation_error"
                    }
                    else "completed"
                )

        except Exception as exc:
            with self.lock:
                job.status = "failed"
                job.error = f"Research failed: {type(exc).__name__}"

        finally:
            logger.info(json.dumps({
                "query_id": query_id,
                "requested_strategy": request.strategy,
                "status": job.status,
                "research_status": job.research_status,
                "error": job.error,
                "metadata": job.metadata,
            }, default=str))

    def verify(self, query_id, corpus):
        with self.lock:
            job = self.jobs[query_id]

            if job.status != "completed" or job.response is None:
                raise ValueError("Research must complete before verification.")

            if job.research_status in GUARDRAIL_RULES:
                raise ValueError("Refused questions cannot be verified.")

            if job.verification is not None:
                return job.model_copy(deep=True)

            job.verification = {"status": "pending"}

            self.executor.submit(
                self._verify, query_id, corpus
            )

            return job.model_copy(deep=True)

    def _verify(self, query_id, corpus):
        with self.lock:
            job = self.jobs[query_id]
            job.verification = {"status": "running"}
            response = job.response.model_copy(deep=True)

        try:
            report, status = verify_research(
                response, corpus, self.service.settings, metadata=job.metadata
            )

            with self.lock:
                job.verification = {
                    "status": "completed",
                    "report": report,
                }
                job.response.verification_status = status

        except Exception as exc:
            with self.lock:
                job.verification = {
                    "status": "failed",
                    "error": f"Verification failed: {type(exc).__name__}",
                }

        logger.info(json.dumps({
            "query_id": query_id,
            "event": "verification",
            "status": job.verification["status"],
        }))

    def close(self):
        with self.lock:
            for job in self.jobs.values():
                if job.status in {"pending", "awaiting_confirmation"}:
                    job.status = "cancelled"

        self.executor.shutdown(wait=True, cancel_futures=True)
