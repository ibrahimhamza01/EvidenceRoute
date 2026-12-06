"""HTTP client for the EvidenceRoute backend."""

import os

import httpx


class APIClient:
    def __init__(self):
        self.base_url = os.getenv(
            "ER_API_URL", "http://127.0.0.1:8000"
        ).rstrip("/")

    def request(self, method, path, **kwargs):
        try:
            response = httpx.request(
                method,
                self.base_url + path,
                timeout=15.0,
                **kwargs,
            )
        except httpx.RequestError as exc:
            raise RuntimeError(
                "Cannot connect to the EvidenceRoute backend."
            ) from exc

        if response.is_error:
            try:
                detail = response.json().get("detail", response.text)
            except ValueError:
                detail = response.reason_phrase

            raise RuntimeError(
                f"HTTP {response.status_code}: {detail}"
            )

        return response.json()

    def ready(self):
        return self.request("GET", "/ready")

    def corpus(self):
        return self.request("GET", "/api/v1/corpus")

    def submit(self, question, strategy):
        return self.request(
            "POST",
            "/api/v1/research",
            json={
                "question": question,
                "strategy": strategy,
            },
        )

    def status(self, query_id):
        return self.request(
            "GET", f"/api/v1/research/{query_id}"
        )

    def action(self, query_id, action):
        return self.request(
            "POST",
            f"/api/v1/research/{query_id}/{action}",
        )

    def evidence(self, chunk_id):
        return self.request(
            "GET", f"/api/v1/evidence/{chunk_id}"
        )
