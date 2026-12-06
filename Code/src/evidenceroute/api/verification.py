"""Optional claim verification using the existing Issue #30 verifier."""

import os
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter

from evidenceroute.retrieval.corpus import as_corpus
from evidenceroute.verification.verifier import (
    verify_answer,
    to_response_status,
)
from evidenceroute.verification.judge import build_claude_judge


def verify_research(response, corpus, settings):
    started = perf_counter()

    with TemporaryDirectory(prefix="er-verify-") as directory:
        judge = None

        if settings.provider == "claude":
            if os.getenv("CLAUDE_PROVIDER") != "bedrock":
                raise ValueError("Verification requires Bedrock.")

            if os.getenv("BEDROCK_MODEL_ID") != (
                "us.anthropic.claude-sonnet-4-5-20250929-v1:0"
            ):
                raise ValueError("Incorrect Bedrock model.")

            judge = build_claude_judge(
                ledger=Path(directory) / "ledger.jsonl",
                cost_cap_usd=settings.verification_cost_cap,
                cache_dir=None,
            )

        report = verify_answer(
            response.question,
            response.answer,
            response.citations,
            corpus=as_corpus(corpus.chunks),
            generation_evidence=None,
            judge=judge,
        )

    result = report.model_dump(mode="json")
    result["elapsed_seconds"] = perf_counter() - started
    result["provider"] = settings.provider
    result["cost_cap_usd"] = (
        settings.verification_cost_cap
        if settings.provider == "claude" else None
    )

    return result, to_response_status(report)
