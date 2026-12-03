"""Deterministic offline client for integration testing."""

import json
import re

from evidenceroute.research.llm_client import LLMResult


class OfflineAgentLLM:
    """Test workflow mechanics without live model execution."""

    def __init__(self, question, tickers=None, years=None):
        self.question = question
        self.tickers = tickers
        self.years = years

    def generate(self, prompt):
        if "JSON schema:" in prompt:
            tasks = [
                {
                    "query": self.question,
                    "tickers": [ticker] if ticker else None,
                    "fiscal_years": [year] if year else None,
                }
                for ticker in (self.tickers or [None])
                for year in (self.years or [None])
            ]

            if len(tasks) > 6:
                tasks = [{
                    "query": self.question,
                    "tickers": self.tickers,
                    "fiscal_years": self.years,
                }]

            text = json.dumps({"tasks": tasks})

        else:
            ids = re.findall(
                r"^Chunk ID:\s*(\S+)",
                prompt,
                re.MULTILINE,
            )

            if ids:
                text = "Offline integration test response. " + " ".join(
                    f"[chunk:{chunk_id}]"
                    for chunk_id in dict.fromkeys(ids)
                )
            else:
                text = (
                    "Insufficient evidence in the supplied SEC "
                    "filings to answer this question."
                )

        return LLMResult(
            text=text,
            model_name="offline-mock",
            latency_seconds=0.0,
        )
