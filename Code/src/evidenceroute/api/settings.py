"""Backend-controlled application configuration."""

import os
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

from evidenceroute.routing.strategies import (
    DEFAULT_CHUNKS,
    DEFAULT_INDEX,
)


class AppSettings(BaseModel):
    model_config = ConfigDict(frozen=True)
    provider: Literal["mock", "claude"] = "mock"
    corpus_mode: Literal["canonical", "fixture"] = "canonical"
    chunks: Path = DEFAULT_CHUNKS
    index_dir: Path = DEFAULT_INDEX

    retrieval: Literal["bm25", "hybrid", "hybrid-rerank"] = "bm25"
    top_k: int = Field(default=5, ge=1, le=20)

    max_llm_calls: int = Field(default=8, ge=1)
    max_total_tokens: int = Field(default=32000, ge=1)
    max_seconds: float = Field(default=180, gt=0)

    rlm_preset: Literal["standard", "corpus", "large"] = "standard"

    max_jobs: int = Field(default=100, ge=1)
    verification_cost_cap: float = Field(default=0.10, gt=0)

    @classmethod
    def from_env(cls):
        provider = os.getenv("ER_PROVIDER", "mock")

        mode = os.getenv("ER_CORPUS_MODE", "canonical")
        fixture = (
            Path(__file__).resolve().parents[3]
            / "tests/fixtures/research_chunks.jsonl"
        )

        default_chunks = (
            fixture if mode == "fixture" else DEFAULT_CHUNKS
        )

        return cls(
            provider=provider,
            corpus_mode=os.getenv("ER_CORPUS_MODE", "canonical"),
            chunks=Path(os.getenv("ER_CHUNKS", str(default_chunks))),
            index_dir=Path(os.getenv("ER_INDEX_DIR", str(DEFAULT_INDEX))),
            retrieval=os.getenv(
                "ER_RETRIEVAL",
                "hybrid-rerank" if provider == "claude" else "bm25",
            ),
            rlm_preset=os.getenv("ER_RLM_PRESET", "standard"),
            verification_cost_cap=float(
                os.getenv("ER_VERIFICATION_COST_CAP", "0.10")
            ),
        )
