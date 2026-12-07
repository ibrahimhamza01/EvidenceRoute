"""Application-specific request and response schemas."""

from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator

from evidenceroute.schemas import ResearchResponse


Strategy = Literal["auto", "rag", "agentic", "rlm"]

JobStatus = Literal[
    "awaiting_confirmation",
    "pending",
    "running",
    "completed",
    "failed",
    "cancelled",
]


class ResearchRequest(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    question: str = Field(min_length=1, max_length=2000)
    strategy: Strategy = "auto"
    retrieval: Literal["bm25", "hybrid", "hybrid-rerank"] | None = None
    top_k: int | None = Field(default=None, ge=1, le=20)

    @field_validator("question")
    @classmethod
    def validate_question(cls, value: str) -> str:
        value = value.strip()
        if not value:
            raise ValueError("Question cannot be empty.")
        return value


class CorpusSummary(BaseModel):
    mode: str
    companies: int
    filings: int
    sections: int
    chunks: int
    fiscal_years: list[int]


class JobResponse(BaseModel):
    query_id: str
    request: ResearchRequest
    status: JobStatus
    research_status: str | None = None
    response: ResearchResponse | None = None
    metadata: dict = Field(default_factory=dict)
    confirmation: dict | None = None
    verification: dict | None = None
    error: str | None = None
