"""Shared state and validated research plans."""

from typing import TypedDict

from pydantic import BaseModel, ConfigDict, Field, field_validator

from evidenceroute.schemas import RetrievalResult


class ResearchTask(BaseModel):
    model_config = ConfigDict(extra="forbid")

    query: str = Field(min_length=1, max_length=2000)
    tickers: list[str] | None = None
    fiscal_years: list[int] | None = None
    section_ids: list[str] | None = None

    @field_validator("section_ids")
    @classmethod
    def normalize_section_ids(cls, values):
        if values is None:
            return None

        normalized = []

        for value in values:
            value = value.strip().lower()
            value = value.replace(" ", "_")

            if not value:
                continue

            if not value.startswith("item_"):
                value = "item_" + value

            normalized.append(value)

        return list(dict.fromkeys(normalized)) or None


class ResearchPlan(BaseModel):
    model_config = ConfigDict(extra="forbid")

    tasks: list[ResearchTask] = Field(
        min_length=1,
        max_length=6,
    )


class AgentState(TypedDict, total=False):
    question: str
    plan: ResearchPlan
    evidence: list[RetrievalResult]
    completed_tasks: list[int]
    errors: list[str]
    trace: list[dict]
    iteration: int
    answer: str
    status: str
    budget: dict
    task_attempts: dict[int, int]
    task_evidence: dict[int, list[str]]
    missing_tasks: list[int]
    response: dict
    tool_calls: int
