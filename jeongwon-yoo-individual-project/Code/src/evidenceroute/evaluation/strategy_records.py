"""Shared, cached output record for end-to-end strategy evaluation (Issue #25).

Every strategy run (Standard RAG, Agentic RAG, RLM, routed) is converted into one
``StrategyRecord`` per question and stored as JSON Lines. Scoring reads only these
files, so results can be recomputed without new API calls.

Question metadata (split, scope, answerability, gold evidence) is deliberately *not*
stored in the record. The scorer joins it from the benchmark files, so a record can
never carry a stale or edited label.
"""

from __future__ import annotations

import json
from collections.abc import Iterable
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

SCHEMA_VERSION = 1

Strategy = Literal["rag", "agentic", "rlm"]
System = Literal["rag", "agentic", "rlm", "routed_predicted", "routed_oracle"]
SYSTEMS: tuple[str, ...] = ("rag", "agentic", "rlm", "routed_predicted", "routed_oracle")
ROUTED_SYSTEMS = {"routed_predicted": "predicted", "routed_oracle": "oracle"}


class _Strict(BaseModel):
    model_config = ConfigDict(extra="forbid")


class CitedChunk(_Strict):
    """A chunk the final answer cites. Only ``chunk_id`` is required."""

    chunk_id: str = Field(min_length=1)
    document_id: str | None = None
    ticker: str | None = None
    fiscal_year: int | None = None
    source_url: str | None = None


class RoutingInfo(_Strict):
    """How a routed system chose its strategy (Issue #24 metadata)."""

    mode: Literal["predicted", "oracle"]
    predicted_scope: Literal["simple", "multi_source", "corpus_wide"] | None = None
    confidence: float | None = Field(default=None, ge=0, le=1)
    chosen_strategy: Strategy
    fallback_reason: str | None = None


class CostInfo(_Strict):
    """Per-question cost. ``None`` means the strategy did not report the value."""

    latency_seconds: float | None = Field(default=None, ge=0)
    llm_calls: int | None = Field(default=None, ge=0)
    input_tokens: int | None = Field(default=None, ge=0)
    output_tokens: int | None = Field(default=None, ge=0)
    total_tokens: int | None = Field(default=None, ge=0)
    usage_complete: bool = True

    @model_validator(mode="after")
    def _fill_total(self) -> CostInfo:
        if self.total_tokens is None and self.input_tokens is not None and self.output_tokens is not None:
            self.total_tokens = self.input_tokens + self.output_tokens
        return self


class StrategyRecord(_Strict):
    """One system's output for one benchmark question."""

    schema_version: Literal[1] = SCHEMA_VERSION
    run_id: str = Field(min_length=1)
    question_id: str = Field(min_length=1)
    system: System
    strategy: Strategy
    retrieval_config: str = Field(min_length=1)
    provider: str = Field(min_length=1)
    model: str | None = None
    status: str = Field(min_length=1)
    answer: str
    abstained: bool
    retrieved_chunk_ids: list[str] = Field(default_factory=list)
    retrieval_ranked: bool = False
    cited: list[CitedChunk] = Field(default_factory=list)
    runner_filters: dict | None = None
    routing: RoutingInfo | None = None
    cost: CostInfo = Field(default_factory=CostInfo)
    raw_trace_path: str | None = None
    error: str | None = None
    created_at: str | None = None
    git_sha: str | None = None

    @model_validator(mode="after")
    def _check_system(self) -> StrategyRecord:
        if self.system in ROUTED_SYSTEMS:
            if self.routing is None:
                raise ValueError(f"{self.system} records need routing metadata")
            if self.routing.mode != ROUTED_SYSTEMS[self.system]:
                raise ValueError(f"{self.system} records need routing.mode={ROUTED_SYSTEMS[self.system]!r}")
            if self.routing.chosen_strategy != self.strategy:
                raise ValueError("routing.chosen_strategy must match strategy")
        else:
            if self.routing is not None:
                raise ValueError("Forced-strategy records must not carry routing metadata")
            if self.system != self.strategy:
                raise ValueError(f"system {self.system!r} must run strategy {self.system!r}")
        # Keep first occurrence order; duplicates would inflate nothing but make ranks ambiguous.
        self.retrieved_chunk_ids = list(dict.fromkeys(self.retrieved_chunk_ids))
        return self

    @property
    def key(self) -> tuple[str, str, str]:
        return (self.run_id, self.system, self.question_id)

    @property
    def cited_chunk_ids(self) -> list[str]:
        return list(dict.fromkeys(c.chunk_id for c in self.cited))


def write_records(path: Path, records: Iterable[StrategyRecord]) -> int:
    """Write records as JSON Lines (overwrites). Returns the number written."""
    records = list(records)
    check_unique(records)
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for record in records:
            f.write(record.model_dump_json() + "\n")
    return len(records)


def append_record(path: Path, record: StrategyRecord) -> None:
    """Append one record; used by live runners so a crash keeps finished questions."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as f:
        f.write(record.model_dump_json() + "\n")


def read_records(*paths: Path) -> list[StrategyRecord]:
    """Read and validate one or more JSONL files."""
    records: list[StrategyRecord] = []
    for path in paths:
        with Path(path).open(encoding="utf-8") as f:
            for line_no, line in enumerate(f, start=1):
                if not line.strip():
                    continue
                try:
                    records.append(StrategyRecord.model_validate(json.loads(line)))
                except Exception as exc:  # report the exact line that failed
                    raise ValueError(f"{path}:{line_no}: invalid strategy record: {exc}") from exc
    check_unique(records)
    return records


def check_unique(records: Iterable[StrategyRecord]) -> None:
    seen: set[tuple[str, str, str]] = set()
    for record in records:
        if record.key in seen:
            raise ValueError(f"Duplicate record for run/system/question {record.key}")
        seen.add(record.key)
