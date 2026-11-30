"""Host-enforced budgets for one research run."""

from __future__ import annotations

from collections.abc import Callable
from time import monotonic

from pydantic import BaseModel, ConfigDict, Field


class ResourceLimits(BaseModel):
    """Caps the host will not let a run cross.

    ``passages_per_call``, ``max_queries``, and ``aggregate_threshold`` bound
    prompt size. They do not cap how many sources or conclusions a question may have.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    max_depth: int = Field(default=3, ge=0, le=8)
    max_provider_attempts: int = Field(default=32, ge=0)
    max_partitions: int = Field(default=25, ge=0)
    max_tokens: int = Field(default=200_000, ge=1)
    deadline_seconds: float = Field(default=600.0, gt=0)
    max_retries: int = Field(default=1, ge=0, le=3)
    max_corpus_operations: int = Field(default=200, ge=0)
    max_output_tokens: int = Field(default=2500, ge=256, le=8192)
    passages_per_call: int = Field(default=8, ge=1, le=20)
    max_queries: int = Field(default=3, ge=1, le=8)
    aggregate_threshold: int = Field(default=8, ge=1, le=40)
    request_timeout_seconds: float = Field(default=60.0, gt=0)
    input_usd_per_million: float | None = Field(default=None, ge=0)
    output_usd_per_million: float | None = Field(default=None, ge=0)


class BudgetExceeded(RuntimeError):
    """The host refused more work because a limit was already reached."""

    def __init__(self, code: str):
        super().__init__(code)
        self.code = code


class Budget:
    """Counts attempts, tokens, and corpus operations for a single run."""

    def __init__(self, limits: ResourceLimits, clock: Callable[[], float] | None = None):
        self.limits = limits
        self.clock = clock or monotonic
        self.deadline = self.clock() + limits.deadline_seconds
        self.provider_attempts = 0
        self.corpus_operations = 0
        self.cache_hits = 0
        self.input_tokens = 0
        self.output_tokens = 0
        self.usage_estimated_attempts = 0
        self.errors: list[str] = []

    def _check_clock_and_tokens(self) -> None:
        if self.clock() >= self.deadline:
            raise BudgetExceeded("deadline")
        if self.input_tokens + self.output_tokens >= self.limits.max_tokens:
            raise BudgetExceeded("token_limit")

    def begin_provider_attempt(self) -> None:
        self._check_clock_and_tokens()
        if self.provider_attempts >= self.limits.max_provider_attempts:
            raise BudgetExceeded("provider_attempt_limit")
        self.provider_attempts += 1

    def begin_corpus_operation(self) -> None:
        self._check_clock_and_tokens()
        if self.corpus_operations >= self.limits.max_corpus_operations:
            raise BudgetExceeded("corpus_operation_limit")
        self.corpus_operations += 1

    def add_usage(self, input_tokens: int, output_tokens: int, *, estimated: bool) -> None:
        self.input_tokens += input_tokens
        self.output_tokens += output_tokens
        if estimated:
            self.usage_estimated_attempts += 1

    def approximate_cost_usd(self) -> float | None:
        price_in = self.limits.input_usd_per_million
        price_out = self.limits.output_usd_per_million
        if price_in is None or price_out is None:
            return None
        return (self.input_tokens * price_in + self.output_tokens * price_out) / 1_000_000
