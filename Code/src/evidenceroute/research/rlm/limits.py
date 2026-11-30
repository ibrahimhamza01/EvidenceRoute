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


# Input allowance per final attempt, held inside the configured token cap.
FINAL_INPUT_RESERVE = 3000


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
        self.estimated_input_tokens = 0
        self.reserved_output_tokens = 0
        self.token_overrun = False
        self.errors: list[str] = []
        self.final_input_tokens = FINAL_INPUT_RESERVE

    def _check_clock_and_tokens(self) -> None:
        if self.clock() >= self.deadline:
            raise BudgetExceeded("deadline")
        if self.input_tokens + self.output_tokens >= self.limits.max_tokens:
            raise BudgetExceeded("token_limit")

    def final_reserve_available(self) -> bool:
        """True when optional work still leaves synthesis and its first retry."""

        if self.clock() >= self.deadline:
            return False
        return self._leaves_final_reserve(self.input_tokens + self.output_tokens)

    def _leaves_final_reserve(self, projected_tokens: int) -> bool:
        final_attempts = self._final_attempts()
        return (
            self.provider_attempts + 1 + final_attempts <= self.limits.max_provider_attempts
            and projected_tokens + self._final_tokens() <= self.limits.max_tokens
        )

    def _final_attempts(self) -> int:
        return 1 + int(self.limits.max_retries > 0)

    def _final_tokens(self) -> int:
        return self._final_attempts() * (self.limits.max_output_tokens + max(FINAL_INPUT_RESERVE, self.final_input_tokens))

    def input_tokens_available(self, *, reserve_final: bool = False) -> int:
        remaining = self.limits.max_tokens - self.input_tokens - self.output_tokens - self.limits.max_output_tokens
        return remaining - self._final_tokens() if reserve_final else remaining

    def begin_provider_attempt(
        self,
        estimated_input: int,
        max_output: int,
        *,
        reserve_final: bool = False,
    ) -> float:
        """Reserve input and output before a call. Returns the timeout for this request."""

        remaining = self.deadline - self.clock()
        if remaining <= 0:
            raise BudgetExceeded("deadline")
        if self.provider_attempts >= self.limits.max_provider_attempts:
            raise BudgetExceeded("provider_attempt_limit")
        projected = self.input_tokens + self.output_tokens + estimated_input + max_output
        if reserve_final and not self._leaves_final_reserve(projected):
            raise BudgetExceeded("final_synthesis_reserved")
        if projected > self.limits.max_tokens:
            raise BudgetExceeded("token_limit")
        self.provider_attempts += 1
        self.estimated_input_tokens += estimated_input
        self.reserved_output_tokens += max_output
        return min(self.limits.request_timeout_seconds, remaining)

    def begin_corpus_operation(self) -> None:
        self._check_clock_and_tokens()
        if self.corpus_operations >= self.limits.max_corpus_operations:
            raise BudgetExceeded("corpus_operation_limit")
        self.corpus_operations += 1

    def add_usage(
        self,
        input_tokens: int,
        output_tokens: int,
        *,
        estimated: bool,
        estimated_input: int,
        reserved_output: int,
    ) -> dict:
        """Record actual usage. An overrun is kept and reported; the cap is not raised."""

        self.input_tokens += input_tokens
        self.output_tokens += output_tokens
        if estimated:
            self.usage_estimated_attempts += 1
        input_over = input_tokens > estimated_input
        output_over = output_tokens > reserved_output
        cap_over = self.input_tokens + self.output_tokens > self.limits.max_tokens
        if input_over or output_over or cap_over:
            self.token_overrun = True
        return {
            "input_over_estimate": input_over,
            "output_over_reserve": output_over,
            "cap_overrun": cap_over,
        }

    def approximate_cost_usd(self) -> float | None:
        price_in = self.limits.input_usd_per_million
        price_out = self.limits.output_usd_per_million
        if price_in is None or price_out is None:
            return None
        return (self.input_tokens * price_in + self.output_tokens * price_out) / 1_000_000
