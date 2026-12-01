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
        self.estimated_input_tokens = 0
        self.reserved_output_tokens = 0
        self.token_overrun = False
        self.input_estimate_exceeded_attempts = 0
        self.output_cap_exceeded_attempts = 0
        self.errors: list[str] = []
        self.unknown_usage_attempts = 0
        self.unknown_usage_reserved_tokens = 0
        self.tail: tuple[tuple[int, int], ...] = ()

    def input_tokens_available(self, max_output: int) -> int:
        return (self.limits.max_tokens - self.input_tokens - self.output_tokens
                - self.unknown_usage_reserved_tokens - max_output
                - sum(incoming + outgoing for incoming, outgoing in self.tail))

    def request_window(self, reserved_calls: int) -> float:
        return min(self.limits.request_timeout_seconds, self.limits.deadline_seconds / (reserved_calls + 2))

    def _time_before_tail(self) -> float:
        remaining = self.deadline - self.clock()
        if remaining <= 0:
            raise BudgetExceeded("deadline")
        remaining -= len(self.tail) * self.request_window(len(self.tail))
        if remaining <= 0:
            raise BudgetExceeded("synthesis_reserved")
        return remaining

    def check_reserve(self, estimated_input: int, max_output: int) -> float:
        remaining = self._time_before_tail()
        if self.provider_attempts >= self.limits.max_provider_attempts:
            raise BudgetExceeded("provider_attempt_limit")
        if self.input_tokens_available(max_output) < estimated_input:
            absolute = self.input_tokens_available(max_output) + sum(incoming + outgoing for incoming, outgoing in self.tail)
            raise BudgetExceeded("token_limit" if absolute < estimated_input else "synthesis_reserved")
        if self.provider_attempts + len(self.tail) >= self.limits.max_provider_attempts:
            raise BudgetExceeded("synthesis_reserved")
        return min(self.limits.request_timeout_seconds, remaining)

    def begin_provider_attempt(self, estimated_input: int, max_output: int, *, timeout_cap: float | None = None) -> float:
        timeout = self.check_reserve(estimated_input, max_output)
        self.provider_attempts += 1
        self.estimated_input_tokens += estimated_input
        self.reserved_output_tokens += max_output
        return min(timeout, timeout_cap) if timeout_cap is not None else timeout

    def add_unknown_usage(self, estimated_input: int, reserved_output: int) -> None:
        self.unknown_usage_attempts += 1
        self.unknown_usage_reserved_tokens += estimated_input + reserved_output

    def begin_corpus_operation(self) -> None:
        self._time_before_tail()
        if self.input_tokens_available(0) <= 0:
            raise BudgetExceeded("synthesis_reserved" if self.tail else "token_limit")
        if self.corpus_operations >= self.limits.max_corpus_operations:
            raise BudgetExceeded("corpus_operation_limit")
        self.corpus_operations += 1

    def add_usage(
        self,
        input_tokens: int,
        output_tokens: int,
        *,
        estimated_input: int,
        reserved_output: int,
    ) -> dict:
        """Record actual usage. An overrun is kept and reported; the cap is not raised."""

        self.input_tokens += input_tokens
        self.output_tokens += output_tokens
        input_over = input_tokens > estimated_input
        output_over = output_tokens > reserved_output
        cap_over = self.input_tokens + self.output_tokens > self.limits.max_tokens
        self.input_estimate_exceeded_attempts += int(input_over)
        self.output_cap_exceeded_attempts += int(output_over)
        self.token_overrun = cap_over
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
