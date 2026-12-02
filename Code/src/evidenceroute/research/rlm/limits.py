"""Host-enforced budgets for one research run."""

from __future__ import annotations

import threading
from collections.abc import Callable
from dataclasses import dataclass
from time import monotonic

from pydantic import BaseModel, ConfigDict, Field


DEFAULT_OUTPUT_RATE = 60.0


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


@dataclass
class Hold:
    """Admission for one prepared call: counted as an attempt and as tokens until the call begins."""

    estimated_input: int
    max_output: int
    released: bool = False


class Budget:
    """Counts attempts, tokens, and corpus operations for a single run.

    Calls may run on several threads. Every counter changes under one lock. A prepared call holds its
    estimated input plus output ceiling, and an attempt in flight keeps that reservation until its usage is
    recorded, so concurrent admission never counts a token twice or spends one that is already promised.
    """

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
        self.verify_enabled = False
        self.verify_reserve: tuple[int, int] | None = None
        self._call_output_tokens = 0
        self._call_seconds = 0.0
        self._lock = threading.RLock()
        self.held_attempts = 0
        self.held_tokens = 0
        self.inflight_tokens = 0
        self.peak_committed_tokens = 0
        self.corpus_reserve = 0

    def record_call(self, output_tokens: int, seconds: float) -> None:
        """Remember how fast a completed call produced output."""

        if output_tokens > 0 and seconds > 0:
            with self._lock:
                self._call_output_tokens += output_tokens
                self._call_seconds += seconds

    def observed_rate(self) -> float:
        """Output tokens per second over this run's completed calls (60 before any data)."""

        if self._call_seconds <= 0:
            return DEFAULT_OUTPUT_RATE
        return max(1.0, self._call_output_tokens / self._call_seconds)

    def slot_seconds(self, max_output: int) -> float:
        """Time to hold for one reserved call: generation at the observed rate with 30% slack, capped by the timeout."""

        return min(self.limits.request_timeout_seconds, max_output / self.observed_rate() * 1.3 + 10.0)

    def input_tokens_available(self, max_output: int) -> int:
        return (self.limits.max_tokens - self.input_tokens - self.output_tokens
                - self.unknown_usage_reserved_tokens - max_output
                - sum(incoming + outgoing for incoming, outgoing in self.tail)
                - (sum(self.verify_reserve) if self.verify_reserve else 0)
                - self.held_tokens - self.inflight_tokens)

    def request_window(self, reserved_calls: int) -> float:
        return min(self.limits.request_timeout_seconds, self.limits.deadline_seconds / (reserved_calls + 2))

    def _reserved_slots(self) -> tuple[tuple[int, int], ...]:
        return self.tail + ((self.verify_reserve,) if self.verify_reserve else ())

    def _time_before_tail(self) -> float:
        remaining = self.deadline - self.clock()
        if remaining <= 0:
            raise BudgetExceeded("deadline")
        remaining -= sum(min(self.slot_seconds(outgoing), self.request_window(len(self._reserved_slots()))) for _, outgoing in self._reserved_slots())
        if remaining <= 0:
            raise BudgetExceeded("synthesis_reserved")
        return remaining

    def check_reserve(self, estimated_input: int, max_output: int) -> float:
        remaining = self._time_before_tail()
        if self.provider_attempts + self.held_attempts >= self.limits.max_provider_attempts:
            raise BudgetExceeded("provider_attempt_limit")
        if self.input_tokens_available(max_output) < estimated_input:
            absolute = self.input_tokens_available(max_output) + sum(
                incoming + outgoing for incoming, outgoing in self._reserved_slots())
            raise BudgetExceeded("token_limit" if absolute < estimated_input else "synthesis_reserved")
        if self.provider_attempts + self.held_attempts + len(self._reserved_slots()) >= self.limits.max_provider_attempts:
            raise BudgetExceeded("synthesis_reserved")
        return min(self.limits.request_timeout_seconds, remaining)

    def hold(self, estimated_input: int, max_output: int) -> Hold:
        """Admit a prepared call before it is sent. Raises when the call would not fit."""

        with self._lock:
            self.check_reserve(estimated_input, max_output)
            self.held_attempts += 1
            self.held_tokens += estimated_input + max_output
            return Hold(estimated_input, max_output)

    def release_hold(self, hold: Hold | None) -> None:
        if hold is None:
            return
        with self._lock:
            if not hold.released:
                hold.released = True
                self.held_attempts -= 1
                self.held_tokens -= hold.estimated_input + hold.max_output

    def begin_provider_attempt(self, estimated_input: int, max_output: int, *, timeout_cap: float | None = None,
                               hold: Hold | None = None) -> float:
        with self._lock:
            self.release_hold(hold)  # the attempt replaces its hold in the same step
            timeout = self.check_reserve(estimated_input, max_output)
            self.provider_attempts += 1
            self.estimated_input_tokens += estimated_input
            self.reserved_output_tokens += max_output
            self.inflight_tokens += estimated_input + max_output
            committed = (self.input_tokens + self.output_tokens + self.unknown_usage_reserved_tokens
                         + self.held_tokens + self.inflight_tokens)
            self.peak_committed_tokens = max(self.peak_committed_tokens, committed)
            return min(timeout, timeout_cap) if timeout_cap is not None else timeout

    def end_attempt(self, estimated_input: int, max_output: int) -> None:
        """Release an in-flight reservation once its usage is known or the attempt is abandoned."""

        with self._lock:
            self.inflight_tokens = max(0, self.inflight_tokens - estimated_input - max_output)

    def add_unknown_usage(self, estimated_input: int, reserved_output: int) -> None:
        with self._lock:
            self.unknown_usage_attempts += 1
            self.unknown_usage_reserved_tokens += estimated_input + reserved_output
            self.end_attempt(estimated_input, reserved_output)

    def begin_corpus_operation(self) -> None:
        with self._lock:
            self._time_before_tail()
            if self.input_tokens_available(0) <= 0:
                raise BudgetExceeded("synthesis_reserved" if self.tail else "token_limit")
            # The last ``corpus_reserve`` operations belong to the year-over-year checks.
            if self.corpus_operations >= self.limits.max_corpus_operations - self.corpus_reserve:
                raise BudgetExceeded("corpus_operation_limit")
            self.corpus_operations += 1

    def begin_local_operation(self) -> None:
        """A local read that costs no tokens or provider time (the year-over-year check).

        It counts against the corpus-operation limit and the hard deadline, but not against the room held
        for synthesis, so it still runs after research stopped for that reason.
        """

        with self._lock:
            if self.clock() >= self.deadline:
                raise BudgetExceeded("deadline")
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

        with self._lock:
            self.input_tokens += input_tokens
            self.output_tokens += output_tokens
            input_over = input_tokens > estimated_input
            output_over = output_tokens > reserved_output
            cap_over = self.input_tokens + self.output_tokens > self.limits.max_tokens
            self.input_estimate_exceeded_attempts += int(input_over)
            self.output_cap_exceeded_attempts += int(output_over)
            self.token_overrun = cap_over
            self.end_attempt(estimated_input, reserved_output)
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
