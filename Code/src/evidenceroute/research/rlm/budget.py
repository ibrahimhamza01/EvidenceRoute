"""Admission checks and measured usage for one sequential research tree."""

from __future__ import annotations

from collections.abc import Callable, Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from time import monotonic
from typing import TYPE_CHECKING, Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

if TYPE_CHECKING:
    from evidenceroute.research.rlm.controller import ModelAttempt


class SharedLimits(BaseModel):
    model_config = ConfigDict(frozen=True, strict=True, extra="forbid", allow_inf_nan=False)

    max_depth: int = Field(default=2, ge=0, le=32)
    max_delegations: int = Field(default=8, ge=0)
    max_provider_attempts: int = Field(default=24, ge=0)
    max_corpus_attempts: int = Field(default=32, ge=0)
    max_partitions: int = Field(default=16, ge=0)
    max_reported_tokens: int = Field(default=60_000, ge=1)
    deadline_seconds: float = Field(default=90.0, gt=0)


class BudgetExceeded(RuntimeError):
    """A stable, model-facing admission failure code."""


class FinalizationPolicy(BaseModel):
    """Reserve provider allowances and configure the protected finish phase."""

    model_config = ConfigDict(frozen=True, strict=True, extra="forbid", allow_inf_nan=False)

    child_provider_attempts: int = Field(default=4, ge=1)
    finalization_attempts: int = Field(default=1, ge=1)
    finalization_max_output_tokens: int = Field(default=2048, ge=1, le=128_000)
    finalization_tool_choice: Literal["auto", "required"] = "auto"
    root_token_headroom: int = Field(default=0, ge=0)
    child_token_headroom: int = Field(default=0, ge=0)
    finalization_timeout_seconds: float | None = Field(default=None, gt=0)
    finalization_timeout_retries: int = Field(default=0, ge=0, le=2)

    @model_validator(mode="after")
    def validate_timeout_retries(self):
        if self.finalization_timeout_retries >= self.finalization_attempts:
            raise ValueError("Timeout retries must fit the reserved finalization attempts.")
        return self


@dataclass
class ProviderAllocation:
    investigation_left: int
    finalization_left: int
    finalizing: bool = False
    capture_held: bool = False


@dataclass(frozen=True)
class BudgetUsage:
    model_sessions: int
    model_decisions: int
    delegated_invocations: int
    provider_attempts: int
    corpus_attempts: int
    partition_assignments: int
    reported_tokens: int
    attempts_with_missing_usage: int
    remaining_seconds: float
    investigation_provider_attempts: int
    finalization_provider_attempts: int
    released_child_provider_slots: int
    finding_submission_attempts: int = 0

    @property
    def evidence_operation_attempts(self) -> int:
        return self.corpus_attempts - self.finding_submission_attempts


class SharedBudget:
    def __init__(self, limits: SharedLimits, clock: Callable[[], float] = monotonic, *,
                 finalization: FinalizationPolicy | None = None, deadline: float | None = None,
                 collection: bool = False, synthesis: bool = False):
        self.limits = limits
        self.clock = clock
        self.deadline = clock() + limits.deadline_seconds
        if deadline is not None:
            self.deadline = min(self.deadline, deadline)
        self.model_sessions = self.model_decisions = self.delegated_invocations = 0
        self.provider_attempts = self.evidence_operation_attempts = self.partition_assignments = 0
        self.reported_tokens = self.attempts_with_missing_usage = 0
        self.investigation_provider_attempts = self.finalization_provider_attempts = 0
        self.released_child_provider_slots = 0
        self.finding_submission_attempts = 0
        self.initial_delegations_left = self.initial_partitions_left = 0
        self.initial_optional_partitions_left = 0
        self.protect_initial_reads = self.protect_initial_capture = False
        self.finalization = finalization
        self._collection = collection
        self._coordinated = collection or synthesis
        self.active_allocation: ProviderAllocation | None = None
        self._root_allocation: ProviderAllocation | None = None
        self._active_children = 0
        self._collection_cap: tuple[int, int, int] | None = None
        if finalization is not None:
            if collection or synthesis:
                self._root_allocation = ProviderAllocation(0, limits.max_provider_attempts if synthesis else 0)
                return
            reserve = finalization.finalization_attempts
            # Reserve even unadmitted children so an early branch cannot spend
            # a later sibling's share before that sibling is created.
            child_slots = limits.max_delegations * finalization.child_provider_attempts
            root_slots = limits.max_provider_attempts - child_slots
            if root_slots <= reserve or (limits.max_delegations and finalization.child_provider_attempts <= reserve):
                raise ValueError("Provider allocation must leave investigation and finalization capacity per invocation.")
            if finalization.root_token_headroom + limits.max_delegations * finalization.child_token_headroom >= limits.max_reported_tokens:
                raise ValueError("Token headroom must leave room for investigation within the shared token limit.")
            self._root_allocation = ProviderAllocation(root_slots - reserve, reserve)

    @contextmanager
    def invocation_allocation(self, *, root: bool) -> Iterator[None]:
        if self.finalization is None:
            yield
            return
        parent = self.active_allocation
        allocation = self._root_allocation
        if not root:
            reserve = self.finalization.finalization_attempts
            allocation = ProviderAllocation(self.finalization.child_provider_attempts - reserve, reserve)
            self._active_children += 1
        assert allocation is not None
        self.active_allocation = allocation
        try:
            yield
        finally:
            self.active_allocation = parent
            if root:
                self._root_allocation = None
            else:
                self._active_children -= 1
                unused = allocation.investigation_left + allocation.finalization_left
                assert self._root_allocation is not None
                self._root_allocation.investigation_left += unused
                self.released_child_provider_slots += unused

    def check_work(self) -> None:
        if self.clock() >= self.deadline:
            raise BudgetExceeded("deadline")
        if self.reported_tokens >= self.limits.max_reported_tokens:
            raise BudgetExceeded("reported_token_limit")

    def start_decision(self) -> None:
        self.check_work()
        self.model_decisions += 1

    def start_provider_attempt(self, *, estimated_tokens: int | None = None) -> None:
        self.check_provider_attempt(estimated_tokens=estimated_tokens)
        self.provider_attempts += 1
        allocation = self.active_allocation
        if allocation is not None and allocation.finalizing:
            allocation.finalization_left -= 1
            self.finalization_provider_attempts += 1
        else:
            if allocation is not None:
                allocation.investigation_left -= 1
            self.investigation_provider_attempts += 1

    def check_provider_attempt(self, *, estimated_tokens: int | None = None) -> None:
        self.check_work()
        protected = self.initial_delegations_left if self._collection else 0
        if self.provider_attempts >= self.limits.max_provider_attempts - protected:
            raise BudgetExceeded("provider_attempt_limit")
        if self._collection_cap and self.provider_attempts >= self._collection_cap[1]:
            raise BudgetExceeded("collection_attempt_share")
        allocation = self.active_allocation
        if allocation is not None:
            if allocation.finalizing and not allocation.finalization_left:
                raise BudgetExceeded("finalization_attempt_limit")
            if not allocation.finalizing and not allocation.investigation_left:
                raise BudgetExceeded("investigation_attempt_limit")
            if not allocation.finalizing and allocation.capture_held and allocation.investigation_left == 1:
                raise BudgetExceeded("capture_attempt_reserved")
        policy = self.finalization
        if estimated_tokens is not None and (self._coordinated or (
            allocation is not None and policy and (policy.root_token_headroom or policy.child_token_headroom)
        )):
            finalizing = bool(allocation and allocation.finalizing)
            finalizing_root = finalizing and allocation is self._root_allocation
            finalizing_child = finalizing and not finalizing_root
            held = (0 if finalizing_root or policy is None else (0 if self._collection else policy.root_token_headroom)
                    + policy.child_token_headroom * (
                        self.initial_delegations_left + self._active_children - int(finalizing_child)
                    ))
            if self.reported_tokens + estimated_tokens + held > self.limits.max_reported_tokens:
                raise BudgetExceeded("finalization_token_headroom" if finalizing else "investigation_token_headroom")
            if self._collection_cap and self.reported_tokens + estimated_tokens > self._collection_cap[2]:
                raise BudgetExceeded("collection_token_share")

    @contextmanager
    def collection_share(self, costs: tuple[int, ...]) -> Iterator[tuple[int, int, int]]:
        """Assign the next company a weighted share of the remaining collection budget."""
        remaining = (self.limits.max_corpus_attempts - self.corpus_attempts,
                     self.limits.max_provider_attempts - self.provider_attempts,
                     max(0, self.limits.max_reported_tokens - self.reported_tokens))
        total = sum(costs)
        shares = tuple(amount if len(costs) == 1 else amount * costs[0] // total for amount in remaining)
        if len(costs) > 1:
            shares = (max(min(remaining[0], 2), shares[0]),
                      max(min(remaining[1], 1), shares[1]), shares[2])
        self._collection_cap = tuple(used + share for used, share in zip(
            (self.corpus_attempts, self.provider_attempts, self.reported_tokens), shares))
        try:
            yield shares
        finally:
            self._collection_cap = None

    def record_provider_usage(self, attempt: ModelAttempt) -> None:
        if attempt.input_tokens is None or attempt.output_tokens is None:
            self.attempts_with_missing_usage += 1
        counters = (
            attempt.input_tokens, attempt.output_tokens,
            attempt.cache_read_input_tokens, attempt.cache_creation_input_tokens,
        )
        self.reported_tokens += sum(v for v in counters if v is not None)

    @property
    def corpus_attempts(self) -> int:
        """Combined ceiling for evidence operations and finding submissions."""
        return self.evidence_operation_attempts + self.finding_submission_attempts

    @property
    def corpus_slots(self) -> int:
        """Corpus capacity available before the next whole-group assignments."""
        held = self.initial_partitions_left - self.initial_optional_partitions_left if self.protect_initial_reads else 0
        if self.protect_initial_capture:
            held += self.initial_delegations_left
        cap = self.limits.max_corpus_attempts - held
        if self._collection_cap:
            cap = min(cap, self._collection_cap[0])
        return max(0, cap - self.corpus_attempts)

    def start_corpus_attempt(self, *, finding_submission: bool = False) -> None:
        self.check_work()
        if not self.corpus_slots:
            raise BudgetExceeded("corpus_attempt_limit")
        if finding_submission:
            self.finding_submission_attempts += 1
        else:
            self.evidence_operation_attempts += 1

    def reserve_child(
        self, depth: int, partitions: int, *, initial_assignment: bool = False, optional_partitions: int = 0,
    ) -> int:
        self.check_child(depth, partitions, initial_assignment=initial_assignment)
        if initial_assignment:
            self.initial_delegations_left -= 1
            self.initial_partitions_left -= partitions
            self.initial_optional_partitions_left -= optional_partitions
        self.delegated_invocations += 1
        self.partition_assignments += partitions
        return self.delegated_invocations

    def check_child(self, depth: int, partitions: int, *, initial_assignment: bool = False) -> None:
        self.check_work()
        if depth > self.limits.max_depth:
            raise BudgetExceeded("depth_limit")
        held_delegations = 0 if initial_assignment else self.initial_delegations_left
        held_partitions = 0 if initial_assignment else self.initial_partitions_left
        if self.delegated_invocations + held_delegations >= self.limits.max_delegations:
            raise BudgetExceeded("delegation_limit")
        if self.partition_assignments + held_partitions + partitions > self.limits.max_partitions:
            raise BudgetExceeded("partition_limit")

    def snapshot(self) -> BudgetUsage:
        return BudgetUsage(
            self.model_sessions, self.model_decisions, self.delegated_invocations,
            self.provider_attempts, self.corpus_attempts, self.partition_assignments,
            self.reported_tokens, self.attempts_with_missing_usage,
            max(0.0, self.deadline - self.clock()),
            self.investigation_provider_attempts, self.finalization_provider_attempts,
            self.released_child_provider_slots, self.finding_submission_attempts,
        )


class EstimatedTokenBudget(SharedBudget):
    """Admit requests by estimate and charge available reported usage."""

    token_stop = "estimated_token_limit"

    def __init__(self, *, max_attempts: int, token_limit: int, deadline: float, clock: Callable[[], float]):
        super().__init__(SharedLimits(max_provider_attempts=max_attempts, max_reported_tokens=max(1, token_limit),
                                     deadline_seconds=max(1.0, deadline - clock())), clock, deadline=deadline)
        self.token_limit = token_limit
        self.charged_tokens = 0

    def check_provider_attempt(self, *, estimated_tokens: int | None = None) -> None:
        super().check_provider_attempt(estimated_tokens=estimated_tokens)
        if self.charged_tokens >= self.token_limit or self.charged_tokens + (estimated_tokens or 0) > self.token_limit:
            raise BudgetExceeded(self.token_stop)

    def record_provider_usage(self, attempt: ModelAttempt) -> None:
        before = self.reported_tokens
        super().record_provider_usage(attempt)
        reported = self.reported_tokens - before
        if attempt.input_tokens is None or attempt.output_tokens is None:
            reported = max(reported, attempt.estimated_tokens or 0)
        self.charged_tokens += reported
