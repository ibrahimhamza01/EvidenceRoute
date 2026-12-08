"""Route a question by scope and run the matching research strategy (Issue #24).

    question -> router -> strategy (Standard RAG / Agentic RAG / RLM) -> cited answer

Strategies are passed in as plain functions, so this module never imports or changes
strategy internals. ``routing/strategies.py`` builds the real functions; tests pass stubs.
"""

from __future__ import annotations

import time
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from typing import Literal, Protocol

from evidenceroute.routing.guardrails import GuardrailConfig, GuardrailDecision, check_answer, check_question
from evidenceroute.schemas import ResearchResponse, RouterResult

Scope = Literal["simple", "multi_source", "corpus_wide"]
StrategyName = Literal["rag", "agentic", "rlm"]

STRATEGIES: tuple[str, ...] = ("rag", "agentic", "rlm")
DEFAULT_MAPPING: dict[str, str] = {"simple": "rag", "multi_source": "agentic", "corpus_wide": "rlm"}

# ResearchResponse.strategy uses "agentic_rag"; the CLI and config use "agentic".
RESPONSE_STRATEGY = {"rag": "rag", "agentic": "agentic_rag", "rlm": "rlm"}


class Router(Protocol):
    def predict(self, question: str) -> RouterResult: ...


@dataclass(frozen=True)
class StrategyOutput:
    """What one strategy run returns. Token fields stay ``None`` when not reported."""

    response: ResearchResponse
    status: str = "success"
    llm_calls: int | None = None
    input_tokens: int | None = None
    output_tokens: int | None = None
    cost_usd: float | None = None
    execution_details: dict = field(default_factory=dict)


StrategyFn = Callable[[str], StrategyOutput]


@dataclass(frozen=True)
class RouterConfig:
    """Routing and fallback policy.

    ``confidence_threshold``: when set, predictions below it go to ``fallback_strategy``.
    Off by default: the LogReg router's confidences on the heldout benchmark are all
    0.33 to 0.50, so a fixed threshold would need tuning on dev before use.

    ``fallback_on_error``: when True, a strategy that raises or is unavailable is
    replaced by ``fallback_strategy`` and the reason is recorded. When False (default),
    the failure is returned as an explicit error response.
    """

    mapping: Mapping[str, str] = field(default_factory=lambda: dict(DEFAULT_MAPPING))
    confidence_threshold: float | None = None
    fallback_strategy: str = "agentic"
    fallback_on_error: bool = False
    # Input and output guardrails (Issue #42). Use GuardrailConfig.disabled() for evaluation runs.
    guardrails: GuardrailConfig = field(default_factory=GuardrailConfig)

    def __post_init__(self) -> None:
        for scope in DEFAULT_MAPPING:
            if self.mapping.get(scope) not in STRATEGIES:
                raise ValueError(f"mapping must send {scope!r} to one of {STRATEGIES}")
        if self.fallback_strategy not in STRATEGIES:
            raise ValueError(f"fallback_strategy must be one of {STRATEGIES}")
        if self.confidence_threshold is not None and not 0 <= self.confidence_threshold <= 1:
            raise ValueError("confidence_threshold must be between 0 and 1")


@dataclass(frozen=True)
class RoutingDecision:
    """How the strategy was chosen. Same fields as the #25 ``RoutingInfo`` record."""

    mode: Literal["predicted", "oracle"]
    predicted_scope: str | None
    confidence: float | None
    chosen_strategy: str
    fallback_reason: str | None = None


@dataclass(frozen=True)
class RoutedResponse:
    response: ResearchResponse
    routing: RoutingDecision
    status: str
    error: str | None
    router_seconds: float
    strategy_seconds: float
    total_seconds: float
    llm_calls: int | None = None
    input_tokens: int | None = None
    output_tokens: int | None = None
    cost_usd: float | None = None
    execution_details: dict = field(default_factory=dict)

    def metadata(self) -> dict:
        r = self.routing
        return {
            "mode": r.mode, "predicted_scope": r.predicted_scope,
            "confidence": None if r.confidence is None else round(r.confidence, 3),
            "chosen_strategy": r.chosen_strategy, "fallback_reason": r.fallback_reason,
            "status": self.status, "error": self.error,
            "router_seconds": round(self.router_seconds, 6),
            "strategy_seconds": round(self.strategy_seconds, 6),
            "total_seconds": round(self.total_seconds, 6),
            "llm_calls": self.llm_calls, "input_tokens": self.input_tokens,
            "output_tokens": self.output_tokens, "cost_usd": self.cost_usd,
            "execution_details": self.execution_details,
        }


def _error_response(question: str, strategy: str, message: str) -> ResearchResponse:
    return ResearchResponse(question=question, answer=message, strategy=RESPONSE_STRATEGY[strategy],
                            citations=[], verification_status="not_checked")


def _guardrail_details(decision: GuardrailDecision, stage: str, **extra) -> dict:
    return {"guardrail": {"rule": decision.rule, "stage": stage, "reason": decision.reason, **extra}}


def _run(strategy: str, question: str, strategies: Mapping[str, StrategyFn]) -> tuple[StrategyOutput | None, str | None]:
    """Run one strategy. Returns (output, None) or (None, error message)."""
    fn = strategies.get(strategy)
    if fn is None:
        return None, f"strategy {strategy!r} is unavailable"
    try:
        return fn(question), None
    except Exception as exc:  # noqa: BLE001 - every failure is reported, never swallowed
        return None, f"strategy {strategy!r} failed: {type(exc).__name__}: {str(exc).rstrip('.')}"


def route_and_run(
    question: str,
    strategies: Mapping[str, StrategyFn],
    *,
    router: Router | None = None,
    config: RouterConfig | None = None,
    force: str | None = None,
) -> RoutedResponse:
    """Choose a strategy for ``question``, run it and record how it was chosen.

    ``force`` skips the router and runs that strategy (oracle routing for evaluation).
    """
    if not isinstance(question, str) or not question.strip():
        raise ValueError("Question cannot be empty.")
    config = config or RouterConfig()
    started = time.perf_counter()

    # 1. Choose the strategy.
    fallback_reason = None
    if force is not None:
        if force not in STRATEGIES:
            raise ValueError(f"force must be one of {STRATEGIES}")
        mode, scope, confidence, chosen = "oracle", None, None, force
    else:
        if router is None:
            raise ValueError("A router is required unless a strategy is forced.")
        prediction = router.predict(question)
        mode, scope, confidence = "predicted", prediction.scope, prediction.confidence
        chosen = config.mapping[scope]
        threshold = config.confidence_threshold
        if threshold is not None and confidence is not None and confidence < threshold:
            fallback_reason = f"low_confidence: {confidence:.3f} < {threshold:.3f}, {chosen} -> {config.fallback_strategy}"
            chosen = config.fallback_strategy
    router_seconds = time.perf_counter() - started

    # 2. Input guardrails: refuse before any retrieval or model call (Issue #42).
    guard = check_question(question, config.guardrails)
    if guard is not None:
        routing = RoutingDecision(mode=mode, predicted_scope=scope, confidence=confidence,
                                  chosen_strategy=chosen, fallback_reason=fallback_reason)
        return RoutedResponse(response=_error_response(question, chosen, guard.message), status=guard.rule,
                              error=None, routing=routing, router_seconds=router_seconds, strategy_seconds=0.0,
                              total_seconds=time.perf_counter() - started, llm_calls=0,
                              execution_details=_guardrail_details(guard, "input"))

    # 3. Run it, with an explicit fallback or error on failure.
    strategy_started = time.perf_counter()
    output, error = _run(chosen, question, strategies)
    if error is not None and config.fallback_on_error and chosen != config.fallback_strategy:
        failed = chosen
        chosen = config.fallback_strategy
        fallback_reason = "; ".join(filter(None, [fallback_reason, f"strategy_error: {error}, {failed} -> {chosen}"]))
        output, error = _run(chosen, question, strategies)
    strategy_seconds = time.perf_counter() - strategy_started

    routing = RoutingDecision(mode=mode, predicted_scope=scope, confidence=confidence,
                              chosen_strategy=chosen, fallback_reason=fallback_reason)
    common = dict(routing=routing, router_seconds=router_seconds, strategy_seconds=strategy_seconds,
                  total_seconds=time.perf_counter() - started)
    if output is None:
        return RoutedResponse(response=_error_response(question, chosen, f"Unable to answer: {error}."),
                              status="error", error=error, **common)

    # 4. Output guardrail: never return a successful answer without citations (Issue #42).
    guard = check_answer(output.status, output.response.citations, config.guardrails)
    if guard is not None:
        details = {**output.execution_details,
                   **_guardrail_details(guard, "output", withheld_answer=output.response.answer)}
        return RoutedResponse(response=_error_response(question, chosen, guard.message), status=guard.rule,
                              error=None, llm_calls=output.llm_calls, input_tokens=output.input_tokens,
                              output_tokens=output.output_tokens, cost_usd=output.cost_usd,
                              execution_details=details, **common)
    return RoutedResponse(response=output.response, status=output.status, error=None,
                          llm_calls=output.llm_calls, input_tokens=output.input_tokens,
                          output_tokens=output.output_tokens, cost_usd=output.cost_usd,
                          execution_details=output.execution_details, **common)
