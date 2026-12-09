"""Application adapter for existing research strategies."""

import os
from time import perf_counter

from evidenceroute.api.schemas import ResearchRequest
from evidenceroute.api.settings import AppSettings
from evidenceroute.routing.guardrails import check_question
from evidenceroute.routing.integration import (
    DEFAULT_MAPPING,
    STRATEGIES,
    RouterConfig,
    route_and_run,
)
from evidenceroute.routing.strategies import (
    StrategySettings,
    build_strategies,
    load_router,
)


class ResearchService:
    def __init__(self, settings: AppSettings):
        if settings.corpus_mode == "fixture":
            if settings.provider != "mock":
                raise ValueError("Fixture mode requires mock execution.")

        if settings.provider == "mock":
            if settings.retrieval != "bm25":
                raise ValueError("Mock mode requires BM25 retrieval.")

        if settings.provider == "claude":
            if os.getenv("CLAUDE_PROVIDER") != "bedrock":
                raise ValueError("Live mode requires AWS Bedrock.")

            expected = "us.anthropic.claude-sonnet-4-5-20250929-v1:0"

            if os.getenv("BEDROCK_MODEL_ID") != expected:
                raise ValueError("Configure Claude Sonnet 4.5 on Bedrock.")

            if settings.retrieval != "bm25":
                if not settings.index_dir.is_dir():
                    raise ValueError("Semantic index directory is missing.")

        self.settings = settings
        self.router = load_router("logreg")
        self.config = RouterConfig()

    def preview(self, request: ResearchRequest) -> dict:
        # Guardrails first (Issue #42). A refused decision carries "guardrail" and reports the
        # strategy the user asked for ("auto" or the forced one); the job manager and run() never
        # ask for RLM confirmation, check availability or build a strategy for it.
        guard = check_question(request.question, self.config.guardrails)
        if guard is not None:
            return {
                "mode": "auto" if request.strategy == "auto" else "forced",
                "chosen_strategy": request.strategy,
                "predicted_scope": None,
                "confidence": None,
                "guardrail": guard.rule,
            }

        if request.strategy != "auto":
            return {
                "mode": "forced",
                "chosen_strategy": request.strategy,
                "predicted_scope": None,
                "confidence": None,
            }

        prediction = self.router.predict(request.question)

        return {
            "mode": "auto",
            "chosen_strategy": DEFAULT_MAPPING[prediction.scope],
            "predicted_scope": prediction.scope,
            "confidence": prediction.confidence,
        }

    def available(self) -> dict:
        return {
            "rag": True,
            "agentic": True,
            "rlm": self.settings.provider == "claude",
        }

    def run(
        self,
        request: ResearchRequest,
        *,
        confirmed: bool = False, decision: dict | None = None,
    ) -> dict:
        started = perf_counter()
        decision = decision or self.preview(request)
        routing_seconds = perf_counter() - started
        chosen = decision["chosen_strategy"]
        refused = decision.get("guardrail") is not None

        if not refused and not self.available()[chosen]:
            raise ValueError("Selected strategy is unavailable.")

        if chosen == "rlm" and not confirmed and not refused:
            raise PermissionError("Paid RLM requires confirmation.")

        s = self.settings

        if s.provider == "claude":
            if os.getenv("CLAUDE_PROVIDER") != "bedrock":
                raise ValueError("Live mode requires AWS Bedrock.")

            expected = "us.anthropic.claude-sonnet-4-5-20250929-v1:0"

            if os.getenv("BEDROCK_MODEL_ID") != expected:
                raise ValueError("Configure Claude Sonnet 4.5 on Bedrock.")


        config = StrategySettings(
            provider=s.provider,
            chunks=s.chunks,
            index_dir=s.index_dir,
            retrieval=request.retrieval or s.retrieval,
            top_k=request.top_k or s.top_k,
            max_llm_calls=s.max_llm_calls,
            max_total_tokens=s.max_total_tokens,
            max_seconds=s.max_seconds,
            rlm_preset=s.rlm_preset,
        )

        if s.corpus_mode == "fixture" and s.provider != "mock":
            raise ValueError("Fixture mode requires mock execution.")

        if s.provider == "mock" and config.retrieval != "bm25":
            raise ValueError("Mock mode supports BM25 retrieval only.")

        if chosen == "rlm" and s.corpus_mode != "canonical" and not refused:
            raise ValueError("RLM requires the canonical corpus.")

        # Only the authorized strategy can execute. A refused question gets no strategy at all:
        # route_and_run returns the guardrail refusal before looking one up.
        result = route_and_run(
            request.question,
            {} if refused else {chosen: build_strategies(config)[chosen]},
            config=self.config,
            force=chosen if chosen in STRATEGIES else "rag",
        )

        metadata = result.metadata()
        # Execution details are flattened into the top level below.
        metadata.pop("execution_details", None)

        if result.error:
            metadata["error"] = "Research execution failed."

        metadata["generation_context_ids"] = None
        metadata["retrieved_evidence_ids"] = None
        metadata["inspected_evidence_ids"] = None
        metadata["coverage"] = None
        metadata.update(result.execution_details)
        metadata["termination"] = result.status
        metadata["cited_evidence_ids"] = [
            chunk.chunk_id for chunk in result.response.citations
        ]
        metadata.update(decision)
        metadata["routing"] = decision
        metadata["router_seconds"] = routing_seconds
        metadata["total_seconds"] = perf_counter() - started
        metadata["requested_strategy"] = request.strategy
        metadata["top_k"] = config.top_k if chosen != "rlm" else None
        metadata["execution_limits"] = (
            {
                "max_llm_calls": config.max_llm_calls,
                "max_total_tokens": config.max_total_tokens,
                "max_seconds": config.max_seconds,
            }
            if chosen != "rlm" else None
        )
        metadata["provider"] = s.provider
        metadata["corpus_mode"] = s.corpus_mode
        metadata["retrieval"] = (
            config.retrieval if chosen != "rlm" else None
        )
        metadata["rlm_preset"] = (
            s.rlm_preset if chosen == "rlm" else None
        )

        return {
            "response": (
                result.response.model_copy(update={
                    "answer": "Research execution failed."
                })
                if result.error else result.response
            ),
            "research_status": result.status,
            "metadata": metadata,
            "error": result.error,
        }
