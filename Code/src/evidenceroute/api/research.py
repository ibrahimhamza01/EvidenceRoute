"""Application adapter for existing research strategies."""

from evidenceroute.api.schemas import ResearchRequest
from evidenceroute.api.settings import AppSettings
from evidenceroute.routing.integration import (
    DEFAULT_MAPPING,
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
        self.settings = settings
        self.router = load_router("logreg")
        self.config = RouterConfig()

    def preview(self, request: ResearchRequest) -> dict:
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
        confirmed: bool = False,
    ) -> dict:
        decision = self.preview(request)
        chosen = decision["chosen_strategy"]

        if not self.available()[chosen]:
            raise ValueError("Selected strategy is unavailable.")

        if chosen == "rlm" and not confirmed:
            raise PermissionError("Paid RLM requires confirmation.")

        s = self.settings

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

        strategies = build_strategies(config)

        # Only the authorized strategy can execute.
        result = route_and_run(
            request.question,
            {chosen: strategies[chosen]},
            config=self.config,
            force=chosen,
        )

        metadata = result.metadata()
        metadata["routing"] = decision
        metadata["provider"] = s.provider
        metadata["corpus_mode"] = s.corpus_mode
        metadata["retrieval"] = (
            config.retrieval if chosen != "rlm" else None
        )
        metadata["rlm_preset"] = (
            s.rlm_preset if chosen == "rlm" else None
        )

        return {
            "response": result.response,
            "research_status": result.status,
            "metadata": metadata,
            "error": result.error,
        }
