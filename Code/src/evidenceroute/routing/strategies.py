"""Build the real router and strategy functions used by ``route_and_run`` (Issue #24).

Every heavy import happens inside a function, so only the chosen strategy's
dependencies load. Strategy internals are called through their public entry points:

* Standard RAG: ``research.pipeline.run_standard_rag`` (#15)
* Agentic RAG: ``research.agentic.workflow.run_agentic_rag`` (#15)
* RLM: ``Code/scripts/rlm.py run`` (#16), read back from its ``report.json``
"""

from __future__ import annotations

import csv
import json
import os
import subprocess
import sys
import uuid
from dataclasses import asdict, dataclass
from functools import lru_cache
from pathlib import Path

from evidenceroute.routing.integration import StrategyFn, StrategyOutput

ROOT = Path(__file__).resolve().parents[4]
DEFAULT_QUESTIONS = ROOT / "data/benchmark/questions.csv"
DEFAULT_CHUNKS = ROOT / "data/processed/full-v1/chunks.parquet"
DEFAULT_INDEX = ROOT / "data/indexes/full-v1"
DEFAULT_TRANSFORMER = ROOT / "data/models/routing_transformer/seed_42"
RLM_SCRIPT = ROOT / "Code/scripts/rlm.py"
RLM_RUNS = ROOT / ".rlm-runs"


# ---------------------------------------------------------------- routers

def load_router(kind: str = "logreg", *, questions: Path = DEFAULT_QUESTIONS,
                transformer_dir: Path = DEFAULT_TRANSFORMER):
    """Return a router with ``predict(question) -> RouterResult``.

    ``logreg`` / ``naive_bayes``: retrained on the 44 benchmark dev questions with seed 42,
    which reproduces the #18 models exactly (training takes milliseconds).
    ``transformer``: loads a saved DistilBERT router from #23 (``data/models``, not in Git).
    """
    if kind in ("logreg", "naive_bayes"):
        from evidenceroute.routing.baselines import BaselineRouter

        with open(questions, encoding="utf-8", newline="") as f:
            dev = [r for r in csv.DictReader(f) if r["eval_split"] == "dev"]
        return BaselineRouter(kind).fit([r["question"] for r in dev], [r["scope"] for r in dev])
    if kind == "transformer":
        from evidenceroute.routing.transformer import TransformerRouter

        if not Path(transformer_dir).exists():
            raise FileNotFoundError(f"No transformer router at {transformer_dir}; train it with "
                                    "Code/scripts/train_transformer_router.py first.")
        return TransformerRouter.load(Path(transformer_dir))
    raise ValueError(f"Unknown router {kind!r}; use logreg, naive_bayes or transformer.")


# ------------------------------------------------------------- strategies

@dataclass(frozen=True)
class StrategySettings:
    """Shared settings. Budget defaults match the #15 CLIs."""

    provider: str = "mock"                 # mock | claude
    chunks: Path = DEFAULT_CHUNKS
    index_dir: Path = DEFAULT_INDEX
    retrieval: str = "bm25"
    top_k: int = 5
    max_llm_calls: int = 8
    max_total_tokens: int = 32000
    max_seconds: float = 180.0
    llm_timeout_seconds: float = 60.0
    max_output_tokens: int = 2048
    llm_max_retries: int = 1
    max_rounds: int = 3                    # agentic only
    max_tool_calls: int = 24               # agentic only
    rlm_preset: str = "standard"           # rlm only: standard | corpus | large


@lru_cache(maxsize=4)
def _corpus(chunks: Path):
    from evidenceroute.retrieval import load_chunks

    return load_chunks(chunks)


@lru_cache(maxsize=4)
def _retriever(chunks: Path, method: str, index_dir: Path):
    from evidenceroute.research.retriever import build_research_retriever

    return build_research_retriever(_corpus(chunks), method, index_dir=index_dir)


def _limits(s: StrategySettings):
    from evidenceroute.research.budget import ExecutionLimits

    return ExecutionLimits(max_llm_calls=s.max_llm_calls, max_total_tokens=s.max_total_tokens,
                           max_seconds=s.max_seconds)


def _claude(s: StrategySettings):
    from evidenceroute.research.claude_client import ClaudeClient

    return ClaudeClient(timeout_seconds=s.llm_timeout_seconds, max_tokens=s.max_output_tokens,
                        max_retries=s.llm_max_retries)


def rag_strategy(s: StrategySettings) -> StrategyFn:
    def run(question: str) -> StrategyOutput:
        from evidenceroute.research.budget import BudgetedLLMClient, ExecutionBudget
        from evidenceroute.research.pipeline import run_standard_rag

        if s.provider == "claude":
            llm = _claude(s)
        else:
            scripts = str(ROOT / "Code/scripts")
            if scripts not in sys.path:
                sys.path.insert(0, scripts)
            from run_standard_rag import MockCitingLLM

            llm = MockCitingLLM()
        # Build (or load) the retriever before the budget starts, so a one-time index build or
        # model download is not counted against the research time limit.
        retriever = _retriever(s.chunks, s.retrieval, s.index_dir)
        budget = ExecutionBudget(_limits(s))
        metrics = []
        retrieved = []
        response = run_standard_rag(question, retriever, BudgetedLLMClient(llm, budget), top_k=s.top_k,
                                    metrics_callback=metrics.append,
                                    evidence_callback=retrieved.extend)
        status = metrics[0].status if metrics else "success"
        known = budget.usage_complete  # False when the LLM did not report token usage (e.g. mock)
        return StrategyOutput(response=response, status=status, llm_calls=budget.llm_calls,
                              input_tokens=budget.input_tokens if known else None,
                              output_tokens=budget.output_tokens if known else None,
                              execution_details={
                                  "retrieved_evidence_ids": [
                                      r.chunk.chunk_id for r in retrieved
                                  ],
                                  "rag_metrics": (
                                      asdict(metrics[0]) if metrics else None
                                  ),
                              })

    return run


def agentic_strategy(s: StrategySettings) -> StrategyFn:
    def run(question: str) -> StrategyOutput:
        from evidenceroute.research.agentic.tools import SECTools
        from evidenceroute.research.agentic.workflow import run_agentic_rag
        from evidenceroute.schemas import ResearchResponse

        if s.provider == "claude":
            llm = _claude(s)
        else:
            from evidenceroute.research.agentic.offline import OfflineAgentLLM

            llm = OfflineAgentLLM(question)
        tools = SECTools(_corpus(s.chunks), _retriever(s.chunks, s.retrieval, s.index_dir))
        state = run_agentic_rag(question, tools, llm, top_k=s.top_k, max_rounds=s.max_rounds,
                                max_tool_calls=s.max_tool_calls, limits=_limits(s))
        if "response" not in state:
            raise RuntimeError(f"agentic run ended with status {state.get('status')!r} and no response")
        budget = state.get("budget") or {}
        known = budget.get("usage_complete", False)  # False when token usage was not reported
        return StrategyOutput(response=ResearchResponse.model_validate(state["response"]),
                              status=state.get("status") or "success", llm_calls=budget.get("llm_calls"),
                              input_tokens=budget.get("input_tokens") if known else None,
                              output_tokens=budget.get("output_tokens") if known else None,
                              execution_details={
                                  "retrieved_evidence_ids": [
                                      r.chunk.chunk_id
                                      for r in state.get("evidence", [])
                                  ],
                                  "research_plan": (
                                      state["plan"].model_dump(mode="json")
                                      if state.get("plan") else None
                                  ),
                                  "completed_tasks": state.get("completed_tasks"),
                                  "missing_tasks": state.get("missing_tasks"),
                                  "task_evidence": state.get("task_evidence"),
                                  "task_attempts": state.get("task_attempts"),
                                  "tool_calls": state.get("tool_calls"),
                                  "iterations": state.get("iteration"),
                                  "trace": state.get("trace"),
                                  "errors": state.get("errors"),
                              })

    return run


def rlm_strategy(s: StrategySettings) -> StrategyFn:
    """Runs ``rlm.py run`` (paid Bedrock calls) and reads back its ``report.json``."""

    def run(question: str) -> StrategyOutput:
        from evidenceroute.schemas import ResearchResponse

        if s.provider != "claude":
            raise RuntimeError("RLM has no mock mode; use --provider claude (paid Bedrock calls).")
        run_id = f"ask-{uuid.uuid4().hex[:12]}"
        # rlm.py streams its progress to stdout; send it to stderr so `ask.py --json` stays valid JSON.
        code = subprocess.call([sys.executable, str(RLM_SCRIPT), "run", s.rlm_preset, run_id, question],
                               cwd=ROOT, env=os.environ.copy(), stdout=sys.stderr)
        report_path = RLM_RUNS / run_id / "report.json"
        if not report_path.exists():
            raise RuntimeError(f"rlm.py exited with code {code} and wrote no report")
        report = json.loads(report_path.read_text(encoding="utf-8"))
        if code != 0 and not report.get("incomplete"):
            raise RuntimeError(f"RLM subprocess failed with exit code {code}")
        return rlm_output_from_report(report, question, s.chunks)

    return run


def rlm_output_from_report(report: dict, question: str, chunks: Path = DEFAULT_CHUNKS) -> StrategyOutput:
    """Rebuild a ``ResearchResponse`` from an RLM report, restoring full cited chunks."""
    from evidenceroute.schemas import ResearchResponse

    ids = list(dict.fromkeys(report.get("citation_ids") or []))
    by_id = {c.chunk_id: c for c in _corpus(chunks)} if ids else {}
    missing = [i for i in ids if i not in by_id]
    if missing:
        raise RuntimeError(f"RLM cited chunks not in the corpus: {missing[:5]}")
    stopped = (report.get("incomplete") or {}).get("stopped_reason")
    response = ResearchResponse(question=question, answer=report.get("answer") or "", strategy="rlm",
                                citations=[by_id[i] for i in ids],
                                verification_status=report.get("verification_status") or "not_checked")
    return StrategyOutput(response=response, status=f"incomplete_{stopped}" if stopped else "success",
                          llm_calls=report.get("provider_attempts"), input_tokens=report.get("input_tokens"),
                          output_tokens=report.get("output_tokens"), cost_usd=report.get("approximate_cost_usd"),
                          execution_details={
                              "coverage": report.get("coverage"),
                              "inspected_evidence_ids": report.get(
                                  "inspected_evidence_ids"
                              ),
                              "incomplete": report.get("incomplete"),
                              "provider_attempts": report.get("provider_attempts"),
                              "corpus_operations": report.get("corpus_operations"),
                          })


def build_strategies(settings: StrategySettings) -> dict[str, StrategyFn]:
    return {"rag": rag_strategy(settings), "agentic": agentic_strategy(settings), "rlm": rlm_strategy(settings)}

