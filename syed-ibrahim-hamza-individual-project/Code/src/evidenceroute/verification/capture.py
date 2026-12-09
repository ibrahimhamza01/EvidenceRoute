"""Run Standard or Agentic RAG and save what verification needs, without changing strategy code.

A recording retriever keeps every result the strategy retrieved (Standard RAG puts all of them in the prompt),
and a recording LLM client keeps the raw model output, because Standard RAG replaces answers with invalid
citations by the abstention message.
"""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any

from evidenceroute.research.budget import BudgetExceededError
from evidenceroute.research.llm_client import LLMResult
from evidenceroute.research.prompts import SYSTEM_PROMPT
from evidenceroute.research.rlm.provider import estimate_input_tokens
from evidenceroute.research.standard_rag import BUDGET_ERROR_MESSAGE, SERVICE_ERROR_MESSAGE
from evidenceroute.retrieval.corpus import ChunkCorpus
from evidenceroute.schemas import ResearchResponse, RetrievalResult
from evidenceroute.verification.dataset import AnswerRecord, EvidenceRef, chunk_reference, make_answer_id
from evidenceroute.verification.provenance import text_sha256

AGREED_METHOD = "hybrid-rerank"
AGREED_RERANK_CANDIDATE_K = 20
DEFAULT_TOP_K = 5
CANONICAL_INDEX = Path("data/indexes/full-v1")  # built by `rlm.py build-index`; reused, never rebuilt here
# The project's Bedrock prices for Claude Sonnet 4.5 (Code/scripts/rlm.py RLM_*_USD_PER_MILLION).
INPUT_USD_PER_MILLION = 3.3
OUTPUT_USD_PER_MILLION = 16.5


class RecordingRetriever:
    def __init__(self, retriever):
        self.retriever = retriever
        self.results: list[RetrievalResult] = []

    def search(self, query, top_k=10, filters=None):
        results = self.retriever.search(query=query, top_k=top_k, filters=filters)
        self.results.extend(results or [])
        return results


class RecordingLLMClient:
    def __init__(self, client):
        self.client = client
        self.calls: list[tuple[str, LLMResult]] = []
        self.errors: list[str] = []

    def generate(self, prompt: str) -> LLMResult:
        try:
            result = self.client.generate(prompt)
        except Exception as exc:  # strategies turn client errors into fixed messages; keep the cause
            self.errors.append(f"{type(exc).__name__}: {exc}"[:300])
            raise
        self.calls.append((prompt, result))
        return result


def call_cost(input_tokens: int, output_tokens: int, *, input_price: float = INPUT_USD_PER_MILLION,
              output_price: float = OUTPUT_USD_PER_MILLION) -> float:
    return (input_tokens * input_price + output_tokens * output_price) / 1_000_000


class CostCappedLLMClient:
    """Refuse a call unless the ledger total plus this call's worst case stays within ``cap_usd``.

    The worst case is a conservative input estimate (bytes / 3) plus ``max_output_tokens``. Every call is
    appended to the JSONL ledger at once: its actual cost, or its worst case if it failed or had no usage.
    """

    def __init__(self, client, ledger: Path | str, cap_usd: float, *, max_output_tokens: int, label: str = "",
                 input_price: float = INPUT_USD_PER_MILLION, output_price: float = OUTPUT_USD_PER_MILLION):
        self.client, self.ledger, self.cap_usd = client, Path(ledger), cap_usd
        self.max_output_tokens, self.label = max_output_tokens, label
        self.prices = {"input_price": input_price, "output_price": output_price}

    def spent(self) -> float:
        if not self.ledger.is_file():
            return 0.0
        lines = self.ledger.read_text(encoding="utf-8").splitlines()
        return sum(json.loads(line)["cost_usd"] for line in lines if line.strip())

    def _log(self, **entry) -> None:
        self.ledger.parent.mkdir(parents=True, exist_ok=True)
        with self.ledger.open("a", encoding="utf-8") as stream:
            stream.write(json.dumps({"time": time.strftime("%Y-%m-%dT%H:%M:%S"), "label": self.label, **entry}) + "\n")

    def generate(self, prompt: str) -> LLMResult:
        worst = call_cost(estimate_input_tokens("", prompt), self.max_output_tokens, **self.prices)
        spent = self.spent()
        if spent + worst > self.cap_usd:
            raise BudgetExceededError(f"Cost cap: spent ${spent:.4f} + worst case ${worst:.4f} > ${self.cap_usd:.2f}")
        try:
            result = self.client.generate(prompt)
        except Exception as exc:
            self._log(status="error", error=type(exc).__name__, cost_usd=worst, cost_basis="worst_case")
            raise
        if isinstance(result.input_tokens, int) and isinstance(result.output_tokens, int):
            cost, basis = call_cost(result.input_tokens, result.output_tokens, **self.prices), "usage"
        else:
            cost, basis = worst, "worst_case"
        self._log(status="ok", model=result.model_name, input_tokens=result.input_tokens,
                  output_tokens=result.output_tokens, cost_usd=cost, cost_basis=basis)
        return result


def build_agreed_retriever(corpus: ChunkCorpus, *, method: str = AGREED_METHOD, embedder: str | None = None,
                           index_path: Path | str = CANONICAL_INDEX,
                           rerank_candidate_k: int = AGREED_RERANK_CANDIDATE_K) -> tuple[Any, dict]:
    """The team's retrieval (hybrid + bge reranker, candidate_k=20) from public parts, and its settings.

    The dense index at ``index_path`` must already exist and match the corpus; it is never built or rebuilt
    here. The hybrid retriever is assembled as ``retrieval.factory.build_hybrid_retriever`` does, without its
    ``ensure_index`` call.
    """

    from evidenceroute.retrieval import BM25Retriever, HybridConfig, HybridRetriever, RerankConfig

    if method == "bm25":
        return BM25Retriever(corpus), {"method": "bm25"}
    if method not in {"hybrid", "hybrid-rerank"}:
        raise ValueError(f"Unsupported retrieval method: {method}")
    from evidenceroute.retrieval.dense import DEFAULT_MODEL, DenseRetriever, HashingEmbedder, SentenceTransformerEmbedder

    if not Path(index_path).is_dir():
        raise FileNotFoundError(f"Dense index {index_path} not found; build it first (python Code/scripts/rlm.py build-index)")
    model = embedder or DEFAULT_MODEL
    encoder = HashingEmbedder() if model == "hashing" else SentenceTransformerEmbedder(model)
    dense = DenseRetriever(corpus, encoder, index_path=index_path)
    if not dense.is_current():
        dense.client.close()
        raise RuntimeError(f"Dense index {index_path} does not match this corpus and embedder; not rebuilding it")
    retriever = HybridRetriever({"bm25": BM25Retriever(corpus), "dense": dense}, None)
    settings = {"method": method, "embedder": encoder.model_id, "index_path": str(index_path),
                "hybrid": HybridConfig().model_dump(), "rerank": None}
    if method == "hybrid-rerank":
        from evidenceroute.retrieval.rerank import build_reranking_retriever

        config = RerankConfig(enabled=True, candidate_k=rerank_candidate_k)
        retriever = build_reranking_retriever(retriever, config)
        settings["rerank"] = config.model_dump()
    return retriever, settings


def is_test_run(settings: dict, live_llm: bool) -> bool:
    """Anything but a live model with the agreed retrieval is test data."""

    rerank = settings.get("rerank") or {}
    return (not live_llm or settings.get("method") != AGREED_METHOD or "hashing" in str(settings.get("embedder"))
            or rerank.get("candidate_k") != AGREED_RERANK_CANDIDATE_K)


def _usage(calls: list[tuple[str, LLMResult]], errors: list[str]) -> dict:
    input_tokens = sum(result.input_tokens or 0 for _, result in calls)
    output_tokens = sum(result.output_tokens or 0 for _, result in calls)
    return {
        "llm_calls": len(calls),
        "llm_errors": list(errors),
        "estimated_cost_usd": call_cost(input_tokens, output_tokens),
        "price_usd_per_million": {"input": INPUT_USD_PER_MILLION, "output": OUTPUT_USD_PER_MILLION},
        "input_tokens": sum(result.input_tokens or 0 for _, result in calls),
        "output_tokens": sum(result.output_tokens or 0 for _, result in calls),
        "usage_complete": all(isinstance(result.input_tokens, int) and isinstance(result.output_tokens, int)
                              for _, result in calls),
        "llm_latency_seconds": round(sum(result.latency_seconds for _, result in calls), 3),
    }


def _record(strategy, question, question_id, response: ResearchResponse, evidence, synthesis: LLMResult | None,
            client: RecordingLLMClient, settings, *, top_k, corpus_fingerprint, live_llm) -> AnswerRecord:
    raw = synthesis.text.strip() if synthesis is not None else None
    unique = list({result.chunk.chunk_id: result.chunk for result in evidence}.values())
    return AnswerRecord(
        answer_id=make_answer_id(strategy, question, response.answer, raw),
        question_id=question_id,
        question=question,
        strategy=strategy,
        model_name=synthesis.model_name if synthesis is not None else None,
        retrieval_settings={**settings, "top_k": top_k, "filters": None},
        answer=response.answer,
        raw_llm_output=raw,
        answer_replaced=raw is not None and raw != response.answer.strip(),
        cited_chunks=[chunk_reference(chunk) for chunk in response.citations],
        generation_evidence=[EvidenceRef(chunk_id=chunk.chunk_id, text_sha256=text_sha256(chunk.text))
                             for chunk in unique],
        corpus_fingerprint=corpus_fingerprint,
        usage={**_usage(client.calls, client.errors), "verification_status": response.verification_status},
        test_data=is_test_run(settings, live_llm),
        source=f"capture:{strategy}",
    )


def capture_standard_rag(question: str, retriever, llm_client, settings: dict, *, question_id: str | None = None,
                         top_k: int = DEFAULT_TOP_K, corpus_fingerprint: str | None = None,
                         live_llm: bool = False) -> AnswerRecord:
    from evidenceroute.research.pipeline import run_standard_rag

    recorder, client = RecordingRetriever(retriever), RecordingLLMClient(llm_client)
    response = run_standard_rag(question, recorder, client, top_k=top_k)
    synthesis = client.calls[-1][1] if client.calls else None
    return _record("rag", question, question_id, response, recorder.results, synthesis, client, settings,
                   top_k=top_k, corpus_fingerprint=corpus_fingerprint, live_llm=live_llm)


def capture_agentic_rag(question: str, corpus: ChunkCorpus, retriever, llm_client, settings: dict, *,
                        question_id: str | None = None, top_k: int = DEFAULT_TOP_K,
                        corpus_fingerprint: str | None = None, live_llm: bool = False) -> AnswerRecord:
    """Generation evidence is ``state["evidence"]``, all of which goes to the synthesis prompt."""

    from evidenceroute.research.agentic.tools import SECTools
    from evidenceroute.research.agentic.workflow import run_agentic_rag

    client = RecordingLLMClient(llm_client)
    state = run_agentic_rag(question, SECTools(list(corpus), retriever), client, top_k=top_k)
    response = ResearchResponse.model_validate(state["response"])
    evidence = [item if isinstance(item, RetrievalResult) else RetrievalResult.model_validate(item)
                for item in state.get("evidence", [])]
    synthesis = next((result for prompt, result in reversed(client.calls) if prompt.startswith(SYSTEM_PROMPT)), None)
    record = _record("agentic_rag", question, question_id, response, evidence, synthesis, client, settings,
                     top_k=top_k, corpus_fingerprint=corpus_fingerprint, live_llm=live_llm)
    record.usage["status"] = state.get("status")
    return record


def failure_reason(record: AnswerRecord) -> str | None:
    """Why a capture must not be kept: a client error (credentials, config, cost cap) or a fixed error answer."""

    if record.usage.get("llm_errors"):
        return "LLM call failed: " + "; ".join(record.usage["llm_errors"])
    if record.answer.strip() in {SERVICE_ERROR_MESSAGE, BUDGET_ERROR_MESSAGE}:
        return f"strategy returned an error message: {record.answer.strip()}"
    if record.usage.get("llm_calls", 0) == 0:
        return "no LLM call was made"
    return None
