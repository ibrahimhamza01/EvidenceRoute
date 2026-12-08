"""Convert each strategy's native output into a ``StrategyRecord`` (Issue #25).

The adapters only read attributes and dict keys, so they work with the objects from
#15 (Standard RAG, Agentic RAG) and #16 (RLM) without importing those branches. When
a strategy's output format changes, only its adapter needs updating.

Native formats these adapters target (checked against main after #21 and #28 merged, 2026-12-03):

* Standard RAG: ``run_standard_rag`` returns a ``ResearchResponse``; retrieved evidence
  is the ranked ``retriever.search`` result; cost arrives through ``metrics_callback``
  as ``RAGMetrics``.
* Agentic RAG: ``run_agentic_rag`` returns an ``AgentState`` dict with ``response``
  (dumped ``ResearchResponse``), ``evidence`` (``RetrievalResult`` list in the order it
  was gathered, not a ranking), ``status`` and ``budget`` (``ExecutionBudget.snapshot``).
* RLM: ``research.rlm.workflow.run_research`` returns a ``ResearchResult`` with
  ``.response`` (``ResearchResponse``) and ``.report``. The report is a dict that is also
  written to ``report_path``, so a record can be rebuilt from the saved JSON alone.
"""

from __future__ import annotations

import re
from collections.abc import Sequence
from typing import Any

from evidenceroute.evaluation.strategy_records import CitedChunk, CostInfo, RoutingInfo, StrategyRecord

# Fixed messages from evidenceroute.research.standard_rag (copied, not imported, so this
# module stays importable on main before #15 is merged).
RAG_ABSTENTION_MESSAGE = "Insufficient evidence in the supplied SEC filings to answer this question."
RAG_BUDGET_MESSAGE = "Unable to complete research because the execution budget has been exhausted."
RAG_SERVICE_MESSAGE = "Unable to generate an answer because the language model service is temporarily unavailable."
RAG_RETRIEVAL_ERROR_MESSAGE = "Unable to retrieve SEC evidence at this time."

ERROR_STATUSES = {
    "retrieval_error", "generation_error", "llm_error", "budget_exhausted", "error", "unsupported",
}

# Phrases that signal a deliberate refusal to answer. Kept short and conservative: the
# judge's abstention label overrides this rule when judge output is available.
_ABSTENTION_PATTERNS = [
    re.compile(p, re.IGNORECASE)
    for p in (
        r"^insufficient evidence\b",
        r"\binsufficient evidence (?:in|to)\b",
        r"\b(?:cannot|can't|unable to) (?:be )?(?:determine|answer|find|identify|confirm)",
        r"\bnot (?:disclosed|reported|available) in the (?:supplied |provided )?(?:sec )?filings\b",
        r"\bthe (?:filings|corpus|documents) do(?:es)? not (?:contain|disclose|report|include)\b",
        r"\bno (?:filer|company|filing) in the (?:corpus|collection|filings)\b",
    )
]


def detect_abstention(answer: str, status: str | None = None, *, has_citations: bool | None = None) -> bool:
    """Rule-based abstention flag from the final answer text and strategy status.

    Error messages (budget, service, retrieval) are failures, not abstentions. Refusal
    phrases count only in the opening paragraph, and not when the answer cites evidence:
    substantive answers often say a filing does not disclose something for one company.
    """
    text = (answer or "").strip()
    if text in {RAG_BUDGET_MESSAGE, RAG_SERVICE_MESSAGE, RAG_RETRIEVAL_ERROR_MESSAGE}:
        return False
    if status in {"no_evidence", "abstained", "insufficient_evidence"}:
        return True
    if text == RAG_ABSTENTION_MESSAGE or not text or _ABSTENTION_PATTERNS[0].search(text):
        return True
    if has_citations:
        return False
    opening = text.split("\n\n", 1)[0][:400]
    return any(p.search(opening) for p in _ABSTENTION_PATTERNS)


def _get(obj: Any, name: str, default: Any = None) -> Any:
    if obj is None:
        return default
    if isinstance(obj, dict):
        return obj.get(name, default)
    return getattr(obj, name, default)


def _chunk_of(item: Any) -> Any:
    """Accept a Chunk, a RetrievalResult, an EvidenceRef or their dict forms."""
    chunk = _get(item, "chunk")
    return chunk if chunk is not None else item


def cited_from(citations: Sequence[Any] | None) -> list[CitedChunk]:
    out: list[CitedChunk] = []
    seen: set[str] = set()
    for item in citations or []:
        chunk = _chunk_of(item)
        chunk_id = _get(chunk, "chunk_id")
        if not chunk_id or chunk_id in seen:
            continue
        seen.add(chunk_id)
        out.append(CitedChunk(
            chunk_id=chunk_id,
            document_id=_get(chunk, "document_id"),
            ticker=_get(chunk, "ticker"),
            fiscal_year=_get(chunk, "fiscal_year"),
            source_url=_get(chunk, "source_url"),
        ))
    return out


def chunk_ids_from(items: Sequence[Any] | None) -> list[str]:
    ids = []
    for item in items or []:
        if isinstance(item, str):
            ids.append(item)
            continue
        chunk_id = _get(_chunk_of(item), "chunk_id")
        if chunk_id:
            ids.append(chunk_id)
    return list(dict.fromkeys(ids))


def _int_or_none(value: Any) -> int | None:
    return value if type(value) is int and value >= 0 else None


def _base(
    *, run_id: str, question_id: str, strategy: str, retrieval_config: str, provider: str,
    model: str | None, routing: RoutingInfo | None, runner_filters: dict | None,
    raw_trace_path: str | None, created_at: str | None, git_sha: str | None,
) -> dict:
    if routing is None:
        system = strategy
    else:
        system = "routed_oracle" if routing.mode == "oracle" else "routed_predicted"
    return dict(
        run_id=run_id, question_id=question_id, system=system, strategy=strategy,
        retrieval_config=retrieval_config, provider=provider, model=model, routing=routing,
        runner_filters=runner_filters, raw_trace_path=raw_trace_path, created_at=created_at,
        git_sha=git_sha,
    )


def from_standard_rag(
    response: Any, *, retrieved: Sequence[Any], metrics: Any, question_id: str, run_id: str,
    retrieval_config: str, provider: str, model: str | None = None,
    routing: RoutingInfo | None = None, runner_filters: dict | None = None,
    raw_trace_path: str | None = None, created_at: str | None = None, git_sha: str | None = None,
) -> StrategyRecord:
    """``response``: ResearchResponse; ``retrieved``: ranked search results; ``metrics``: RAGMetrics."""
    answer = _get(response, "answer", "") or ""
    status = _get(metrics, "status") or "success"
    input_tokens = _int_or_none(_get(metrics, "input_tokens"))
    output_tokens = _int_or_none(_get(metrics, "output_tokens"))
    llm_calls = _int_or_none(_get(metrics, "llm_calls"))
    usage_complete = not (llm_calls and (input_tokens is None or output_tokens is None))
    return StrategyRecord(
        **_base(run_id=run_id, question_id=question_id, strategy="rag", retrieval_config=retrieval_config,
                provider=provider, model=model or _get(metrics, "model_name"), routing=routing,
                runner_filters=runner_filters, raw_trace_path=raw_trace_path, created_at=created_at,
                git_sha=git_sha),
        status=status,
        answer=answer,
        abstained=detect_abstention(answer, status, has_citations=bool(_get(response, "citations"))),
        retrieved_chunk_ids=chunk_ids_from(retrieved),
        retrieval_ranked=True,
        cited=cited_from(_get(response, "citations")),
        cost=CostInfo(
            latency_seconds=_get(metrics, "total_seconds"),
            llm_calls=llm_calls,
            input_tokens=input_tokens,
            output_tokens=output_tokens,
            total_tokens=_int_or_none(_get(metrics, "total_tokens")),
            usage_complete=usage_complete,
        ),
        error=None if status not in ERROR_STATUSES else status,
    )


def from_agentic_state(
    state: dict, *, question_id: str, run_id: str, retrieval_config: str, provider: str,
    model: str | None = None, latency_seconds: float | None = None,
    routing: RoutingInfo | None = None, runner_filters: dict | None = None,
    raw_trace_path: str | None = None, created_at: str | None = None, git_sha: str | None = None,
) -> StrategyRecord:
    """``state``: the AgentState dict returned by ``run_agentic_rag``."""
    response = state.get("response") or {}
    answer = _get(response, "answer", state.get("answer", "")) or ""
    status = state.get("status") or "unknown"
    budget = state.get("budget") or {}
    return StrategyRecord(
        **_base(run_id=run_id, question_id=question_id, strategy="agentic", retrieval_config=retrieval_config,
                provider=provider, model=model, routing=routing, runner_filters=runner_filters,
                raw_trace_path=raw_trace_path, created_at=created_at, git_sha=git_sha),
        status=status,
        answer=answer,
        abstained=detect_abstention(answer, status, has_citations=bool(_get(response, "citations"))),
        retrieved_chunk_ids=chunk_ids_from(state.get("evidence")),
        retrieval_ranked=False,  # evidence accumulates per task; its order is not a ranking
        cited=cited_from(_get(response, "citations")),
        cost=CostInfo(
            latency_seconds=latency_seconds if latency_seconds is not None else budget.get("elapsed_seconds"),
            llm_calls=_int_or_none(budget.get("llm_calls")),
            input_tokens=_int_or_none(budget.get("input_tokens")),
            output_tokens=_int_or_none(budget.get("output_tokens")),
            total_tokens=_int_or_none(budget.get("total_tokens")),
            usage_complete=bool(budget.get("usage_complete", False)),
        ),
        error=None if status not in ERROR_STATUSES else status,
    )


def from_rlm_report(
    report: dict, *, run_id: str, provider: str, response: Any = None, question_id: str | None = None,
    retrieval_config: str | None = None, routing: RoutingInfo | None = None,
    runner_filters: dict | None = None, raw_trace_path: str | None = None,
    created_at: str | None = None, git_sha: str | None = None,
) -> StrategyRecord:
    """``report``: the dict ``run_research`` returns and saves; ``response`` adds chunk metadata.

    Status: ``failed`` when the run reported errors and used no tokens (the model never
    answered), ``insufficient_evidence`` when no filing matched the question's scope,
    ``incomplete_<reason>`` when a budget stopped the run early (the partial answer is
    still scored), otherwise ``success``. ``error`` carries the first reported run error.
    """
    answer = (_get(response, "answer") if response is not None else None) or report.get("answer") or ""
    assigned = (report.get("scope") or {}).get("assigned_documents") or []
    stopped = (report.get("incomplete") or {}).get("stopped_reason")
    if report.get("errors") and not report.get("total_tokens"):
        status = "failed"  # the model never answered (for example aws_authentication)
    elif not assigned:
        status = "insufficient_evidence"
    elif stopped:
        status = f"incomplete_{stopped}"
    else:
        status = "success"
    errors = report.get("errors") or []

    citations = _get(response, "citations") if response is not None else None
    cited = cited_from(citations) if citations is not None else [
        CitedChunk(chunk_id=c) for c in dict.fromkeys(report.get("citation_ids") or []) if c
    ]
    input_tokens = _int_or_none(report.get("input_tokens"))
    output_tokens = _int_or_none(report.get("output_tokens"))
    return StrategyRecord(
        **_base(run_id=run_id, question_id=question_id or report["question_id"], strategy="rlm",
                retrieval_config=retrieval_config or report.get("retrieval_mode") or "unknown",
                provider=provider, model=report.get("model_name"), routing=routing,
                runner_filters=runner_filters, raw_trace_path=raw_trace_path, created_at=created_at,
                git_sha=git_sha),
        status=status,
        answer=answer,
        abstained=detect_abstention(answer, status, has_citations=bool(cited)),
        # Chunks the recursive analysis actually read; RLM has no single ranked list.
        retrieved_chunk_ids=list(report.get("inspected_evidence_ids") or []),
        retrieval_ranked=False,
        cited=cited,
        cost=CostInfo(
            latency_seconds=report.get("latency_seconds"),
            llm_calls=_int_or_none(report.get("provider_attempts")),
            input_tokens=input_tokens,
            output_tokens=output_tokens,
            total_tokens=_int_or_none(report.get("total_tokens")),
            usage_complete=not report.get("unknown_usage_attempts"),
        ),
        error=str(errors[0]) if errors else None,
    )


def from_rlm_result(result: Any, **kwargs: Any) -> StrategyRecord:
    """``result``: the ``ResearchResult`` returned by ``run_research``."""
    return from_rlm_report(_get(result, "report"), response=_get(result, "response"), **kwargs)
