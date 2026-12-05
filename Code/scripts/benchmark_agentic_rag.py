"""Evaluate agentic evidence retrieval against reviewed SEC labels."""

import argparse
import json
import time
from pathlib import Path

from benchmark_standard_rag import (
    load_questions,
    DEFAULT_CORPUS,
    DEFAULT_QUESTIONS,
    DEFAULT_GOLD,
)

from evidenceroute.evaluation.metrics import (
    recall_at_k,
    full_coverage_at_k,
)

from evidenceroute.research.agentic.offline import OfflineAgentLLM
from evidenceroute.research.agentic.tools import SECTools
from evidenceroute.research.agentic.workflow import run_agentic_rag
from evidenceroute.research.claude_client import ClaudeClient
from evidenceroute.research.budget import ExecutionLimits
from evidenceroute.research.retriever import (
    build_research_retriever,
    DEFAULT_RERANK_CANDIDATES,
    RETRIEVAL_METHODS,
)
from evidenceroute.retrieval import load_chunks


def evaluate(tools, questions, provider="mock", top_k=5):
    rows = []

    for item in questions:
        question = item["question"]

        client = (
            OfflineAgentLLM(question)
            if provider == "mock"
            else ClaudeClient()
        )

        start = time.perf_counter()

        state = run_agentic_rag(
            question,
            tools,
            client,
            top_k=top_k,
            limits=ExecutionLimits(),
        )

        ids = list(dict.fromkeys(
            result.chunk.chunk_id
            for result in state.get("evidence", [])
        ))

        groups = item["gold_groups"]
        k = max(1, len(ids))

        rows.append({
            "question_id": item["question_id"],
            "scope": item["scope"],
            "status": state["status"],
            "evidence_recall": recall_at_k(groups, ids, k),
            "full_coverage": full_coverage_at_k(groups, ids, k),
            "evidence_count": len(ids),
            "retrieved_chunk_ids": ids,
            "citation_count": len(state["response"]["citations"]),
            "tool_calls": state.get("tool_calls", 0),
            "llm_calls": state["budget"]["llm_calls"],
            "budget": state["budget"],
            "latency_ms": (time.perf_counter() - start) * 1000,
        })

    if not rows:
        raise ValueError("No eligible questions")

    n = len(rows)

    return {
        "questions_evaluated": n,
        "provider": provider,
        "top_k_per_task": top_k,
        "mean_evidence_recall": sum(
            r["evidence_recall"] for r in rows
        ) / n,
        "full_coverage_rate": sum(
            r["full_coverage"] for r in rows
        ) / n,
        "mean_evidence_count": sum(
            r["evidence_count"] for r in rows
        ) / n,
        "mean_latency_ms": sum(
            r["latency_ms"] for r in rows
        ) / n,
        "mean_tool_calls": sum(
            r["tool_calls"] for r in rows
        ) / n,
        "mean_llm_calls": sum(
            r["llm_calls"] for r in rows
        ) / n,
        "results": rows,
    }


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)

    parser.add_argument(
        "--questions", type=Path, default=DEFAULT_QUESTIONS
    )
    parser.add_argument(
        "--gold", type=Path, default=DEFAULT_GOLD
    )
    parser.add_argument(
        "--chunks", type=Path, default=DEFAULT_CORPUS
    )
    parser.add_argument(
        "--split",
        choices=["dev", "heldout", "all"],
        default="dev",
    )
    parser.add_argument(
        "--provider",
        choices=["mock", "claude"],
        default="mock",
    )
    parser.add_argument(
        "--retrieval",
        choices=RETRIEVAL_METHODS,
        default="bm25",
    )
    parser.add_argument(
        "--rerank-candidates", type=int, default=DEFAULT_RERANK_CANDIDATES,
        help="Hybrid candidates the cross-encoder rescores (hybrid-rerank only).",
    )
    parser.add_argument("--top-k", type=int, default=5)
    parser.add_argument("--limit", type=int)
    parser.add_argument(
        "--output", type=Path,
        default=Path("/tmp/agentic_benchmark_results.json"),
    )

    args = parser.parse_args(argv)

    if args.limit is not None and args.limit < 1:
        parser.error("--limit must be positive")

    if args.provider == "claude" and args.limit is None:
        parser.error(
            "Live Claude evaluation requires an explicit --limit"
        )

    questions = load_questions(
        args.questions,
        args.gold,
        args.split,
    )

    if args.limit is not None:
        questions = questions[:args.limit]

    corpus = load_chunks(args.chunks)
    corpus_ids = {chunk.chunk_id for chunk in corpus}

    missing = {
        chunk_id
        for question in questions
        for group in question["gold_groups"].values()
        for chunk_id in group
        if chunk_id not in corpus_ids
    }

    if missing:
        raise ValueError(
            f"{len(missing)} gold chunk IDs missing from corpus"
        )

    tools = SECTools(
        corpus,
        build_research_retriever(
            corpus, args.retrieval,
            rerank_candidates=args.rerank_candidates,
        ),
    )

    report = evaluate(
        tools,
        questions,
        provider=args.provider,
        top_k=args.top_k,
    )

    report["split"] = args.split
    report["retrieval"] = args.retrieval
    report["corpus_chunks"] = len(corpus)

    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(report, indent=2) + "\n"
    )

    print(json.dumps({
        key: value
        for key, value in report.items()
        if key != "results"
    }, indent=2))

    print("Full results:", args.output)

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
