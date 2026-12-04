"""Execute bounded agentic research against SEC filings."""

import argparse
import json
from pathlib import Path

from evidenceroute.research.config import AgenticRAGConfig
from evidenceroute.research.budget import ExecutionLimits
from evidenceroute.research.claude_client import ClaudeClient
from evidenceroute.research.retriever import (
    build_research_retriever,
    DEFAULT_RERANK_CANDIDATES,
    RETRIEVAL_METHODS,
)
from evidenceroute.research.agentic.offline import OfflineAgentLLM
from evidenceroute.research.agentic.tools import SECTools
from evidenceroute.research.agentic.workflow import run_agentic_rag
from evidenceroute.retrieval import load_chunks


ROOT = Path(__file__).resolve().parents[2]


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)

    parser.add_argument("--question", required=True)

    parser.add_argument(
        "--chunks", type=Path,
        default=ROOT / "data/processed/full-v1/chunks.parquet",
    )

    parser.add_argument(
        "--retrieval",
        choices=RETRIEVAL_METHODS,
        default="bm25",
    )

    parser.add_argument(
        "--embedder",
        default="BAAI/bge-small-en-v1.5",
    )

    parser.add_argument(
        "--index-dir", type=Path,
        default=ROOT / "data/indexes/full-v1",
    )

    parser.add_argument("--rebuild-index", action="store_true")
    parser.add_argument(
        "--rerank-candidates", type=int, default=DEFAULT_RERANK_CANDIDATES,
        help="Hybrid candidates the cross-encoder rescores (hybrid-rerank only).",
    )

    parser.add_argument(
        "--provider",
        choices=["mock", "claude"],
        default="mock",
    )

    parser.add_argument("--ticker", action="append")
    parser.add_argument("--year", type=int, action="append")
    parser.add_argument("--top-k", type=int, default=5)
    parser.add_argument("--max-rounds", type=int, default=3)
    parser.add_argument("--max-tool-calls", type=int, default=24)
    parser.add_argument("--max-llm-calls", type=int, default=8)
    parser.add_argument("--max-total-tokens", type=int, default=32000)
    parser.add_argument("--max-execution-seconds", type=float, default=180)
    parser.add_argument("--llm-timeout-seconds", type=float, default=60)
    parser.add_argument("--max-output-tokens", type=int, default=2048)
    parser.add_argument("--llm-max-retries", type=int, default=1)
    parser.add_argument("--output", type=Path)

    args = parser.parse_args(argv)

    config = AgenticRAGConfig(
        corpus_path=args.chunks,
        retrieval_method=args.retrieval,
        rerank_candidates=args.rerank_candidates,
        embedder_name=args.embedder,
        index_dir=args.index_dir,
        rebuild_index=args.rebuild_index,
        llm_provider=args.provider,
        tickers=args.ticker,
        fiscal_years=args.year,
        top_k=args.top_k,
        max_rounds=args.max_rounds,
        max_tool_calls=args.max_tool_calls,
        max_llm_calls=args.max_llm_calls,
        max_total_tokens=args.max_total_tokens,
        max_execution_seconds=args.max_execution_seconds,
        llm_timeout_seconds=args.llm_timeout_seconds,
        max_output_tokens=args.max_output_tokens,
        llm_max_retries=args.llm_max_retries,
    )

    corpus = load_chunks(config.corpus_path)

    # Apply explicit user constraints to the searchable corpus.
    filters = config.build_filters()

    if filters is not None:
        corpus = [
            chunk for chunk in corpus
            if filters.matches(chunk)
        ]

    if not corpus:
        parser.error("No corpus chunks match the requested filters")

    # Filtered corpora must not reuse an incompatible dense index.
    if filters is not None and config.retrieval_method != "bm25":
        parser.error(
            "Explicit ticker/year filters currently require BM25. "
            "For hybrid retrieval, specify scope in the question."
        )

    retriever = build_research_retriever(
        corpus,
        config.retrieval_method,
        embedder_name=config.embedder_name,
        index_dir=config.index_dir,
        rebuild=config.rebuild_index,
        rerank_candidates=config.rerank_candidates,
    )

    tools = SECTools(corpus, retriever)

    if args.provider == "mock":
        client = OfflineAgentLLM(
            args.question,
            args.ticker,
            args.year,
        )
    else:
        client = ClaudeClient(
            timeout_seconds=config.llm_timeout_seconds,
            max_tokens=config.max_output_tokens,
            max_retries=config.llm_max_retries,
        )

    state = run_agentic_rag(
        args.question,
        tools,
        client,
        top_k=config.top_k,
        max_rounds=config.max_rounds,
        max_tool_calls=config.max_tool_calls,
        limits=ExecutionLimits(
            max_llm_calls=config.max_llm_calls,
            max_total_tokens=config.max_total_tokens,
            max_seconds=config.max_execution_seconds,
        ),
    )

    report = {
        "response": state["response"],
        "status": state["status"],
        "provider": args.provider,
        "retrieval": args.retrieval,
        "corpus_chunks": len(corpus),
        "plan": (
            state["plan"].model_dump(mode="json")
            if state.get("plan") else None
        ),
        "completed_tasks": state.get("completed_tasks", []),
        "missing_tasks": state.get("missing_tasks", []),
        "research_rounds": state.get("iteration", 0),
        "tool_calls": state.get("tool_calls", 0),
        "evidence_count": len(state.get("evidence", [])),
        "retrieved_chunk_ids": [
            result.chunk.chunk_id
            for result in state.get("evidence", [])
        ],
        "errors": state.get("errors", []),
        "budget": state.get("budget", {}),
        "trace": state.get("trace", []),
    }

    output = json.dumps(report, indent=2)

    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(output + "\n")

    print(output)

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
