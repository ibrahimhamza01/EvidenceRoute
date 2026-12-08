"""Ask EvidenceRoute a question: route it by scope, run the matching strategy, print a cited answer (Issue #24).

    # Offline (no paid calls). RLM has no mock mode, so force rag or agentic, or let auto pick them.
    PYTHONPATH=Code/src python Code/scripts/ask.py --question "What was Apple's FY2023 revenue?"

    # Live with Claude Sonnet 4.5 on Bedrock (paid). Needs the same AWS setup as the #15/#16 CLIs.
    PYTHONPATH=Code/src python Code/scripts/ask.py --provider claude --question "..."

    # Force a strategy (oracle routing for evaluation)
    PYTHONPATH=Code/src python Code/scripts/ask.py --strategy agentic --question "..."

Default mapping: simple -> rag, multi_source -> agentic, corpus_wide -> rlm.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from evidenceroute.research.retriever import RETRIEVAL_METHODS
from evidenceroute.routing.integration import DEFAULT_MAPPING, STRATEGIES, RouterConfig, route_and_run
from evidenceroute.routing.strategies import (
    DEFAULT_CHUNKS, DEFAULT_INDEX, DEFAULT_TRANSFORMER, StrategySettings, build_strategies, load_router,
)


def parse_mapping(values: list[str] | None) -> dict[str, str]:
    mapping = dict(DEFAULT_MAPPING)
    for item in values or []:
        scope, _, strategy = item.partition("=")
        if scope not in DEFAULT_MAPPING or strategy not in STRATEGIES:
            raise argparse.ArgumentTypeError(f"--map expects SCOPE=STRATEGY, got {item!r}")
        mapping[scope] = strategy
    return mapping


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--question", required=True)
    p.add_argument("--strategy", choices=["auto", *STRATEGIES], default="auto",
                   help="auto routes by predicted scope; any other value forces that strategy")
    p.add_argument("--provider", choices=["mock", "claude"], default="mock")
    p.add_argument("--router", choices=["logreg", "naive_bayes", "transformer"], default="logreg")
    p.add_argument("--transformer-dir", type=Path, default=DEFAULT_TRANSFORMER)
    p.add_argument("--map", action="append", metavar="SCOPE=STRATEGY",
                   help="override the mapping, e.g. --map corpus_wide=agentic (repeatable)")
    p.add_argument("--confidence-threshold", type=float,
                   help="below this router confidence, use --fallback-strategy (off by default)")
    p.add_argument("--fallback-strategy", choices=STRATEGIES, default="agentic")
    p.add_argument("--fallback-on-error", action="store_true",
                   help="if the chosen strategy fails, run --fallback-strategy and record why")
    p.add_argument("--chunks", type=Path, default=DEFAULT_CHUNKS)
    p.add_argument("--index-dir", type=Path, default=DEFAULT_INDEX)
    p.add_argument("--retrieval", choices=RETRIEVAL_METHODS, default="bm25")
    p.add_argument("--top-k", type=int, default=5)
    p.add_argument("--max-llm-calls", type=int, default=8)
    p.add_argument("--max-total-tokens", type=int, default=32000)
    p.add_argument("--max-execution-seconds", type=float, default=180.0)
    p.add_argument("--llm-timeout-seconds", type=float, default=60.0)
    p.add_argument("--max-output-tokens", type=int, default=2048)
    p.add_argument("--llm-max-retries", type=int, default=1)
    p.add_argument("--max-rounds", type=int, default=3)
    p.add_argument("--max-tool-calls", type=int, default=24)
    p.add_argument("--rlm-preset", choices=["standard", "corpus", "large"], default="standard")
    p.add_argument("--json", action="store_true", help="print one JSON object instead of text")
    args = p.parse_args(argv)

    config = RouterConfig(mapping=parse_mapping(args.map), confidence_threshold=args.confidence_threshold,
                          fallback_strategy=args.fallback_strategy, fallback_on_error=args.fallback_on_error)
    settings = StrategySettings(
        provider=args.provider, chunks=args.chunks, index_dir=args.index_dir, retrieval=args.retrieval,
        top_k=args.top_k, max_llm_calls=args.max_llm_calls, max_total_tokens=args.max_total_tokens,
        max_seconds=args.max_execution_seconds, llm_timeout_seconds=args.llm_timeout_seconds,
        max_output_tokens=args.max_output_tokens, llm_max_retries=args.llm_max_retries,
        max_rounds=args.max_rounds, max_tool_calls=args.max_tool_calls, rlm_preset=args.rlm_preset,
    )
    force = None if args.strategy == "auto" else args.strategy
    router = None if force else load_router(args.router, transformer_dir=args.transformer_dir)

    result = route_and_run(args.question, build_strategies(settings), router=router, config=config, force=force)

    if args.json:
        print(json.dumps({"response": result.response.model_dump(mode="json"), "metadata": result.metadata()},
                         indent=2))
    else:
        print(result.response.answer, "\n")
        for chunk in result.response.citations:
            print(f"[{chunk.chunk_id}] {chunk.company_name} FY{chunk.fiscal_year} {chunk.section_name}  {chunk.source_url}")
        print("\n--- routing ---")
        for key, value in result.metadata().items():
            print(f"{key}: {value}")
    return 0 if result.status != "error" else 1


if __name__ == "__main__":
    sys.exit(main())
