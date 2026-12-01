"""Owner-operated Claude Sonnet 4.5 research run.

This command sends paid Bedrock requests. It reads the canonical corpus and the
existing full-v1 index. It will not build or rebuild that index.

Budgets are required arguments so a run cannot start on a silent default.
See Code/docs/rlm.md for the staged evaluation commands and ceilings.
"""

from __future__ import annotations

import argparse
import sys
from contextlib import ExitStack
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT / "Code" / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "Code" / "src"))

from evidenceroute.research.rlm.corpus import CorpusView
from evidenceroute.research.rlm.limits import ResourceLimits
from evidenceroute.research.rlm.provider import BedrockConverseTransport
from evidenceroute.research.rlm.workflow import run_research


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Run one paid RLM research question.")
    parser.add_argument("--question", required=True)
    parser.add_argument("--question-id", required=True)
    parser.add_argument("--report", required=True)
    parser.add_argument("--trace", required=True)
    parser.add_argument("--max-depth", required=True, type=int)
    parser.add_argument("--max-provider-attempts", required=True, type=int)
    parser.add_argument("--max-partitions", required=True, type=int)
    parser.add_argument("--max-tokens", required=True, type=int)
    parser.add_argument("--deadline-seconds", required=True, type=float)
    parser.add_argument("--max-retries", required=True, type=int)
    parser.add_argument("--max-corpus-operations", required=True, type=int)
    parser.add_argument("--passages", type=int, default=6)
    parser.add_argument("--max-queries", type=int, default=3)
    parser.add_argument("--aggregate-threshold", type=int, default=8)
    parser.add_argument("--max-output-tokens", type=int, default=2500)
    parser.add_argument("--request-timeout-seconds", type=float, default=60)
    parser.add_argument("--rerank-candidates", type=int, default=20)
    parser.add_argument("--input-usd-per-million", type=float)
    parser.add_argument("--output-usd-per-million", type=float)
    parser.add_argument("--model")
    parser.add_argument("--region")
    parser.add_argument("--index-path", default="data/indexes/full-v1")
    parser.add_argument("--concurrency", type=int, default=1,
                        help="Investigation calls run at once (default 1; 4 for demos).")
    parser.add_argument("--no-overlap", action="store_true",
                        help="With --concurrency, prepare each round of tasks before calling the model "
                             "instead of overlapping retrieval with model calls.")
    parser.add_argument("--no-verify", action="store_true",
                        help="Skip the claim-support check after synthesis.")
    parser.add_argument("--no-rerank", action="store_true")
    parser.add_argument("--bm25-only", action="store_true")
    args = parser.parse_args(argv)

    limits = ResourceLimits(
        max_depth=args.max_depth,
        max_provider_attempts=args.max_provider_attempts,
        max_partitions=args.max_partitions,
        max_tokens=args.max_tokens,
        deadline_seconds=args.deadline_seconds,
        max_retries=args.max_retries,
        max_corpus_operations=args.max_corpus_operations,
        max_output_tokens=args.max_output_tokens,
        passages_per_call=args.passages,
        max_queries=args.max_queries,
        aggregate_threshold=args.aggregate_threshold,
        request_timeout_seconds=args.request_timeout_seconds,
        input_usd_per_million=args.input_usd_per_million,
        output_usd_per_million=args.output_usd_per_million,
    )
    print(
        f"Paid research run {args.question_id}: at most {limits.max_provider_attempts} model calls, "
        f"{limits.max_tokens} tokens, {limits.deadline_seconds:.0f}s."
    )
    if limits.output_usd_per_million is not None:
        ceiling = limits.max_tokens / 1_000_000 * limits.output_usd_per_million
        print(f"Configured ceiling if every token is billed as output: ${ceiling:.2f}.")
    transport = BedrockConverseTransport.from_env(model_id=args.model, region=args.region)
    with ExitStack() as resources:
        retriever, mode = _retriever(args, resources)
        corpus = CorpusView.from_canonical(retriever=retriever)
        result = run_research(
            args.question,
            corpus,
            transport,
            limits=limits,
            question_id=args.question_id,
            report_path=str(ROOT / args.report),
            trace_path=str(ROOT / args.trace),
            model_name=transport.model_id,
            retrieval_mode=mode,
            progress=lambda line: print(line, file=sys.stderr, flush=True),
            verify=not args.no_verify,
            concurrency=max(1, args.concurrency),
            overlap=not args.no_overlap,
        )
    report = result.report
    print(f"status={result.response.verification_status} attempts={report['provider_attempts']} "
          f"tokens={report['total_tokens']} cost={report['approximate_cost_usd']} "
          f"stopped={report['incomplete']['stopped_reason']} coverage_status={report['coverage_status']}")
    check = report["verification"]
    print(f"verification={check.get('status')} supported={check.get('supported')} partial={check.get('partial')} "
          f"unsupported={check.get('unsupported')} unchecked={check.get('unchecked')} "
          f"numbers_unmatched={check.get('numbers_unmatched')} novelty_checks={len(report['novelty_checks'])}")
    timing = report["timing"]
    print(f"timing: retrieval={timing['retrieval_seconds']}s calls={timing['call_seconds_total']}s "
          f"slowest_call={timing['call_seconds_max']}s waited_on_retrieval={timing['wait_for_retrieval_seconds']}s "
          f"investigation_wall={timing['investigation_wall_seconds']}s overlapped_waves={timing['overlapped_waves']} "
          f"overlap_fallbacks={timing['overlap_fallbacks']}")
    print(f"report={args.report}")
    print(result.response.answer)
    return 2 if any("_persist_failed" in error for error in report["errors"]) else 0


def _retriever(args, resources: ExitStack):
    from evidenceroute.retrieval import BM25Retriever, load_chunks

    chunks = load_chunks(ROOT / "data/processed/full-v1/chunks.parquet")
    if args.bm25_only:
        print("Retrieval mode: bm25. This is not the hybrid live gate.")
        return BM25Retriever(chunks), "bm25"
    index = ROOT / args.index_path
    if not index.exists():
        raise SystemExit(f"Index directory does not exist: {index}. Refusing to create or rebuild it.")
    from evidenceroute.retrieval.bm25 import BM25Retriever as BM25
    from evidenceroute.retrieval.dense import DenseRetriever, SentenceTransformerEmbedder
    from evidenceroute.retrieval.hybrid import HybridRetriever
    from evidenceroute.retrieval.rerank import RerankConfig, build_reranking_retriever

    dense = DenseRetriever(chunks, SentenceTransformerEmbedder(), index_path=index)
    resources.callback(dense.close)
    if not dense.is_current():
        raise SystemExit("The Qdrant index is missing or does not match the canonical corpus. Refusing to rebuild it.")
    hybrid = HybridRetriever({"bm25": BM25(chunks), "dense": dense})
    if args.no_rerank:
        print("Retrieval mode: hybrid without reranking.")
        return hybrid, "hybrid"
    print(f"Retrieval mode: hybrid plus cross-encoder, {args.rerank_candidates} candidates.")
    return build_reranking_retriever(hybrid, RerankConfig(candidate_k=args.rerank_candidates)), "hybrid+rerank"


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except SystemExit:
        raise
    except Exception as exc:
        print(f"Research command failed: {type(exc).__name__}: {exc}", file=sys.stderr)
        raise SystemExit(2) from exc
