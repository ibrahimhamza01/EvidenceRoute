"""Dataset tooling for claim verification (issue #30). No labels are assigned here.

  import-rlm           saved RLM report.json files -> answer records
  capture              run Standard or Agentic RAG, save answer records (default --llm mock = test data).
                       --llm claude needs CLAUDE_PROVIDER=bedrock, enforces --cost-cap-usd over a cost ledger,
                       skips questions already captured live, and stops without saving on any LLM error.
  candidates           answer records -> unlabeled candidate claim rows
  validate             check a claim CSV: ids, splits, leakage, labels, per-label counts
  extraction-template  answer records -> rows to hand-annotate for the extraction check
  validate-extraction  check the extraction annotations; report precision and recall once annotated

Run with PYTHONPATH=Code/src from the repository root.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from evidenceroute.verification import dataset

DEFAULT_CORPUS = Path("data/processed/full-v1/chunks.parquet")
DEFAULT_BENCHMARK = Path("data/benchmark/questions.csv")
DEFAULT_GROUPS = Path("data/verification/question_groups.csv")


def _corpus(path):
    if path is None or str(path) == "none":
        return None
    from evidenceroute.retrieval import load_chunks

    return load_chunks(path)


def import_rlm(args) -> int:
    chosen: dict[str, tuple[Path, dataset.AnswerRecord]] = {}
    for path in args.reports:
        try:
            record = dataset.record_from_rlm_report(json.loads(Path(path).read_text(encoding="utf-8")), str(path))
        except (ValueError, json.JSONDecodeError) as exc:
            print(f"skip {path}: {exc}", file=sys.stderr)
            continue
        kept = chosen.get(record.answer_id)
        if kept is None or (kept[1].test_data and not record.test_data):  # same answer twice: keep the live copy
            chosen[record.answer_id] = (path, record)
    for path, record in chosen.values():
        if record.test_data and not args.include_test_data:
            print(f"skip {path}: not a live run (test data)", file=sys.stderr)
            continue
        print(dataset.save_record(record, args.out_dir))
    return 0


def _captured(out_dir: Path) -> set[tuple[str, str]]:
    records = dataset.load_records([out_dir]).values() if out_dir.is_dir() else []
    return {(record.strategy, record.question_id) for record in records if not record.test_data}


def capture(args) -> int:
    import os

    from evidenceroute.research.agentic.offline import OfflineAgentLLM
    from evidenceroute.verification.capture import (
        CostCappedLLMClient,
        build_agreed_retriever,
        capture_agentic_rag,
        capture_standard_rag,
        failure_reason,
        is_test_run,
    )

    live = args.llm == "claude"
    if live and os.environ.get("CLAUDE_PROVIDER") != "bedrock":
        print("config error: --llm claude requires CLAUDE_PROVIDER=bedrock", file=sys.stderr)
        return 2
    strategy = {"rag": "rag", "agentic": "agentic_rag"}[args.strategy]
    done = _captured(args.out_dir)
    todo = [question_id for question_id in args.question_ids if (strategy, question_id) not in done]
    for question_id in sorted(set(args.question_ids) - set(todo)):
        print(f"skip {strategy} {question_id}: a live record already exists in {args.out_dir}")
    if not todo:
        return 0
    corpus = _corpus(args.chunks)
    retriever, settings = build_agreed_retriever(corpus, method=args.retrieval, embedder=args.embedder,
                                                 index_path=args.index_path)
    if live and is_test_run(settings, live_llm=True):
        print(f"config error: live calls need the agreed retrieval, got {settings}", file=sys.stderr)
        return 2
    fingerprint = corpus.fingerprint()
    benchmark = {row["question_id"]: row["question"] for row in dataset.read_rows(args.benchmark)}
    ledger = args.ledger or args.out_dir / "capture-costs.jsonl"
    for question_id in todo:
        question = benchmark[question_id]
        if live:
            from evidenceroute.research.claude_client import ClaudeClient

            claude = ClaudeClient(max_tokens=args.max_output_tokens)
            client = CostCappedLLMClient(claude, ledger, args.cost_cap_usd, max_output_tokens=args.max_output_tokens,
                                         label=f"{strategy}:{question_id}")
            print(f"{strategy} {question_id}: provider={claude.provider} model={claude.model_name} "
                  f"spent so far ${client.spent():.4f} of ${args.cost_cap_usd:.2f}")
        else:
            client = OfflineAgentLLM(question)
        common = dict(question_id=question_id, top_k=args.top_k, corpus_fingerprint=fingerprint, live_llm=live)
        if args.strategy == "rag":
            record = capture_standard_rag(question, retriever, client, settings, **common)
        else:
            record = capture_agentic_rag(question, corpus, retriever, client, settings, **common)
        reason = failure_reason(record)
        if reason:
            print(f"STOP {strategy} {question_id}: {reason}. Nothing saved for this question.", file=sys.stderr)
            if live:
                print(f"ledger total ${client.spent():.4f}", file=sys.stderr)
            return 2
        path = dataset.save_record(record, args.out_dir)
        usage = record.usage
        print(f"saved {path} test_data={record.test_data} calls={usage['llm_calls']} "
              f"tokens={usage['input_tokens']}+{usage['output_tokens']} cost=${usage['estimated_cost_usd']:.4f}"
              + (f" ledger_total=${client.spent():.4f}" if live else ""))
    return 0


def candidates(args) -> int:
    corpus = _corpus(args.chunks)
    benchmark = dataset.load_benchmark(args.benchmark)
    groups = dataset.load_groups(args.groups)
    rows, refused = [], []
    for path, record in dataset.load_records(args.answers).items():
        if record.test_data:
            refused.append(str(path))
            continue
        rows.extend(dataset.candidate_rows(record, record_path=str(path), corpus=corpus, benchmark=benchmark,
                                           groups=groups))
    if refused:
        print(f"Refused {len(refused)} test-data records (mock, offline or non-agreed settings):", file=sys.stderr)
        for path in refused:
            print(f"  {path}", file=sys.stderr)
        return 1
    if Path(args.out).exists() and not args.force:
        print(f"{args.out} exists; pass --force to overwrite", file=sys.stderr)
        return 1
    dataset.write_rows(args.out, rows, dataset.CLAIM_COLUMNS)
    print(f"{len(rows)} unlabeled candidate rows -> {args.out}")
    return 0


def validate(args) -> int:
    rows = dataset.read_rows(args.claims)
    benchmark_splits = {row["question_id"]: row["eval_split"] for row in dataset.read_rows(args.benchmark)}
    errors, warnings, counts = dataset.validate_claims(rows, benchmark_splits=benchmark_splits,
                                                       corpus=_corpus(args.chunks))
    print(json.dumps(counts, indent=2, sort_keys=True))
    for warning in warnings:
        print("warning:", warning)
    for error in errors:
        print("error:", error)
    return 1 if errors else 0


def extraction_template(args) -> int:
    rows = [row for record in dataset.load_records(args.answers).values() for row in dataset.extraction_rows(record)]
    if Path(args.out).exists() and not args.force:
        print(f"{args.out} exists; pass --force to overwrite", file=sys.stderr)
        return 1
    dataset.write_rows(args.out, rows, dataset.EXTRACTION_COLUMNS)
    print(f"{len(rows)} rows to annotate -> {args.out}")
    return 0


def validate_extraction(args) -> int:
    records = {record.answer_id: record for record in dataset.load_records(args.answers).values()}
    errors, warnings, metrics = dataset.validate_extraction(dataset.read_rows(args.annotations), records)
    print(json.dumps(metrics, indent=2, sort_keys=True))
    for warning in warnings:
        print("warning:", warning)
    for error in errors:
        print("error:", error)
    return 1 if errors else 0


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    commands = parser.add_subparsers(dest="command", required=True)

    sub = commands.add_parser("import-rlm")
    sub.add_argument("reports", nargs="+", type=Path)
    sub.add_argument("--out-dir", type=Path, required=True)
    sub.add_argument("--include-test-data", action="store_true", help="also save replayed or offline runs")
    sub.set_defaults(func=import_rlm)

    sub = commands.add_parser("capture")
    sub.add_argument("--strategy", choices=["rag", "agentic"], required=True)
    sub.add_argument("--llm", choices=["mock", "claude"], default="mock", help="claude makes paid calls")
    sub.add_argument("--question-ids", nargs="+", required=True)
    sub.add_argument("--retrieval", choices=["bm25", "hybrid", "hybrid-rerank"], default="hybrid-rerank")
    sub.add_argument("--embedder", default=None, help="default BAAI/bge-small-en-v1.5; 'hashing' for offline runs")
    sub.add_argument("--index-path", type=Path, default=Path("data/indexes/full-v1"),
                     help="existing dense index; it is never built or rebuilt here")
    sub.add_argument("--top-k", type=int, default=5)
    sub.add_argument("--cost-cap-usd", type=float, default=1.50, help="total cap over the ledger, all runs")
    sub.add_argument("--ledger", type=Path, default=None, help="default: OUT_DIR/capture-costs.jsonl")
    sub.add_argument("--max-output-tokens", type=int, default=2048)
    sub.add_argument("--chunks", type=Path, default=DEFAULT_CORPUS)
    sub.add_argument("--benchmark", type=Path, default=DEFAULT_BENCHMARK)
    sub.add_argument("--out-dir", type=Path, required=True)
    sub.set_defaults(func=capture)

    sub = commands.add_parser("candidates")
    sub.add_argument("--answers", nargs="+", type=Path, required=True, help="answer record files or directories")
    sub.add_argument("--out", type=Path, required=True)
    sub.add_argument("--chunks", default=DEFAULT_CORPUS, help="'none' skips provenance checks")
    sub.add_argument("--benchmark", type=Path, default=DEFAULT_BENCHMARK)
    sub.add_argument("--groups", type=Path, default=DEFAULT_GROUPS)
    sub.add_argument("--force", action="store_true")
    sub.set_defaults(func=candidates)

    sub = commands.add_parser("validate")
    sub.add_argument("claims", type=Path)
    sub.add_argument("--benchmark", type=Path, default=DEFAULT_BENCHMARK)
    sub.add_argument("--chunks", default=None, help="check cited IDs against this corpus")
    sub.set_defaults(func=validate)

    sub = commands.add_parser("extraction-template")
    sub.add_argument("--answers", nargs="+", type=Path, required=True)
    sub.add_argument("--out", type=Path, required=True)
    sub.add_argument("--force", action="store_true")
    sub.set_defaults(func=extraction_template)

    sub = commands.add_parser("validate-extraction")
    sub.add_argument("annotations", type=Path)
    sub.add_argument("--answers", nargs="+", type=Path, required=True)
    sub.set_defaults(func=validate_extraction)

    args = parser.parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    raise SystemExit(main())
