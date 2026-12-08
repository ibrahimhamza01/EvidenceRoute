"""Run the claim verifier (#30, Code/docs/verification.md) on saved strategy records (Issue #25).

For each StrategyRecord the verifier gets the question, the answer, the cited chunks and the
generation evidence. The generation evidence is the record's retrieved_chunk_ids, which match
section 2 of verification.md for every strategy: Standard RAG search results, Agentic RAG
state["evidence"], and RLM report["inspected_evidence_ids"].

    # Free: extract and count claims, check citations; no model calls
    PYTHONPATH=Code/src python Code/scripts/verify_strategies.py --dry-run \
        --records Code/results/strategy_eval/main-v1/{rag,agentic,rlm}.records.jsonl \
        --output Code/results/strategy_eval/main-v1/verification.jsonl

    # Paid (Bedrock): same command without --dry-run and with a cost cap
    PYTHONPATH=Code/src python Code/scripts/verify_strategies.py --cost-cap-usd 25 \
        --records ... --output Code/results/strategy_eval/main-v1/verification.jsonl

Reports are appended one line per record, so an interrupted run resumes. The judge's
ledger and response cache live next to the output, so a rerun of judged claims costs nothing.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
PRICE_PER_CLAIM_USD = 0.012  # verification.md section 8; uncited claims cost more


def load_done(path: Path, version: str) -> set[tuple]:
    done = set()
    if path.exists():
        for line in path.read_text(encoding="utf-8").splitlines():
            if line.strip():
                row = json.loads(line)
                if row["report"]["verifier_version"] == version and not row.get("dry_run"):
                    done.add((row["run_id"], row["system"], row["question_id"]))
    return done


def summarize(rows: list[dict]) -> dict:
    by_system: dict[str, dict] = defaultdict(lambda: {"answers": 0, "claims": 0, "counts": Counter(),
                                                     "citation_status": Counter(), "cost_usd": 0.0,
                                                     "answer_unsupported_rates": []})
    for row in rows:
        s, report = by_system[row["system"]], row["report"]
        s["answers"] += 1
        s["claims"] += len(report["claims"])
        s["counts"].update(report["counts"])
        s["citation_status"].update(c["citation_status"] for c in report["claims"])
        s["cost_usd"] += report["usage"].get("estimated_cost_usd") or 0.0
        if report["unsupported_rate"] is not None:
            s["answer_unsupported_rates"].append(report["unsupported_rate"])
    out = {}
    for system, s in by_system.items():
        checked = s["claims"] - s["counts"].get("not_checked", 0)
        rates = s.pop("answer_unsupported_rates")
        out[system] = {
            **{k: (dict(v) if isinstance(v, Counter) else v) for k, v in s.items()},
            "checked_claims": checked,
            "unsupported_rate_pooled": s["counts"].get("unsupported", 0) / checked if checked else None,
            "supported_rate_pooled": s["counts"].get("supported", 0) / checked if checked else None,
            "unsupported_rate_mean_per_answer": sum(rates) / len(rates) if rates else None,
            "coverage": checked / s["claims"] if s["claims"] else None,
        }
    return out


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--records", type=Path, nargs="+", required=True)
    parser.add_argument("--output", type=Path, required=True, help="JSON Lines, one report per record")
    parser.add_argument("--questions", type=Path, default=ROOT / "data/benchmark/questions.csv")
    parser.add_argument("--chunks", type=Path, default=ROOT / "data/processed/full-v1/chunks.parquet")
    parser.add_argument("--dry-run", action="store_true", help="No model calls: count claims and estimate cost")
    parser.add_argument("--cost-cap-usd", type=float, help="Required for a paid run; enforced by the ledger")
    parser.add_argument("--limit", type=int, help="Verify only the first N records not yet done")
    args = parser.parse_args(argv)

    from evidenceroute.evaluation.benchmark import read_csv
    from evidenceroute.evaluation.strategy_records import read_records
    from evidenceroute.retrieval import load_chunks
    from evidenceroute.verification import VERIFIER_VERSION, verify_answer

    if not args.dry_run and args.cost_cap_usd is None:
        parser.error("A paid run needs --cost-cap-usd (or use --dry-run)")

    questions = {r["question_id"]: r for r in read_csv(args.questions)}
    records = read_records(*args.records)
    corpus = load_chunks(args.chunks)
    done = load_done(args.output, VERIFIER_VERSION)
    todo = [r for r in records if r.key not in done][: args.limit]
    print(f"{len(todo)} records to verify, {len(done)} already in {args.output}")

    judge = None
    if not args.dry_run:
        # Always Bedrock: ClaudeClient otherwise falls back to the Anthropic API (and any personal key).
        os.environ["CLAUDE_PROVIDER"] = "bedrock"
        from evidenceroute.verification.judge import build_claude_judge
        base = args.output.with_suffix("")
        judge = build_claude_judge(ledger=f"{base}.ledger.jsonl", cost_cap_usd=args.cost_cap_usd,
                                   cache_dir=f"{base}.judge-cache")

    rows = []
    args.output.parent.mkdir(parents=True, exist_ok=True)
    out = None if args.dry_run else args.output.open("a", encoding="utf-8")
    try:
        for i, record in enumerate(todo, 1):
            cited = [c for c in (corpus.get(cid) for cid in record.cited_chunk_ids) if c is not None]
            evidence = [c for c in (corpus.get(cid) for cid in record.retrieved_chunk_ids) if c is not None]
            report = verify_answer(questions[record.question_id]["question"], record.answer, cited,
                                   corpus=corpus, generation_evidence=evidence, judge=judge)
            row = {"run_id": record.run_id, "system": record.system, "question_id": record.question_id,
                   "retrieval_config": record.retrieval_config, "dry_run": args.dry_run,
                   "report": report.model_dump(mode="json")}
            rows.append(row)
            if out:
                out.write(json.dumps(row) + "\n")
                out.flush()
            c = report.counts
            print(f"[{i}/{len(todo)}] {record.system} {record.question_id} claims={len(report.claims)} "
                  f"sup={c.get('supported', 0)} part={c.get('partially_supported', 0)} "
                  f"unsup={c.get('unsupported', 0)} insuf={c.get('insufficient_evidence', 0)} "
                  f"unchecked={c.get('not_checked', 0)} cost=${report.usage.estimated_cost_usd or 0:.3f}")
    finally:
        if out:
            out.close()

    summary = summarize(rows)
    for system, s in summary.items():
        line = f"{system}: {s['answers']} answers, {s['claims']} claims"
        if args.dry_run:
            line += f", about ${s['claims'] * PRICE_PER_CLAIM_USD:.2f} to judge (uncited claims cost more)"
        else:
            line += (f", unsupported {s['unsupported_rate_pooled']}, coverage {s['coverage']}, "
                     f"cost ${s['cost_usd']:.2f}")
        print(line)
    if not args.dry_run:
        all_rows = [json.loads(x) for x in args.output.read_text(encoding="utf-8").splitlines() if x.strip()]
        args.output.with_name(args.output.stem + ".summary.json").write_text(
            json.dumps(summarize([r for r in all_rows if r["report"]["verifier_version"] == VERIFIER_VERSION]),
                       indent=2), encoding="utf-8")
    return 0


if __name__ == "__main__":
    sys.exit(main())
