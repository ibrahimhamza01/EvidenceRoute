"""Score cached strategy outputs for Issue #25. Makes no API calls.

    PYTHONPATH=Code/src python Code/scripts/score_strategies.py \
        --records Code/results/strategy_eval/<run>/records.jsonl \
        --judgments Code/results/strategy_eval/<run>/judgments.jsonl \
        --human Code/results/strategy_eval/<run>/human_grades.csv \
        --chunks data/processed/full-v1/chunks.parquet \
        --output-dir Code/results/strategy_eval/<run>

Writes scored_rows.csv, summary.json and summary.md to --output-dir.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from evidenceroute.evaluation.benchmark import read_csv
from evidenceroute.evaluation.judge import read_judgments
from evidenceroute.evaluation.strategy_records import read_records
from evidenceroute.evaluation.strategy_scoring import (
    DEFAULT_ANSWER_SETS, load_benchmark, load_chunk_ids, markdown_report, score_all, write_rows_csv,
)

ROOT = Path(__file__).resolve().parents[2]


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--records", type=Path, nargs="+", required=True)
    parser.add_argument("--judgments", type=Path, help="Cached judge output (JSONL)")
    parser.add_argument("--human", type=Path, help="Human grades CSV for judge agreement")
    parser.add_argument("--chunks", type=Path, help="chunks.parquet or a chunk-ID list, for citation validity")
    parser.add_argument("--questions", type=Path, default=ROOT / "data/benchmark/questions.csv")
    parser.add_argument("--gold", type=Path, default=ROOT / "data/benchmark/gold_evidence.csv")
    parser.add_argument("--answer-sets", type=Path, default=DEFAULT_ANSWER_SETS)
    parser.add_argument("--split", choices=["dev", "heldout", "all"], default="all")
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args(argv)

    bench = load_benchmark(args.questions, args.gold, args.answer_sets)
    records = read_records(*args.records)
    if args.split != "all":
        records = [r for r in records if bench.questions[r.question_id]["eval_split"] == args.split]
    answers, citations = read_judgments(args.judgments) if args.judgments else ({}, {})
    human = read_csv(args.human) if args.human else None
    result = score_all(records, bench, corpus_ids=load_chunk_ids(args.chunks), answer_judgments=answers,
                       citation_judgments=citations, human_rows=human)

    out = args.output_dir
    out.mkdir(parents=True, exist_ok=True)
    write_rows_csv(out / "scored_rows.csv", result["rows"])
    (out / "summary.json").write_text(json.dumps(result["report"], indent=2) + "\n", encoding="utf-8")
    (out / "summary.md").write_text(markdown_report(result["report"]) + "\n", encoding="utf-8")
    print(markdown_report(result["report"]))
    print(f"\nWrote {out / 'scored_rows.csv'}, {out / 'summary.json'}, {out / 'summary.md'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
