"""Build routed-system records from the forced-strategy records of one run (Issue #25).

No strategy runs again. For each question the routed system answers with the record of the
strategy it would have chosen:

* routed_oracle: the true scope from questions.csv, mapped with integration.DEFAULT_MAPPING
  (simple -> rag, multi_source -> agentic, corpus_wide -> rlm).
* routed_predicted: the scope from routing.strategies.load_router (the #24 router), same mapping.

The copied record keeps the strategy's answer, evidence and cost, and gains RoutingInfo.
Reusing the forced output assumes the strategy would answer the same way when routed, which
holds for these pipelines up to model sampling.

The default LogReg router is trained on the 44 dev questions, so routed_predicted on dev
is in-sample and is refused unless --allow-in-sample is given. Report it on heldout.

    PYTHONPATH=Code/src python Code/scripts/make_routed_records.py \\
        --run-dir Code/results/strategy_eval/main-v1 --split dev --systems oracle
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--run-dir", type=Path, required=True, help="Holds rag/agentic/rlm .records.jsonl")
    parser.add_argument("--split", choices=["dev", "heldout", "all"], required=True)
    parser.add_argument("--systems", nargs="+", choices=["oracle", "predicted"], default=["oracle", "predicted"])
    parser.add_argument("--router", choices=["logreg", "naive_bayes", "transformer"], default="logreg")
    parser.add_argument("--allow-in-sample", action="store_true",
                        help="Allow routed_predicted on dev with a router trained on dev (not a valid result)")
    parser.add_argument("--questions", type=Path, default=ROOT / "data/benchmark/questions.csv")
    parser.add_argument("--judgments", type=Path,
                        help="Judgment cache to extend with copies of the chosen strategies' judgments")
    args = parser.parse_args(argv)

    from evidenceroute.evaluation.benchmark import read_csv
    from evidenceroute.evaluation.strategy_records import RoutingInfo, StrategyRecord, read_records, write_records
    from evidenceroute.routing.integration import DEFAULT_MAPPING

    if ("predicted" in args.systems and args.split != "heldout" and args.router in ("logreg", "naive_bayes")
            and not args.allow_in_sample):
        parser.error(f"The {args.router} router is trained on the dev questions; build routed_predicted on "
                     "--split heldout (or pass --allow-in-sample and do not report it)")

    questions = {r["question_id"]: r for r in read_csv(args.questions)}
    if args.split != "all":
        questions = {q: r for q, r in questions.items() if r["eval_split"] == args.split}

    forced = {}
    for strategy in ("rag", "agentic", "rlm"):
        path = args.run_dir / f"{strategy}.records.jsonl"
        if path.exists():
            forced.update({(strategy, r.question_id): r for r in read_records(path)})

    router = None
    if "predicted" in args.systems:
        from evidenceroute.routing.strategies import load_router
        router = load_router(args.router, questions=args.questions)

    for mode in args.systems:
        records, missing = [], []
        for qid, row in sorted(questions.items()):
            if mode == "oracle":
                scope, confidence = row["scope"], None
            else:
                prediction = router.predict(row["question"])
                scope, confidence = prediction.scope, prediction.confidence
            chosen = DEFAULT_MAPPING[scope]
            source = forced.get((chosen, qid))
            if source is None:
                missing.append(f"{chosen}/{qid}")
                continue
            routing = RoutingInfo(mode=mode, predicted_scope=scope if mode == "predicted" else None,
                                  confidence=confidence, chosen_strategy=chosen)
            # Validate as a new record so the routed-system checks in StrategyRecord run.
            records.append(StrategyRecord.model_validate(
                {**source.model_dump(), "system": f"routed_{mode}", "routing": routing.model_dump()}))
        out = args.run_dir / f"routed_{mode}.records.jsonl"
        write_records(out, records)
        print(f"routed_{mode}: {len(records)} records -> {out}" + (f"; missing forced records: {missing}" if missing else ""))
        if args.judgments:
            copied = copy_judgments(args.judgments, records)
            print(f"  copied {copied} judgments of the chosen strategies' answers into {args.judgments}")
    return 0


def copy_judgments(cache: Path, records) -> int:
    """The routed answer is the forced answer, so its judgments are copied, not bought again."""
    import json

    from evidenceroute.evaluation.judge import read_judgments

    answers, citations = read_judgments(cache)
    lines = []
    for record in records:
        source_key = (record.run_id, record.routing.chosen_strategy, record.question_id)
        if source_key in answers and record.key not in answers:
            lines.append(answers[source_key].model_copy(update={"system": record.system}))
        for chunk_id in record.cited_chunk_ids:
            if (*source_key, chunk_id) in citations and (*record.key, chunk_id) not in citations:
                lines.append(citations[(*source_key, chunk_id)].model_copy(update={"system": record.system}))
    with cache.open("a", encoding="utf-8") as f:
        for judgment in lines:
            f.write(judgment.model_dump_json() + "\n")
    return len(lines)


if __name__ == "__main__":
    sys.exit(main())
