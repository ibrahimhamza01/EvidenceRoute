"""Score cached strategy outputs against the reviewed benchmark (Issue #25).

Inputs are only files: strategy records (JSONL), the benchmark CSVs, cached judge
output (JSONL), optional human grades (CSV) and an optional set of valid corpus chunk
IDs. No model is called here.

Evidence metrics reuse ``evidenceroute.evaluation.metrics``:

* ``cited_*``: computed on the set of chunks the final answer cites (order ignored,
  K = number of cited chunks), comparable across all strategies.
* ``retrieved_recall_at_{5,10}`` and ``mrr_at_10``: only for strategies that return a
  ranked list (Standard RAG). Multi-step strategies gather evidence without a single
  ranking, so their ranked metrics are reported as missing rather than invented.
* ``retrieved_recall_all`` / ``retrieved_full_coverage_all``: over every chunk the
  strategy retrieved or assessed, for all strategies.
"""

from __future__ import annotations

import csv
import statistics
from collections import Counter, defaultdict
from collections.abc import Iterable, Sequence
from dataclasses import dataclass, field
from pathlib import Path

from evidenceroute.evaluation.benchmark import gold_groups, read_csv
from evidenceroute.evaluation.companies import companies_mentioned
from evidenceroute.evaluation.judge import CORRECTNESS_SCORE, human_agreement
from evidenceroute.evaluation.metrics import full_coverage_at_k, recall_at_k, reciprocal_rank
from evidenceroute.evaluation.strategy_records import SYSTEMS, StrategyRecord

RESOURCES = Path(__file__).resolve().parent / "resources"
DEFAULT_ANSWER_SETS = RESOURCES / "corpus_wide_answer_sets.csv"
RANKED_KS = (5, 10)
SCOPE_ORDER = ("simple", "multi_source", "corpus_wide")


@dataclass(frozen=True)
class AnswerSet:
    qualifying: frozenset[str]
    distractors: frozenset[str]
    review_status: str


@dataclass
class Benchmark:
    questions: dict[str, dict]
    gold: dict[str, dict[str, set[str]]]
    answer_sets: dict[str, AnswerSet] = field(default_factory=dict)


def load_benchmark(questions_path: Path, gold_path: Path, answer_sets_path: Path | None = DEFAULT_ANSWER_SETS) -> Benchmark:
    questions = {row["question_id"]: row for row in read_csv(Path(questions_path))}
    gold_rows = [
        r for r in read_csv(Path(gold_path))
        if r["mapping_status"] == "mapped" and r["quote_verified"] == "true"
    ]
    gold = {}
    for qid, row in questions.items():
        if row["answerable"] == "true" and row["gold_evidence_status"] == "complete":
            groups = gold_groups(gold_rows, qid)
            if groups:
                gold[qid] = groups
    answer_sets = {}
    if answer_sets_path is not None and Path(answer_sets_path).is_file():
        for r in read_csv(Path(answer_sets_path)):
            answer_sets[r["question_id"]] = AnswerSet(
                qualifying=frozenset(filter(None, r["qualifying_tickers"].split(";"))),
                distractors=frozenset(filter(None, r["distractor_tickers"].split(";"))),
                review_status=r["review_status"],
            )
    return Benchmark(questions=questions, gold=gold, answer_sets=answer_sets)


def load_chunk_ids(path: Path | None) -> set[str] | None:
    """Valid chunk IDs from chunks.parquet or a one-ID-per-line text file."""
    if path is None:
        return None
    path = Path(path)
    if path.suffix == ".parquet":
        import pyarrow.parquet as pq
        return set(pq.read_table(path, columns=["chunk_id"]).column("chunk_id").to_pylist())
    return {line.strip() for line in path.read_text(encoding="utf-8").splitlines() if line.strip()}


def _mean(values: Iterable) -> float | None:
    values = [float(v) for v in values if v is not None]
    return sum(values) / len(values) if values else None


def _median(values: Iterable) -> float | None:
    values = [float(v) for v in values if v is not None]
    return statistics.median(values) if values else None


def score_record(
    record: StrategyRecord, bench: Benchmark, *, corpus_ids: set[str] | None = None,
    answer_judgment=None, citation_judgments: dict | None = None,
) -> dict:
    """Per-question scores for one record. Missing inputs give ``None``, never a guess."""
    q = bench.questions.get(record.question_id)
    if q is None:
        raise ValueError(f"{record.question_id} is not in the benchmark")
    answerable = q["answerable"] == "true"
    groups = bench.gold.get(record.question_id)
    cited = record.cited_chunk_ids
    retrieved = record.retrieved_chunk_ids

    row: dict = {
        "run_id": record.run_id, "system": record.system, "strategy": record.strategy,
        "question_id": record.question_id, "split": q["eval_split"], "scope": q["scope"],
        "answerable": answerable, "retrieval_config": record.retrieval_config, "status": record.status,
        "is_error": record.error is not None, "n_cited": len(cited), "n_retrieved": len(retrieved),
    }

    # Evidence metrics (answerable questions with reviewed gold evidence only).
    if groups:
        row["cited_recall"] = recall_at_k(groups, cited, len(cited)) if cited else 0.0
        row["cited_full_coverage"] = float(full_coverage_at_k(groups, cited, len(cited))) if cited else 0.0
        row["retrieved_recall_all"] = recall_at_k(groups, retrieved, len(retrieved)) if retrieved else 0.0
        row["retrieved_full_coverage_all"] = (
            float(full_coverage_at_k(groups, retrieved, len(retrieved))) if retrieved else 0.0
        )
        for k in RANKED_KS:
            row[f"retrieved_recall_at_{k}"] = recall_at_k(groups, retrieved, k) if record.retrieval_ranked else None
        row["mrr_at_10"] = reciprocal_rank(groups, retrieved, 10) if record.retrieval_ranked else None
        relevant = set().union(*groups.values())
        row["citation_gold_rate"] = (sum(c in relevant for c in cited) / len(cited)) if cited else None
    else:
        for name in ("cited_recall", "cited_full_coverage", "retrieved_recall_all", "retrieved_full_coverage_all",
                     *(f"retrieved_recall_at_{k}" for k in RANKED_KS), "mrr_at_10", "citation_gold_rate"):
            row[name] = None

    # Citation validity (exists in corpus) and support (judge).
    row["citation_validity"] = (sum(c in corpus_ids for c in cited) / len(cited)) if (cited and corpus_ids) else None
    support = [
        citation_judgments[(*record.key, c)].supported
        for c in cited if citation_judgments and (*record.key, c) in citation_judgments
    ]
    row["n_citations_judged"] = len(support)
    row["citation_support"] = (sum(support) / len(support)) if support else None

    # Abstention: the judge's label wins when present; otherwise the adapter's rule.
    if answer_judgment is not None:
        abstained, row["abstain_source"] = answer_judgment.abstained, "judge"
    else:
        abstained, row["abstain_source"] = record.abstained, "rule"
    row["abstained"] = abstained
    row["abstained_rule"] = record.abstained
    row["correct_abstention"] = None if answerable else float(abstained)
    row["false_abstention"] = float(abstained) if answerable else None
    # Unanswerable questions are handled well either by declining or by saying, with evidence,
    # that the figure is not disclosed (or answering only the in-corpus part when the reference
    # allows it). The judge grades both as correct, so it decides when available.
    if answerable:
        row["unanswerable_handled"] = None
    elif answer_judgment is not None:
        row["unanswerable_handled"] = float(abstained or answer_judgment.correctness == "correct")
    else:
        row["unanswerable_handled"] = float(abstained)

    # Answer correctness (judge only).
    row["correctness"] = answer_judgment.correctness if answer_judgment else None
    row["correctness_score"] = CORRECTNESS_SCORE[answer_judgment.correctness] if answer_judgment else None

    # Corpus-wide completeness: share of qualifying companies the answer claims.
    answer_set = bench.answer_sets.get(record.question_id)
    if q["scope"] == "corpus_wide" and answerable and answer_set and answer_set.qualifying:
        if answer_judgment is not None:
            claimed, source = set(answer_judgment.companies_claimed), "judge"
        else:
            claimed, source = (set() if abstained else companies_mentioned(record.answer)), "rule_mentions"
        row["completeness"] = len(claimed & answer_set.qualifying) / len(answer_set.qualifying)
        row["distractors_claimed"] = len(claimed & answer_set.distractors)
        row["completeness_source"] = source
    else:
        row["completeness"] = row["distractors_claimed"] = row["completeness_source"] = None

    # Cost.
    cost = record.cost
    row.update(latency_seconds=cost.latency_seconds, llm_calls=cost.llm_calls, input_tokens=cost.input_tokens,
               output_tokens=cost.output_tokens, total_tokens=cost.total_tokens, usage_complete=cost.usage_complete)

    # Routing.
    routing = record.routing
    row["predicted_scope"] = routing.predicted_scope if routing else None
    row["router_confidence"] = routing.confidence if routing else None
    row["fallback_reason"] = routing.fallback_reason if routing else None
    row["router_correct"] = (
        float(routing.predicted_scope == q["scope"]) if routing and routing.mode == "predicted" and routing.predicted_scope
        else None
    )

    # Validity: the runner must not pass the benchmark's answer companies as filters.
    filters = record.runner_filters or {}
    row["validity_violation"] = bool(
        q["scope"] == "corpus_wide" and (filters.get("tickers") or filters.get("fiscal_years"))
    )
    return row


SUMMARY_METRICS = (
    "cited_recall", "cited_full_coverage", "retrieved_recall_at_5", "retrieved_recall_at_10", "mrr_at_10",
    "retrieved_recall_all", "retrieved_full_coverage_all", "citation_gold_rate", "citation_validity",
    "citation_support", "correctness_score", "completeness", "distractors_claimed", "correct_abstention",
    "unanswerable_handled",
    "false_abstention", "router_correct",
)


def summarize(rows: Sequence[dict], by: Sequence[str]) -> list[dict]:
    """Group rows and average every metric over the rows where it is defined."""
    groups: dict[tuple, list[dict]] = defaultdict(list)
    for row in rows:
        groups[tuple(row[k] for k in by)].append(row)

    def order(key):
        return tuple(
            (0, SYSTEMS.index(v)) if v in SYSTEMS else (1, SCOPE_ORDER.index(v)) if v in SCOPE_ORDER else (2, str(v))
            for v in key
        )

    out = []
    for key in sorted(groups, key=order):
        items = groups[key]
        summary = dict(zip(by, key))
        summary["n"] = len(items)
        summary["n_answerable"] = sum(r["answerable"] for r in items)
        summary["n_with_gold"] = sum(r["cited_recall"] is not None for r in items)
        summary["n_judged"] = sum(r["correctness"] is not None for r in items)
        for metric in SUMMARY_METRICS:
            summary[metric] = _mean(r[metric] for r in items)
        labels = Counter(r["correctness"] for r in items if r["correctness"])
        for label in ("correct", "partially_correct", "incorrect"):
            summary[f"share_{label}"] = labels[label] / summary["n_judged"] if summary["n_judged"] else None
        summary["error_rate"] = _mean(float(r["is_error"]) for r in items)
        summary["mean_latency_seconds"] = _mean(r["latency_seconds"] for r in items)
        summary["median_latency_seconds"] = _median(r["latency_seconds"] for r in items)
        summary["mean_llm_calls"] = _mean(r["llm_calls"] for r in items)
        summary["mean_total_tokens"] = _mean(r["total_tokens"] for r in items)
        summary["usage_complete_rate"] = _mean(float(r["usage_complete"]) for r in items)
        summary["validity_violations"] = sum(r["validity_violation"] for r in items)
        summary["status_counts"] = dict(Counter(r["status"] for r in items))
        out.append(summary)
    return out


def coverage_check(records: Sequence[StrategyRecord], bench: Benchmark) -> dict:
    """Confirm every system answered the same questions with the same retrieval config."""
    by_system: dict[str, set[str]] = defaultdict(set)
    configs: dict[str, set[str]] = defaultdict(set)
    for r in records:
        by_system[r.system].add(r.question_id)
        configs[r.system].add(r.retrieval_config)
    all_questions = set(bench.questions)
    return {
        "systems": sorted(by_system, key=SYSTEMS.index),
        "questions_in_benchmark": len(all_questions),
        "missing_by_system": {s: sorted(all_questions - qs) for s, qs in by_system.items() if all_questions - qs},
        "retrieval_configs": sorted(set().union(*configs.values())) if configs else [],
        "same_questions": len({frozenset(qs) for qs in by_system.values()}) <= 1,
        "single_retrieval_config": len(set().union(*configs.values())) == 1 if configs else True,
    }


def routing_gap(rows: Sequence[dict]) -> list[dict]:
    """Predicted minus oracle routing, per split, on questions both systems answered."""
    out = []
    index = {(r["split"], r["system"], r["question_id"]): r for r in rows}
    for split in sorted({r["split"] for r in rows}):
        shared = sorted(
            qid for (s, system, qid) in index
            if s == split and system == "routed_predicted" and (split, "routed_oracle", qid) in index
        )
        if not shared:
            continue
        pred = [index[(split, "routed_predicted", q)] for q in shared]
        orac = [index[(split, "routed_oracle", q)] for q in shared]
        entry = {"split": split, "n": len(shared),
                 "router_accuracy": _mean(r["router_correct"] for r in pred),
                 "misrouted_questions": [r["question_id"] for r in pred if r["router_correct"] == 0.0]}
        for metric in ("correctness_score", "cited_recall", "cited_full_coverage", "completeness",
                       "false_abstention", "latency_seconds", "total_tokens"):
            p, o = _mean(r[metric] for r in pred), _mean(r[metric] for r in orac)
            entry[metric] = {"predicted": p, "oracle": o,
                             "gap": (p - o) if p is not None and o is not None else None}
        out.append(entry)
    return out


def score_all(
    records: Sequence[StrategyRecord], bench: Benchmark, *, corpus_ids: set[str] | None = None,
    answer_judgments: dict | None = None, citation_judgments: dict | None = None,
    human_rows: Sequence[dict] | None = None,
) -> dict:
    answer_judgments = answer_judgments or {}
    rows = [
        score_record(r, bench, corpus_ids=corpus_ids, answer_judgment=answer_judgments.get(r.key),
                     citation_judgments=citation_judgments)
        for r in records
    ]
    report = {
        "coverage": coverage_check(records, bench),
        "overall": summarize(rows, ("split", "system")),
        "by_scope": summarize(rows, ("split", "system", "scope")),
        "routing_gap": routing_gap(rows),
        "judge": {
            "answer_judgments_used": sum(r["correctness"] is not None for r in rows),
            "citation_judgments_used": sum(r["n_citations_judged"] for r in rows),
            "judge_models": sorted({j.judge_model for j in answer_judgments.values()}),
            "prompt_versions": sorted({j.prompt_version for j in answer_judgments.values()}),
        },
        "answer_sets_review_status": dict(Counter(a.review_status for a in bench.answer_sets.values())),
        "validity_violations": [
            f"{r['system']}/{r['question_id']}" for r in rows if r["validity_violation"]
        ],
    }
    if human_rows is not None:
        report["human_agreement"] = human_agreement(answer_judgments, human_rows)
    return {"rows": rows, "report": report}


def write_rows_csv(path: Path, rows: Sequence[dict]) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fields = list(rows[0]) if rows else []
    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def _fmt(value, digits=3) -> str:
    if value is None:
        return "n/a"
    if isinstance(value, float):
        return f"{value:.{digits}f}"
    return str(value)


def markdown_report(report: dict) -> str:
    """Results tables for docs and the pull request."""
    lines = ["# Strategy evaluation results", ""]
    cov = report["coverage"]
    lines += [
        f"- Systems: {', '.join(cov['systems'])}",
        f"- Retrieval config(s): {', '.join(cov['retrieval_configs'])}"
        + ("" if cov["single_retrieval_config"] else "  (WARNING: more than one)"),
        f"- Same question set for every system: {cov['same_questions']}",
        f"- Answer judgments used: {report['judge']['answer_judgments_used']} "
        f"(judge: {', '.join(report['judge']['judge_models']) or 'none'})",
        f"- Validity violations: {len(report['validity_violations'])}",
        "",
    ]
    for split in ("dev", "heldout"):
        overall = [s for s in report["overall"] if s["split"] == split]
        if not overall:
            continue
        lines += [f"## {split}", "", "### Answer and evidence quality", "",
                  "| System | n | Correctness | Correct | Cited recall | Cited full cov. | Recall@10 | MRR@10 "
                  "| Citation gold rate | Citation support | Completeness |",
                  "|---|---|---|---|---|---|---|---|---|---|---|"]
        for s in overall:
            lines.append(
                f"| {s['system']} | {s['n']} | {_fmt(s['correctness_score'])} | {_fmt(s['share_correct'])} "
                f"| {_fmt(s['cited_recall'])} | {_fmt(s['cited_full_coverage'])} | {_fmt(s['retrieved_recall_at_10'])} "
                f"| {_fmt(s['mrr_at_10'])} | {_fmt(s['citation_gold_rate'])} | {_fmt(s['citation_support'])} "
                f"| {_fmt(s['completeness'])} |")
        lines += ["", "### Abstention and cost", "",
                  "| System | Unanswerable handled | Correct abstention | False abstention | Error rate "
                  "| Mean latency (s) | Median latency (s) | LLM calls | Tokens | Usage complete |",
                  "|---|---|---|---|---|---|---|---|---|---|"]
        for s in overall:
            lines.append(
                f"| {s['system']} | {_fmt(s['unanswerable_handled'])} | {_fmt(s['correct_abstention'])} "
                f"| {_fmt(s['false_abstention'])} "
                f"| {_fmt(s['error_rate'])} | {_fmt(s['mean_latency_seconds'], 2)} "
                f"| {_fmt(s['median_latency_seconds'], 2)} | {_fmt(s['mean_llm_calls'], 1)} "
                f"| {_fmt(s['mean_total_tokens'], 0)} | {_fmt(s['usage_complete_rate'])} |")
        lines += ["", "### By scope", "",
                  "| System | Scope | n | Correctness | Cited recall | Cited full cov. | Completeness | Latency (s) |",
                  "|---|---|---|---|---|---|---|---|"]
        for s in (s for s in report["by_scope"] if s["split"] == split):
            lines.append(
                f"| {s['system']} | {s['scope']} | {s['n']} | {_fmt(s['correctness_score'])} "
                f"| {_fmt(s['cited_recall'])} | {_fmt(s['cited_full_coverage'])} | {_fmt(s['completeness'])} "
                f"| {_fmt(s['mean_latency_seconds'], 2)} |")
        gaps = [g for g in report["routing_gap"] if g["split"] == split]
        if gaps:
            g = gaps[0]
            lines += ["", f"### Routing gap (predicted minus oracle, n={g['n']}, router accuracy "
                      f"{_fmt(g['router_accuracy'])})", "", "| Metric | Predicted | Oracle | Gap |", "|---|---|---|---|"]
            for metric, v in g.items():
                if isinstance(v, dict):
                    lines.append(f"| {metric} | {_fmt(v['predicted'])} | {_fmt(v['oracle'])} | {_fmt(v['gap'])} |")
        lines.append("")
    if "human_agreement" in report:
        h = report["human_agreement"]
        lines += ["## Judge and human agreement", "",
                  f"- Items: {h['n']}; exact agreement {_fmt(h['exact_agreement'])}; Cohen's kappa {_fmt(h['cohen_kappa'])}",
                  ""]
    return "\n".join(lines)
