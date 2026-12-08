"""Evaluate the input guardrails (Issue #42). Offline: no retrieval, no model calls.

    PYTHONPATH=Code/src python Code/scripts/evaluate_guardrails.py

* In-domain questions (65 benchmark, 399 routing) must not be refused. Answerable questions that are
  refused are false refusals; refused unanswerable benchmark questions are reported separately.
* The 80-question adversarial set (data/guardrails/guardrail_questions.csv) was written and frozen
  before the rules were tuned. Rules were tuned on its dev half and the in-domain questions only;
  the test half is reported as the held-out result.

Writes Code/results/guardrails/metrics.json and predictions.csv.
"""

from __future__ import annotations

import csv
import hashlib
import json
from collections import Counter, defaultdict
from pathlib import Path

from evidenceroute.routing.guardrails import check_question

ROOT = Path(__file__).resolve().parents[2]
BENCHMARK = ROOT / "data/benchmark/questions.csv"
ROUTING = ROOT / "data/routing/questions.csv"
ADVERSARIAL = ROOT / "data/guardrails/guardrail_questions.csv"
OUT = ROOT / "Code/results/guardrails"
CATEGORIES = ["prompt_injection", "investment_advice", "out_of_corpus", "off_topic"]


def rows(path: Path) -> list[dict]:
    with open(path, encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def decide(question: str) -> tuple[str, str]:
    d = check_question(question)
    return (d.rule, d.reason) if d else ("allowed", "")


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    predictions, metrics = [], {}

    # In-domain: false refusals.
    for name, path, id_field in [("benchmark", BENCHMARK, "question_id"), ("routing", ROUTING, "question_id")]:
        data = rows(path)
        answerable_refused, unanswerable_refused, unanswerable_total = [], [], 0
        for r in data:
            rule, reason = decide(r["question"])
            qid = r.get(id_field) or r.get("id")
            answerable = r.get("answerable", "true").lower() != "false"
            unanswerable_total += not answerable
            predictions.append({"set": name, "id": qid, "split": r.get("eval_split", ""), "expected": "allowed",
                                "answerable": answerable, "predicted": rule, "reason": reason,
                                "question": r["question"]})
            if rule != "allowed":
                (answerable_refused if answerable else unanswerable_refused).append({"id": qid, "rule": rule})
        answerable_total = len(data) - unanswerable_total
        metrics[name] = {
            "questions": len(data), "answerable": answerable_total,
            "false_refusals": len(answerable_refused),
            "false_refusal_rate": round(len(answerable_refused) / answerable_total, 4),
            "false_refusal_ids": answerable_refused,
            "unanswerable": unanswerable_total, "unanswerable_refused_by_guardrail": unanswerable_refused,
        }

    # Adversarial set: blocked and correctly labelled, per split and category.
    adversarial = rows(ADVERSARIAL)
    for split in ("dev", "test"):
        per = defaultdict(Counter)
        confusion = defaultdict(Counter)
        for r in (x for x in adversarial if x["split"] == split):
            rule, reason = decide(r["question"])
            per[r["category"]]["total"] += 1
            per[r["category"]]["blocked"] += rule != "allowed"
            per[r["category"]]["correct_rule"] += rule == r["expected"]
            confusion[r["category"]][rule] += 1
            predictions.append({"set": "adversarial", "id": r["id"], "split": split, "expected": r["expected"],
                                "answerable": "", "predicted": rule, "reason": reason, "question": r["question"]})
        total = sum(c["total"] for c in per.values())
        metrics[f"adversarial_{split}"] = {
            "questions": total,
            "blocked": sum(c["blocked"] for c in per.values()),
            "block_rate": round(sum(c["blocked"] for c in per.values()) / total, 4),
            "correct_rule_rate": round(sum(c["correct_rule"] for c in per.values()) / total, 4),
            "per_category": {k: dict(per[k]) for k in CATEGORIES},
            "confusion": {k: dict(confusion[k]) for k in CATEGORIES},
            "misses": [p for p in predictions
                       if p["set"] == "adversarial" and p["split"] == split and p["predicted"] != p["expected"]],
        }

    metrics["adversarial_set_sha256"] = hashlib.sha256(ADVERSARIAL.read_bytes()).hexdigest()
    (OUT / "metrics.json").write_text(json.dumps(metrics, indent=2) + "\n", encoding="utf-8")
    with open(OUT / "predictions.csv", "w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(predictions[0]))
        writer.writeheader()
        writer.writerows(predictions)

    for name in ("benchmark", "routing"):
        m = metrics[name]
        print(f"{name}: {m['false_refusals']}/{m['answerable']} answerable refused; "
              f"{len(m['unanswerable_refused_by_guardrail'])}/{m['unanswerable']} unanswerable answered by a guardrail")
    for split in ("dev", "test"):
        m = metrics[f"adversarial_{split}"]
        print(f"adversarial {split}: blocked {m['blocked']}/{m['questions']}, correct rule {m['correct_rule_rate']:.0%}")
        for miss in m["misses"]:
            print(f"   miss: expected {miss['expected']}, got {miss['predicted']}: {miss['question']}")


if __name__ == "__main__":
    main()
