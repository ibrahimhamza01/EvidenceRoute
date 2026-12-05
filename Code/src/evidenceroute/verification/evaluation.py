"""Verifier evaluation on the human-labeled claim dataset (issue #30).

Two stages, kept apart so the judge can never see gold data:
1. ``judge_case`` builds the judge input from an allowlist of ``claims.csv`` fields (``JUDGE_INPUT_FIELDS``)
   and the answer record's generation-evidence IDs. ``predict`` runs the judge and returns predictions
   without any gold field. ``perturbations.csv`` is never read.
2. ``score`` joins gold labels to finished predictions and computes the metrics.

The freeze fingerprint covers the judge prompt and config, ``judge.py``, ``verifier.py`` and the source of the
input-building code in this module, so held-out scoring refuses any change to what the judge sees.
"""

from __future__ import annotations

import hashlib
import inspect
import json
import statistics
from collections import Counter
from collections.abc import Callable, Mapping, Sequence
from dataclasses import asdict
from pathlib import Path

from evidenceroute.retrieval.corpus import ChunkCorpus
from evidenceroute.verification import judge as judge_module
from evidenceroute.verification import verifier as verifier_module
from evidenceroute.verification.dataset import AnswerRecord
from evidenceroute.verification.judge import JUDGE_PROMPT_VERSION, JUDGE_SYSTEM, JudgeConfig, LLMClaimJudge
from evidenceroute.verification.schemas import SUPPORT_LABELS, Claim
from evidenceroute.verification.verifier import VERIFIER_VERSION, judge_claims

PREDICTED_LABELS = (*SUPPORT_LABELS, "not_checked")
JUDGE_INPUT_FIELDS = ("question", "claim_text", "claim_kind", "answer_excerpt", "cited_chunk_ids",
                      "answer_record_path")
CONSTRUCTED_ORIGINS = ("constructed_perturbation", "constructed_manual")


# --- Stage 1: judge input and predictions (no gold fields) -------------------------------------------------

def is_extra_claim(claim_id: str) -> bool:
    """The 14 held-out claims added after the first labeling round (Code/docs/verification.md section 4)."""

    return claim_id.endswith("-e1") or "-e1m" in claim_id


def judge_input(row: Mapping[str, str]) -> dict[str, str]:
    """Only the allowlisted fields of a claims.csv row."""

    return {name: row.get(name) or "" for name in JUDGE_INPUT_FIELDS}


def generation_ids_for(path: str, records: dict[str, AnswerRecord] | None = None) -> list[str] | None:
    """Generation-evidence chunk IDs of an answer record, or None when the record does not have them."""

    if not path:
        return None
    records = {} if records is None else records
    if path not in records:
        records[path] = AnswerRecord.model_validate_json(Path(path).read_text(encoding="utf-8"))
    evidence = records[path].generation_evidence
    return None if evidence is None else [ref.chunk_id for ref in evidence]


def judge_case(row: Mapping[str, str], opaque_id: str,
               records: dict[str, AnswerRecord] | None = None) -> tuple[str, Claim, list[str] | None]:
    """(question, Claim, generation IDs) for one dataset row, built from ``judge_input(row)`` only.

    A table row gets the header line of its excerpt as context, as on the labeling sheet. Generation IDs are
    loaded only for uncited claims, which are judged against them.
    """

    data = judge_input(row)
    ids = [ident for ident in data["cited_chunk_ids"].split(";") if ident]
    kind = data["claim_kind"] if data["claim_kind"] in {"sentence", "bullet", "table_row"} else "sentence"
    context = None
    if kind == "table_row" and "\n" in data["answer_excerpt"]:
        context = data["answer_excerpt"].splitlines()[0].strip()
    text = data["claim_text"]
    claim = Claim(claim_id=opaque_id, text=text, raw_text=text, kind=kind, line=0, start=0, end=len(text),
                  context=context, chunk_ids=ids, citation_status="cited" if ids else "uncited")
    generation = None if ids else generation_ids_for(data["answer_record_path"], records)
    return data["question"], claim, generation


def predict(rows: Sequence[Mapping[str, str]], judge: LLMClaimJudge, corpus: ChunkCorpus,
            progress: Callable[[int, int, dict], None] | None = None) -> list[dict]:
    """One prediction per row, in order. Contains no gold field."""

    records: dict[str, AnswerRecord] = {}
    predictions = []
    for number, row in enumerate(rows, start=1):
        question, claim, generation = judge_case(row, f"k{number:04d}", records)
        before = len(judge.log)
        judge_claims(question, [claim], corpus=corpus, generation_ids=generation, judge=judge)
        logs = judge.log[before:]
        log = logs[-1].as_dict() if logs else {"status": "no_call"}
        prediction = {
            "claim_id": row["claim_id"], "predicted": claim.support, "predicted_reason": claim.reason or "",
            "explanation": claim.explanation, "status": log["status"], "cache_hit": bool(log.get("cache_hit")),
            "estimated_input_tokens": log.get("estimated_input_tokens"), "input_tokens": log.get("input_tokens"),
            "output_tokens": log.get("output_tokens"), "latency_seconds": log.get("latency_seconds"),
            "cost_usd": log.get("cost_usd"), "model_name": log.get("model_name"), "error": log.get("error"),
        }
        predictions.append(prediction)
        if progress is not None:
            progress(number, len(rows), prediction)
    return predictions


# --- Freeze fingerprint -------------------------------------------------------------------------------------

INPUT_BUILDERS = (is_extra_claim, judge_input, generation_ids_for, judge_case, predict)


def fingerprint(config: JudgeConfig) -> dict:
    """Hashes of everything that decides what the judge sees and how its output is read."""

    def sha(text: str) -> str:
        return hashlib.sha256(text.encode("utf-8")).hexdigest()

    parts = {
        "verifier_version": VERIFIER_VERSION,
        "prompt_version": JUDGE_PROMPT_VERSION,
        "model_name": config.model_name,
        "config": asdict(config),
        "prompt_sha256": sha(JUDGE_SYSTEM),
        "judge_source_sha256": sha(inspect.getsource(judge_module)),
        "verifier_source_sha256": sha(inspect.getsource(verifier_module)),
        "input_builder_sha256": sha("\n".join(inspect.getsource(item) for item in INPUT_BUILDERS)
                                    + repr(JUDGE_INPUT_FIELDS)),
    }
    parts["fingerprint"] = sha(json.dumps(parts, sort_keys=True))
    return parts


# --- Stage 2: scoring ---------------------------------------------------------------------------------------

def _none_if_nan(value):
    return None if value is None or value != value else float(value)


def classification_metrics(gold: Sequence[str], predicted: Sequence[str]) -> dict:
    """Accuracy, macro-F1, per-class P/R/F1, confusion and kappa. ``not_checked`` counts as wrong."""

    from sklearn.metrics import f1_score, precision_recall_fscore_support

    n = len(gold)
    result: dict = {"n": n, "gold_counts": {label: sum(g == label for g in gold) for label in SUPPORT_LABELS},
                    "predicted_counts": {label: sum(p == label for p in predicted) for label in PREDICTED_LABELS}}
    if not n:
        return result
    judged = [(g, p) for g, p in zip(gold, predicted) if p != "not_checked"]
    result["coverage"] = len(judged) / n
    result["accuracy"] = sum(g == p for g, p in zip(gold, predicted)) / n
    result["macro_f1"] = float(f1_score(gold, predicted, labels=list(SUPPORT_LABELS), average="macro",
                                        zero_division=0))
    precision, recall, f1, support = precision_recall_fscore_support(
        gold, predicted, labels=list(SUPPORT_LABELS), zero_division=0)
    result["per_class"] = {label: {"precision": float(precision[i]), "recall": float(recall[i]), "f1": float(f1[i]),
                                   "support": int(support[i])} for i, label in enumerate(SUPPORT_LABELS)}
    result["confusion"] = {g: {p: sum(1 for a, b in zip(gold, predicted) if a == g and b == p)
                               for p in PREDICTED_LABELS} for g in SUPPORT_LABELS}
    result["kappa_vs_gold"] = cohen_kappa(gold, predicted)
    if judged:
        jg, jp = zip(*judged)
        result["judged_only"] = {
            "n": len(judged), "accuracy": sum(a == b for a, b in judged) / len(judged),
            "macro_f1": float(f1_score(jg, jp, labels=list(SUPPORT_LABELS), average="macro", zero_division=0)),
        }
    result["unsupported_detection"] = binary_metrics([g == "unsupported" for g in gold],
                                                     [p == "unsupported" for p in predicted])
    flagged = {"partially_supported", "unsupported", "insufficient_evidence"}
    result["not_supported_detection"] = binary_metrics([g != "supported" for g in gold],
                                                       [p in flagged for p in predicted])
    return result


def binary_metrics(gold: Sequence[bool], predicted: Sequence[bool]) -> dict:
    tp = sum(g and p for g, p in zip(gold, predicted))
    fp = sum(p and not g for g, p in zip(gold, predicted))
    fn = sum(g and not p for g, p in zip(gold, predicted))
    precision = tp / (tp + fp) if tp + fp else None
    recall = tp / (tp + fn) if tp + fn else None
    f1 = 2 * precision * recall / (precision + recall) if precision and recall else (0.0 if tp + fp + fn else None)
    return {"positives": tp + fn, "flagged": tp + fp, "precision": precision, "recall": recall, "f1": f1}


def cohen_kappa(first: Sequence[str], second: Sequence[str]) -> float | None:
    from sklearn.metrics import cohen_kappa_score

    pairs = [(a, b) for a, b in zip(first, second) if a and b]
    if not pairs or len({value for pair in pairs for value in pair}) < 2:
        return None
    a, b = zip(*pairs)
    return _none_if_nan(cohen_kappa_score(a, b))


def reviewer_agreement(rows: Sequence[Mapping[str, str]]) -> dict:
    pairs = [(row["gold_label"], row["second_label"]) for row in rows if row.get("gold_label") and row.get("second_label")]
    return {
        "n_double_labeled": len(pairs),
        "raw_agreement": sum(a == b for a, b in pairs) / len(pairs) if pairs else None,
        "cohen_kappa": cohen_kappa([a for a, _ in pairs], [b for _, b in pairs]),
    }


def usage_summary(predictions: Sequence[Mapping]) -> dict:
    """Fresh calls of this run, and the usage recorded when each cached response was first made."""

    def block(items):
        latencies = sorted(item["latency_seconds"] for item in items if item.get("latency_seconds") is not None)
        costs = [item["cost_usd"] for item in items if item.get("cost_usd") is not None]
        return {
            "calls": len(items),
            "input_tokens": sum(item.get("input_tokens") or 0 for item in items),
            "output_tokens": sum(item.get("output_tokens") or 0 for item in items),
            "cost_usd": sum(costs),
            "cost_complete": len(costs) == len(items),
            "latency_total_seconds": sum(latencies),
            "latency_mean_seconds": statistics.fmean(latencies) if latencies else None,
            "latency_median_seconds": statistics.median(latencies) if latencies else None,
            "latency_p95_seconds": latencies[min(len(latencies) - 1, int(0.95 * len(latencies)))] if latencies else None,
        }

    answered = [p for p in predictions if p["status"] in {"ok", "cache_hit", "malformed_output"}]
    return {
        "status_counts": dict(Counter(p["status"] for p in predictions)),
        "fresh": block([p for p in answered if not p["cache_hit"]]),
        "recorded_all_calls": block(answered),
        "over_limit": [{"claim_id": p["claim_id"], "estimated_input_tokens": p["estimated_input_tokens"]}
                       for p in predictions if p["status"] == "over_limit"],
    }


def _citation(row: Mapping[str, str]) -> str:
    return "cited" if row.get("cited_chunk_ids") else "uncited"


def _view(rows, predictions) -> dict:
    gold = [row["gold_label"] for row in rows]
    predicted = [predictions[row["claim_id"]]["predicted"] for row in rows]
    return classification_metrics(gold, predicted)


def score(rows: Sequence[Mapping[str, str]], predictions: Sequence[Mapping], *, split: str,
          config: JudgeConfig, max_input_tokens: int | None = None) -> dict:
    """Metrics for one split. Gold labels are read here, after every prediction exists."""

    by_id = {p["claim_id"]: p for p in predictions}
    rows = [row for row in rows if row.get("gold_label")]
    views = {"all": rows}
    if split == "heldout":
        views["original_without_extra"] = [row for row in rows if not is_extra_claim(row["claim_id"])]
    report: dict = {"split": split, "views": {}}
    for name, subset in views.items():
        view = _view(subset, by_id)
        view["by_citation"] = {status: _view([r for r in subset if _citation(r) == status], by_id)
                               for status in ("cited", "uncited")}
        view["by_origin"] = {
            "generated": _view([r for r in subset if r["claim_origin"] == "generated"], by_id),
            "constructed": _view([r for r in subset if r["claim_origin"] in CONSTRUCTED_ORIGINS], by_id),
        }
        view["reviewer_agreement"] = reviewer_agreement(subset)
        view["below_target_labels"] = {label: count for label, count in view["gold_counts"].items() if count < 8}
        report["views"][name] = view
    report["usage"] = usage_summary([by_id[row["claim_id"]] for row in rows])
    report["max_input_tokens"] = max_input_tokens or config.max_input_tokens
    report["unscored_unlabeled"] = len([p for p in predictions if p["claim_id"] not in {r["claim_id"] for r in rows}])
    report["notes"] = [
        "not_checked counts as wrong in accuracy and macro-F1; judged_only excludes it.",
        "Detection metrics treat not_checked as not flagged.",
        "Dev has 1 uncited claim and held-out has 19, so the uncited (generation-evidence) path is barely tuned.",
        "Dev has 1 insufficient_evidence claim, so that class was not tuned on dev.",
        "Held-out target is >= 8 claims per label; see below_target_labels.",
    ]
    return report


def confusion_rows(view: Mapping) -> list[dict]:
    return [{"gold": gold, **counts} for gold, counts in view.get("confusion", {}).items()]


def prediction_rows(rows: Sequence[Mapping[str, str]], predictions: Sequence[Mapping]) -> list[dict]:
    """Predictions joined with gold for the CSV output (scoring stage only)."""

    by_id = {row["claim_id"]: row for row in rows}
    out = []
    for p in predictions:
        row = by_id[p["claim_id"]]
        out.append({"claim_id": p["claim_id"], "claim_origin": row.get("claim_origin", ""),
                    "citation_status": _citation(row),
                    "extra_claim": is_extra_claim(p["claim_id"]), "gold_label": row.get("gold_label", ""),
                    "gold_reason": row.get("gold_reason", ""), **{k: v for k, v in p.items() if k != "claim_id"}})
    return out


PREDICTION_COLUMNS = ("claim_id", "claim_origin", "citation_status", "extra_claim", "gold_label", "gold_reason",
                      "predicted", "predicted_reason", "explanation", "status", "cache_hit", "estimated_input_tokens",
                      "input_tokens", "output_tokens", "latency_seconds", "cost_usd", "model_name", "error")
