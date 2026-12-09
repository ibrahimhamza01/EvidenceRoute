"""Evaluation helpers for the prompted LLM router (Issue #36). Used by ``Code/scripts/evaluate_llm_router.py``.

Stage 1 (``predict_dataset``) gives the router question strings only. Labels are joined afterwards, when the
prediction records are built. Stage 2 (``build_report``) scores the records, compares them with the frozen
baselines and is pure: it can be rerun from committed prediction CSVs without any model call.

Failure handling in metrics: a question without a valid scope (``invalid_output``, ``provider_failure`` or
``budget_exhausted``) gets the pseudo-label ``no_prediction``. It counts as incorrect for accuracy and stays in
the denominator. For per-class metrics it is a miss of its true class (lowers recall) and is not a prediction of
any class (precision unchanged). Macro-F1 is the unweighted mean of the three real classes' F1. Valid-only
metrics are reported separately, next to coverage.
"""

from __future__ import annotations

import csv
import inspect
import json
import math
import statistics
import time
from collections import Counter
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path

from evidenceroute.routing import llm_router
from evidenceroute.routing.llm_router import (
    LABELS,
    MOCK_MODEL,
    MODES,
    FewShotExample,
    LLMRouter,
    LLMRouterConfig,
    file_sha256,
    prompt_template,
    sha256_text,
)

ROOT = llm_router.ROOT
BENCHMARK_QUESTIONS = ROOT / "data/benchmark/questions.csv"
ROUTING_QUESTIONS = ROOT / "data/routing/questions.csv"
RESULTS_DIR = ROOT / "Code/results"
ROUTING_FULL = RESULTS_DIR / "routing_full/metrics.json"
ROUTING_TRANSFORMER = RESULTS_DIR / "routing_transformer/metrics.json"
ROUTING_TRANSFORMER_PLUS_DEV = RESULTS_DIR / "routing_transformer_plus_dev/metrics.json"

NO_PREDICTION = "no_prediction"
FAILURE_STATUSES = ("invalid_output", "provider_failure", "budget_exhausted")
DATASETS = {
    "benchmark_heldout": {"short": "benchmark", "n": 21, "source": "data/benchmark/questions.csv eval_split=heldout"},
    "routing_test": {"short": "routing", "n": 112, "source": "data/routing/questions.csv split=eval"},
    "dev": {"short": "dev", "n": 44, "source": "data/benchmark/questions.csv eval_split=dev"},
}
TEST_DATASETS = ("benchmark_heldout", "routing_test")
PLANS = {
    "test": [(d, m) for d in TEST_DATASETS for m in MODES],  # 21*2 + 112*2 = 266 predictions
    "dev": [("dev", m) for m in MODES],
}
PRICING = {
    "input_usd_per_million": llm_router.INPUT_USD_PER_MILLION,
    "output_usd_per_million": llm_router.OUTPUT_USD_PER_MILLION,
    "source": "project Bedrock prices for Claude Sonnet 4.5 (verification/capture.py, scripts/rlm.py)",
    "worst_case_rule": "input bytes/3 + 32 tokens (rlm.provider.estimate_input_tokens) plus max_output_tokens",
}
FAILURE_HANDLING = (
    "Failed questions (invalid_output, provider_failure, budget_exhausted) get the pseudo-label no_prediction: "
    "incorrect for accuracy and kept in its denominator; a miss of the true class for per-class recall; no effect "
    "on per-class precision; macro-F1 is the mean F1 of the three real classes (sklearn labels=the three scopes, "
    "zero_division=0). valid_only metrics use answered questions only and are reported next to coverage."
)
PREDICTION_COLUMNS = (
    "question_id", "dataset", "mode", "question", "model", "prompt_version", "freeze_fingerprint", "true_scope",
    "predicted_scope", "status", "error", "first_attempt_status", "attempt_statuses", "calls", "retries",
    "input_tokens", "output_tokens", "usage_complete", "latency_seconds", "original_latency_seconds",
    "estimated_cost_usd", "cost_basis", "cache_status", "fewshot_example", "raw_output",
)


# ------------------------------------------------------------------------------------------- data

def _read_csv(path: Path | str) -> list[dict]:
    with open(path, encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream))


def load_dataset(name: str, *, benchmark: Path | str = BENCHMARK_QUESTIONS, routing: Path | str = ROUTING_QUESTIONS,
                 check_count: bool = True) -> list[dict]:
    """Evaluation items ``{question_id, question, true_scope}`` in file order."""

    if name == "benchmark_heldout":
        rows = [r for r in _read_csv(benchmark) if r["eval_split"] == "heldout"]
    elif name == "dev":
        rows = [r for r in _read_csv(benchmark) if r["eval_split"] == "dev"]
    elif name == "routing_test":
        rows = [r for r in _read_csv(routing) if r["split"] == "eval"]
    else:
        raise ValueError(f"unknown dataset {name!r}")
    items = [{"question_id": r["question_id"], "question": r["question"], "true_scope": r["scope"]} for r in rows]
    if check_count and len(items) != DATASETS[name]["n"]:
        raise ValueError(f"{name}: expected {DATASETS[name]['n']} questions, found {len(items)}")
    return items


def predictions_path(out_dir: Path, dataset: str, mode: str) -> Path:
    return Path(out_dir) / f"predictions_{DATASETS[dataset]['short']}_{mode}.csv"


def confusion_path(out_dir: Path, dataset: str, mode: str) -> Path:
    return Path(out_dir) / f"confusion_{DATASETS[dataset]['short']}_{mode}.csv"


# ---------------------------------------------------------------------------------------- freeze

def router_configs(provider: str = "claude", *, max_retries: int = 2) -> dict[str, LLMRouterConfig]:
    model = MOCK_MODEL if provider == "mock" else llm_router.DEFAULT_MODEL
    return {mode: LLMRouterConfig(mode=mode, model_name=model, max_retries=max_retries) for mode in MODES}


LOADERS = (load_dataset,)


def fingerprint(configs: Mapping[str, LLMRouterConfig], examples: Sequence[FewShotExample], *,
                benchmark: Path | str = BENCHMARK_QUESTIONS, routing: Path | str = ROUTING_QUESTIONS) -> dict:
    """Hashes of everything that decides what the model sees and how its reply is read."""

    templates = {mode: prompt_template(mode, examples) for mode in MODES}
    parts = {
        "prompt_versions": {mode: configs[mode].prompt_version for mode in MODES},
        "model_name": configs["zero_shot"].model_name,
        "settings": {mode: configs[mode].settings() for mode in MODES},
        "prompt_header_sha256": sha256_text(llm_router.PROMPT_HEADER),
        "template_sha256": {mode: sha256_text(text) for mode, text in templates.items()},
        "few_shot_block_sha256": sha256_text(llm_router.few_shot_block(examples)),
        "few_shot_example_ids": [e.question_id for e in examples],
        "few_shot_salt": llm_router.FEW_SHOT_SALT,
        "router_source_sha256": sha256_text(inspect.getsource(llm_router)),
        "loader_source_sha256": sha256_text("\n".join(inspect.getsource(f) for f in LOADERS) + repr(DATASETS)),
        "benchmark_questions_sha256": file_sha256(benchmark),
        "routing_questions_sha256": file_sha256(routing),
    }
    parts["fingerprint"] = sha256_text(json.dumps(parts, sort_keys=True))
    return parts


def check_freeze(freeze_path: Path, current: Mapping) -> str | None:
    """None when test data may run, otherwise why not."""

    if not Path(freeze_path).is_file():
        return f"{freeze_path} not found: run `freeze` (and commit it) before evaluating test data"
    frozen = json.loads(Path(freeze_path).read_text(encoding="utf-8"))
    if frozen.get("fingerprint") != current["fingerprint"]:
        changed = [key for key, value in current.items() if key != "fingerprint" and frozen.get(key) != value]
        return f"the router differs from the frozen one ({', '.join(changed) or 'fingerprint'}); test run refused"
    return None


def prompts_document(examples: Sequence[FewShotExample]) -> dict:
    modes = {}
    for mode in MODES:
        template = prompt_template(mode, examples)
        modes[mode] = {"prompt_version": llm_router.PROMPT_VERSIONS[mode], "template": template,
                       "template_sha256": sha256_text(template)}
    modes["few_shot"]["few_shot_block"] = llm_router.few_shot_block(examples)
    modes["few_shot"]["few_shot_block_sha256"] = sha256_text(llm_router.few_shot_block(examples))
    return {
        "placeholder": llm_router.QUESTION_PLACEHOLDER,
        "rendering": "the question, with whitespace collapsed, replaces the placeholder; one user turn",
        "modes": modes,
        "few_shot_examples": [{"question_id": e.question_id, "scope": e.scope, "stratum": e.stratum,
                               "template_id": e.template_id, "question": e.question} for e in examples],
        "few_shot_selection": {"procedure": llm_router.FEW_SHOT_PROCEDURE, "salt": llm_router.FEW_SHOT_SALT,
                               "strata": [list(s) for s in llm_router.FEW_SHOT_STRATA],
                               "corpus_wide_cue_regex": llm_router.CORPUS_WIDE_CUE.pattern},
        "confidence": "not requested; RouterResult.confidence is always None",
    }


# ------------------------------------------------------------------------------------ prediction

def predict_dataset(router: LLMRouter, items: Sequence[Mapping], dataset: str, fingerprint_id: str,
                    fewshot_ids: set[str], progress: Callable[[int, int, dict], None] | None = None) -> list[dict]:
    """Classify every item. The router receives the question string only; labels are joined into the record."""

    rows = []
    for number, item in enumerate(items, start=1):
        prediction = router.classify(item["question"])
        row = {
            "question_id": item["question_id"], "dataset": dataset, "mode": router.config.mode,
            "question": prediction.question, "model": router.config.model_name,
            "prompt_version": router.config.prompt_version, "freeze_fingerprint": fingerprint_id,
            "true_scope": item["true_scope"], "predicted_scope": prediction.scope,
            "status": prediction.status, "error": prediction.error,
            "first_attempt_status": prediction.first_attempt_status,
            "attempt_statuses": ";".join(a.status for a in prediction.attempts),
            "calls": prediction.calls, "retries": prediction.retries,
            "input_tokens": prediction.input_tokens, "output_tokens": prediction.output_tokens,
            "usage_complete": prediction.usage_complete,
            "latency_seconds": _round(prediction.latency_seconds),
            "original_latency_seconds": _round(prediction.original_latency_seconds),
            "estimated_cost_usd": _round(prediction.cost_usd), "cost_basis": prediction.cost_basis,
            "cache_status": prediction.cache_status,
            "fewshot_example": item["question_id"] in fewshot_ids,
            "raw_output": prediction.raw_output,
        }
        rows.append(row)
        if progress:
            progress(number, len(items), row)
    return rows


FLOAT_DECIMALS = 8


def _round(value: float | None) -> float | None:
    """Records are rounded once, when made, so a run and a rescore from its CSVs give identical metrics."""

    return None if value is None else round(float(value), FLOAT_DECIMALS)


def _cell(value) -> str:
    if value is None:
        return ""
    if isinstance(value, bool):
        return "true" if value else "false"
    if isinstance(value, float):
        return repr(round(value, FLOAT_DECIMALS))
    return str(value)


def write_csv(path: Path, rows: Sequence[Mapping], columns: Sequence[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(columns), lineterminator="\n")
        writer.writeheader()
        for row in rows:
            writer.writerow({c: _cell(row.get(c)) for c in columns})


def _int(value) -> int | None:
    return None if value in (None, "") else int(value)


def _float(value) -> float | None:
    return None if value in (None, "") else float(value)


def read_predictions(path: Path) -> list[dict]:
    """Typed prediction records from a committed CSV."""

    rows = []
    for row in _read_csv(path):
        rows.append({**row, "predicted_scope": row["predicted_scope"] or None, "error": row["error"] or None,
                     "calls": _int(row["calls"]), "retries": _int(row["retries"]),
                     "input_tokens": _int(row["input_tokens"]), "output_tokens": _int(row["output_tokens"]),
                     "usage_complete": row["usage_complete"] == "true",
                     "latency_seconds": _float(row["latency_seconds"]),
                     "original_latency_seconds": _float(row["original_latency_seconds"]),
                     "estimated_cost_usd": _float(row["estimated_cost_usd"]),
                     "fewshot_example": row["fewshot_example"] == "true"})
    return rows


def validate_records(rows: Sequence[Mapping], dataset: str, mode: str, items: Sequence[Mapping]) -> str | None:
    """None when the records cover every planned question exactly once with a final status."""

    ids = [row["question_id"] for row in rows]
    expected = [item["question_id"] for item in items]
    if len(ids) != len(set(ids)):
        return f"{dataset}/{mode}: duplicate question_id records"
    if set(ids) != set(expected):
        missing, extra = sorted(set(expected) - set(ids)), sorted(set(ids) - set(expected))
        return f"{dataset}/{mode}: records do not match the planned questions (missing {missing[:5]}, extra {extra[:5]})"
    truth = {item["question_id"]: item["true_scope"] for item in items}
    for row in rows:
        if row["dataset"] != dataset or row["mode"] != mode:
            return f"{dataset}/{mode}: record {row['question_id']} belongs to {row['dataset']}/{row['mode']}"
        if row["true_scope"] != truth[row["question_id"]]:
            return f"{dataset}/{mode}: true_scope of {row['question_id']} differs from the dataset"
        if row["status"] not in llm_router.STATUSES:
            return f"{dataset}/{mode}: record {row['question_id']} has non-final status {row['status']!r}"
        if (row["status"] == "ok") != (row["predicted_scope"] in LABELS):
            return f"{dataset}/{mode}: record {row['question_id']} has status {row['status']} with scope {row['predicted_scope']!r}"
    return None


# --------------------------------------------------------------------------------------- metrics

def scope_metrics(true: Sequence[str], predicted: Sequence[str | None]) -> dict:
    """Primary metrics over every planned question; a missing prediction is ``no_prediction``."""

    from sklearn.metrics import precision_recall_fscore_support

    labels = [p if p in LABELS else NO_PREDICTION for p in predicted]
    n = len(true)
    correct = sum(t == p for t, p in zip(true, labels))
    result: dict = {"n": n, "correct": correct, "incorrect": n - correct,
                    "accuracy": correct / n if n else None}
    if n:
        precision, recall, f1, support = precision_recall_fscore_support(true, labels, labels=list(LABELS),
                                                                         zero_division=0)
        result["macro_f1"] = float(sum(f1) / len(LABELS))
        result["per_class"] = {label: {"precision": float(precision[i]), "recall": float(recall[i]),
                                       "f1": float(f1[i]), "support": int(support[i])}
                               for i, label in enumerate(LABELS)}
    else:
        result["macro_f1"], result["per_class"] = None, {}
    result["confusion"] = {t: {p: sum(1 for a, b in zip(true, labels) if a == t and b == p)
                               for p in (*LABELS, NO_PREDICTION)} for t in LABELS}
    return result


def _p95(values: Sequence[float]) -> float | None:
    """Nearest-rank 95th percentile."""

    if not values:
        return None
    ordered = sorted(values)
    return ordered[max(0, math.ceil(0.95 * len(ordered)) - 1)]


def _usage_block(rows: Sequence[Mapping], latency_key: str) -> dict:
    latencies = [row[latency_key] for row in rows if row.get(latency_key) is not None]
    cost = sum(row.get("estimated_cost_usd") or 0.0 for row in rows)
    return {
        "classifications": len(rows),
        "calls": sum(row.get("calls") or 0 for row in rows),
        "input_tokens": sum(row.get("input_tokens") or 0 for row in rows),
        "output_tokens": sum(row.get("output_tokens") or 0 for row in rows),
        "usage_complete": all(row.get("usage_complete") for row in rows),
        "estimated_cost_usd": cost,
        "cost_per_classification_usd": cost / len(rows) if rows else None,
        "latency_mean_seconds": statistics.fmean(latencies) if latencies else None,
        "latency_median_seconds": statistics.median(latencies) if latencies else None,
        "latency_p95_seconds": _p95(latencies),
    }


def usage_summary(rows: Sequence[Mapping]) -> dict:
    """Live calls of the run that made the records, kept apart from cache hits (original-call usage)."""

    live = [row for row in rows if row["cache_status"] != "hit" and (row.get("calls") or 0) > 0]
    hits = [row for row in rows if row["cache_status"] == "hit"]
    return {
        "live": _usage_block(live, "latency_seconds"),
        "cache_hit_original_call": _usage_block(hits, "original_latency_seconds"),
        "no_call": sum(1 for row in rows if row["cache_status"] != "hit" and not row.get("calls")),
        "latency_note": "live latency is wall time over all attempts (retries included) of one classification; "
                        "cache hits report the latency recorded when the response was first made, separately",
    }


def failure_rates(rows: Sequence[Mapping]) -> dict:
    """First-attempt vs final failure rates, so retries cannot hide how often the prompt fails."""

    attempted = [row for row in rows if row["cache_status"] == "hit" or (row.get("calls") or 0) > 0]
    first = Counter(row["first_attempt_status"] for row in attempted if row.get("first_attempt_status"))
    final = Counter(row["status"] for row in rows)
    n_att, n = len(attempted), len(rows)
    return {
        "questions": n, "attempted": n_att,
        "first_attempt": {"invalid_output": first.get("invalid_output", 0),
                          "provider_failure": first.get("provider_failure", 0),
                          "invalid_output_rate": first.get("invalid_output", 0) / n_att if n_att else None,
                          "provider_failure_rate": first.get("provider_failure", 0) / n_att if n_att else None},
        "final": {status: final.get(status, 0) for status in llm_router.STATUSES}
                 | {"invalid_output_rate": final.get("invalid_output", 0) / n if n else None,
                    "provider_failure_rate": final.get("provider_failure", 0) / n if n else None},
        "recovered_by_retry": sum(1 for row in attempted if row.get("first_attempt_status") not in (None, "ok")
                                  and row["status"] == "ok"),
        "attempts_by_status": dict(Counter(s for row in rows for s in (row.get("attempt_statuses") or "").split(";") if s)),
    }


def score_rows(rows: Sequence[Mapping]) -> dict:
    true = [row["true_scope"] for row in rows]
    predicted = [row["predicted_scope"] if row["status"] == "ok" else None for row in rows]
    status_counts = {status: sum(row["status"] == status for row in rows) for status in llm_router.STATUSES}
    valid = [(t, p) for t, p in zip(true, predicted) if p is not None]
    report = {
        "primary": scope_metrics(true, predicted),
        "status_counts": status_counts,
        "coverage": len(valid) / len(rows) if rows else None,
        "valid_only": scope_metrics([t for t, _ in valid], [p for _, p in valid]) if valid else {"n": 0},
        "failure_rates": failure_rates(rows),
        "usage": usage_summary(rows),
    }
    report["primary"]["invalid_output"] = status_counts["invalid_output"]
    report["primary"]["provider_failure"] = status_counts["provider_failure"]
    report["primary"]["budget_exhausted"] = status_counts["budget_exhausted"]
    return report


def confusion_rows(metrics: Mapping) -> list[dict]:
    return [{"true \\ predicted": t, **metrics["confusion"][t]} for t in LABELS]


CONFUSION_COLUMNS = ("true \\ predicted", *LABELS, NO_PREDICTION)


def zero_vs_few(zero: Sequence[Mapping], few: Sequence[Mapping]) -> dict:
    few_by_id = {row["question_id"]: row for row in few}
    pairs = [(z, few_by_id[z["question_id"]]) for z in zero if z["question_id"] in few_by_id]

    def label(row):
        return row["predicted_scope"] if row["status"] == "ok" else row["status"]

    differ = [{"question_id": z["question_id"], "true_scope": z["true_scope"], "zero_shot": label(z),
               "few_shot": label(f)} for z, f in pairs if label(z) != label(f)]
    return {"n": len(pairs), "agree": len(pairs) - len(differ), "disagree": len(differ),
            "zero_only_correct": sum(1 for d in differ if d["zero_shot"] == d["true_scope"]),
            "few_only_correct": sum(1 for d in differ if d["few_shot"] == d["true_scope"]),
            "disagreements": differ}


# ------------------------------------------------------------------------------------- baselines

BASELINES = (
    # key, classifier, training data, n_train, epoch selection, seed
    ("logreg_dev44", "TF-IDF + Logistic Regression", "44 benchmark dev questions (#18)", 44, "n/a", 42),
    ("logreg_routing287", "TF-IDF + Logistic Regression", "287 routing train questions (#23 main)", 287, "n/a", 42),
    ("logreg_combined331", "TF-IDF + Logistic Regression", "331 = 287 routing train + 44 dev (#23 follow-up)", 331, "n/a", 42),
    ("naive_bayes_dev44", "TF-IDF + Naive Bayes", "44 benchmark dev questions (#18)", 44, "n/a", "n/a"),
    ("naive_bayes_routing287", "TF-IDF + Naive Bayes", "287 routing train questions (#23 main)", 287, "n/a", "n/a"),
    ("naive_bayes_combined331", "TF-IDF + Naive Bayes", "331 = 287 routing train + 44 dev (#23 follow-up)", 331, "n/a", "n/a"),
)
DISTILBERT = (
    # key prefix, training data, n_train, epoch selection, committed file
    ("distilbert_routing287", "287 routing train questions (#23 main)", 287,
     "best of 5 epochs by macro-F1 on the 44 dev questions (selected epochs 4/5/4 for seeds 42/43/44)",
     ROUTING_TRANSFORMER),
    ("distilbert_combined331", "331 = 287 routing train + 44 dev (#23 follow-up)", 331,
     "fixed 5 epochs, no selection set (follow-up decided after the main result)", ROUTING_TRANSFORMER_PLUS_DEV),
)
SEEDS = ("42", "43", "44")
COMMITTED_KEY = {"benchmark_heldout": "heldout", "routing_test": "routing_test"}
LATENCY_NOTE = ("inference latency from the committed #18/#23 runs (DistilBERT on Apple MPS); not a controlled "
                "comparison with Bedrock API latency. No per-request API charge; local compute is not free.")


def _load(path: Path) -> dict:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def _confusion_list(confusion: Mapping) -> list[list[int]]:
    return [[confusion[t][p] for p in LABELS] for t in LABELS]


def per_question_from_misrouted(block: Mapping, items: Sequence[Mapping]) -> tuple[dict | None, str]:
    """Rebuild per-question predictions from a committed complete error list, or explain why that is unavailable.

    Listed questions take the listed prediction, every other question its true label. Used only when the list
    is complete (its length equals the committed error count), its true labels match the dataset, and the rebuilt
    confusion matrix equals the committed one.
    """

    misrouted = block.get("misrouted")
    if not isinstance(misrouted, list):
        return None, "unavailable: no committed per-question list"
    errors = str(block.get("errors", ""))
    if not errors.split("/")[0].isdigit() or int(errors.split("/")[0]) != len(misrouted):
        return None, "unavailable: committed error list is incomplete"
    truth = {item["question_id"]: item["true_scope"] for item in items}
    predicted = dict(truth)
    for entry in misrouted:
        qid = entry.get("question_id")
        if qid not in truth or entry.get("true") != truth[qid]:
            return None, "unavailable: committed error list does not match this dataset"
        predicted[qid] = entry.get("predicted")
    rebuilt = scope_metrics([truth[q] for q in truth], [predicted[q] for q in truth])
    if _confusion_list(rebuilt["confusion"]) != block.get("confusion_matrix"):
        return None, "unavailable: rebuilt predictions do not reproduce the committed confusion matrix"
    return predicted, "rebuilt from the committed misrouted list"


def recompute_dev_baseline(kind: str, items: Sequence[Mapping], benchmark: Path | str) -> tuple[dict, float]:
    """The frozen #18 dev-trained router via ``load_router`` (deterministic refit on 44 dev, seed 42; not retraining
    a new model). Returns per-question predictions and inference ms per question on this machine."""

    from evidenceroute.routing.strategies import load_router

    router = load_router(kind, questions=Path(benchmark))
    questions = [item["question"] for item in items]
    started = time.perf_counter()
    results = router.predict_many(questions)
    elapsed = time.perf_counter() - started
    return ({item["question_id"]: r.scope for item, r in zip(items, results)},
            1000 * elapsed / len(items) if items else 0.0)


def baseline_results(dataset: str, items: Sequence[Mapping], *, benchmark: Path | str = BENCHMARK_QUESTIONS,
                     paths: Mapping[str, Path] | None = None) -> list[dict]:
    """One entry per baseline configuration (and DistilBERT seed / mean) for this dataset. Nothing is retrained."""

    paths = {"full": ROUTING_FULL, "main": ROUTING_TRANSFORMER, "plus_dev": ROUTING_TRANSFORMER_PLUS_DEV,
             **(paths or {})}
    key = COMMITTED_KEY[dataset]
    full, main, plus = _load(paths["full"]), _load(paths["main"]), _load(paths["plus_dev"])
    n = len(items)
    out = []
    for name, classifier, training, n_train, selection, seed in BASELINES:
        kind = "logreg" if name.startswith("logreg") else "naive_bayes"
        entry = {"key": name, "classifier": classifier, "training_data": training, "n_train": n_train,
                 "epoch_selection": selection, "seed": seed, "n_eval": n, "notes": LATENCY_NOTE}
        if name.endswith("dev44"):
            predicted, ms = recompute_dev_baseline(kind, items, benchmark)
            metrics = scope_metrics([i["true_scope"] for i in items], [predicted[i["question_id"]] for i in items])
            if dataset == "benchmark_heldout":
                committed = full["models"][kind]
                if _confusion_list(metrics["confusion"]) != committed["confusion_matrix"]:
                    predicted, why = None, "unavailable: load_router() did not reproduce the committed #18 confusion matrix"
                else:
                    why = "recomputed with load_router(); reproduces the committed #18 confusion matrix"
                entry.update(correct=sum(committed["confusion_matrix"][i][i] for i in range(3)),
                             accuracy=committed["accuracy"], macro_f1=committed["macro_f1"],
                             inference_ms_per_question=committed["latency"]["inference_ms_per_question"],
                             source="Code/results/routing_full/metrics.json", per_question=predicted,
                             per_question_source=why)
            else:
                entry.update(correct=metrics["correct"], accuracy=metrics["accuracy"], macro_f1=metrics["macro_f1"],
                             inference_ms_per_question=round(ms, 4),
                             source="recomputed by evaluate_llm_router.py with load_router() (frozen #18 config, "
                                    "seed 42, refit on the 44 dev questions; no committed result existed)",
                             per_question=predicted, per_question_source="recomputed with load_router()",
                             notes="no committed result for this cell; latency measured on the machine that ran "
                                   "the script. " + LATENCY_NOTE)
        else:
            block = (main if "routing287" in name else plus)["baselines"][kind][key]
            predicted, why = per_question_from_misrouted(block, items)
            entry.update(correct=sum(block["confusion_matrix"][i][i] for i in range(3)), accuracy=block["accuracy"],
                         macro_f1=block["macro_f1"], inference_ms_per_question=block.get("inference_ms_per_question"),
                         source=f"Code/results/{'routing_transformer' if 'routing287' in name else 'routing_transformer_plus_dev'}/metrics.json",
                         per_question=predicted, per_question_source=why)
        out.append(entry)
    for prefix, training, n_train, selection, path in DISTILBERT:
        data = main if prefix.endswith("routing287") else plus
        rel = "Code/results/routing_transformer/metrics.json" if prefix.endswith("routing287") else \
            "Code/results/routing_transformer_plus_dev/metrics.json"
        for seed in SEEDS:
            block = data["distilbert"]["seeds"][seed][key]
            predicted, why = per_question_from_misrouted(block, items)
            out.append({"key": f"{prefix}_seed{seed}", "classifier": "DistilBERT (distilbert-base-uncased)",
                        "training_data": training, "n_train": n_train, "epoch_selection": selection, "seed": seed,
                        "n_eval": n, "correct": sum(block["confusion_matrix"][i][i] for i in range(3)),
                        "accuracy": block["accuracy"], "macro_f1": block["macro_f1"],
                        "inference_ms_per_question": block.get("inference_ms_per_question"), "source": rel,
                        "per_question": predicted, "per_question_source": why, "notes": LATENCY_NOTE})
        summary = data["distilbert"]["summary"][key]
        ms = [data["distilbert"]["seeds"][s][key].get("inference_ms_per_question") for s in SEEDS]
        out.append({"key": f"{prefix}_mean", "classifier": "DistilBERT (distilbert-base-uncased)",
                    "training_data": training, "n_train": n_train, "epoch_selection": selection,
                    "seed": "mean of 42/43/44", "n_eval": n, "correct": "n/a",
                    "accuracy": summary["accuracy"]["mean"], "accuracy_std": summary["accuracy"]["std"],
                    "macro_f1": summary["macro_f1"]["mean"], "macro_f1_std": summary["macro_f1"]["std"],
                    "inference_ms_per_question": round(statistics.fmean(ms), 4) if all(ms) else "unavailable",
                    "source": rel + " (summary; std is the sample standard deviation over the 3 seeds)",
                    "per_question": None, "per_question_source": "n/a (aggregate row)",
                    "notes": "all three seeds reported; no seed selected. " + LATENCY_NOTE})
    return out


COMPARISON_COLUMNS = ("classifier", "training_data", "n_train", "epoch_selection", "seed", "n_eval", "correct",
                      "accuracy", "accuracy_std", "macro_f1", "macro_f1_std", "coverage",
                      "inference_ms_per_question", "api_usd_per_question", "source", "notes")


def claude_comparison_row(mode: str, n: int, report: Mapping | None, *, test_data: bool, model: str) -> dict:
    name = f"MOCK scope router {mode.replace('_', '-')} (test data, not Claude)" if test_data else \
        f"Claude Sonnet 4.5 {mode.replace('_', '-')} ({model or llm_router.DEFAULT_MODEL})"
    row = {"classifier": name,
           "training_data": "none (prompted; few-shot uses 6 fixed dev examples)" if mode == "few_shot"
           else "none (prompted, no examples)",
           "n_train": 6 if mode == "few_shot" else 0, "epoch_selection": "n/a", "seed": "n/a", "n_eval": n,
           "accuracy_std": "n/a", "macro_f1_std": "n/a"}
    if report is None:
        pending = "pending live run"
        return row | {c: pending for c in ("correct", "accuracy", "macro_f1", "coverage", "inference_ms_per_question",
                                           "api_usd_per_question")} | {"source": pending, "notes": pending}
    primary, usage = report["primary"], report["usage"]
    live, hit = usage["live"], usage["cache_hit_original_call"]
    block, basis = (live, "live calls of this run") if live["classifications"] else (hit, "recorded at the original call (all cache hits)")
    latency = block["latency_mean_seconds"]
    note = (f"accuracy counts failures as incorrect; latency is mean wall time per classification, {basis}; "
            f"API cost at $3.30/$16.50 per million input/output tokens")
    if test_data:
        note = "MOCK PROVIDER - test data, not a result. " + note
    return row | {"correct": primary["correct"], "accuracy": primary["accuracy"], "macro_f1": primary["macro_f1"],
                  "coverage": report["coverage"],
                  "inference_ms_per_question": round(1000 * latency, 1) if latency is not None else "unavailable",
                  "api_usd_per_question": block["cost_per_classification_usd"]
                  if block["cost_per_classification_usd"] is not None else "unavailable",
                  "source": "Code/results/routing_llm/metrics.json", "notes": note}


def comparison_rows(baselines: Sequence[Mapping], claude_rows: Sequence[Mapping]) -> list[dict]:
    rows = []
    for entry in baselines:
        row = {c: entry.get(c, "n/a" if c.endswith("_std") else "unavailable") for c in COMPARISON_COLUMNS}
        row["coverage"] = 1.0
        row["api_usd_per_question"] = 0.0
        rows.append(row)
    return rows + [dict(r) for r in claude_rows]


def cross_model(dataset: str, items: Sequence[Mapping], rows_by_mode: Mapping[str, Sequence[Mapping]],
                baselines: Sequence[Mapping]) -> tuple[dict, list[dict]]:
    """Claude vs every baseline with per-question predictions; others are ``unavailable``."""

    truth = {item["question_id"]: item["true_scope"] for item in items}
    claude = {mode: {row["question_id"]: (row["predicted_scope"] if row["status"] == "ok" else row["status"])
                     for row in rows} for mode, rows in rows_by_mode.items()}
    summary: dict = {}
    for mode, preds in claude.items():
        summary[mode] = {}
        for entry in baselines:
            if entry.get("per_question") is None:
                summary[mode][entry["key"]] = entry.get("per_question_source") or "unavailable"
                continue
            base = entry["per_question"]
            fixes = [q for q in truth if base[q] != truth[q] and preds.get(q) == truth[q]]
            worse = [q for q in truth if base[q] == truth[q] and preds.get(q) != truth[q]]
            summary[mode][entry["key"]] = {
                "claude_fixes": len(fixes), "claude_worse": len(worse),
                "both_correct": sum(1 for q in truth if base[q] == truth[q] and preds.get(q) == truth[q]),
                "both_wrong": sum(1 for q in truth if base[q] != truth[q] and preds.get(q) != truth[q]),
                "fixes_ids": fixes, "worse_ids": worse, "baseline_source": entry["per_question_source"]}
    per_question = []
    for item in items:
        qid = item["question_id"]
        row = {"question_id": qid, "true_scope": truth[qid], "question": item["question"]}
        for mode in MODES:
            row[f"claude_{mode}"] = claude.get(mode, {}).get(qid, "pending live run")
        for entry in baselines:
            if entry["key"].endswith("_mean"):
                continue
            row[entry["key"]] = entry["per_question"][qid] if entry.get("per_question") else "unavailable"
        per_question.append(row)
    return summary, per_question


# ---------------------------------------------------------------------------------------- report

def build_report(rows_by_plan: Mapping[tuple[str, str], Sequence[Mapping]], items_by_dataset: Mapping[str, Sequence[Mapping]],
                 *, provider: str, test_data: bool, freeze: Mapping | None, with_baselines: bool = True,
                 benchmark: Path | str = BENCHMARK_QUESTIONS, baseline_paths: Mapping[str, Path] | None = None) -> dict:
    """Metrics for every (dataset, mode), plus comparisons. Pure: reads committed baseline files only."""

    report: dict = {
        "issue": 36, "provider": provider, "test_data": test_data,
        "freeze_fingerprint": (freeze or {}).get("fingerprint"), "pricing": PRICING,
        "failure_handling": FAILURE_HANDLING, "datasets": {}, "zero_vs_few": {}, "cross_model": {},
        "comparison": {}, "per_question": {},
    }
    datasets = sorted({d for d, _ in rows_by_plan}, key=list(DATASETS).index)
    for dataset in datasets:
        report["datasets"][dataset] = {"source": DATASETS[dataset]["source"]}
        for mode in MODES:
            rows = rows_by_plan.get((dataset, mode))
            if rows is None:
                continue
            report["datasets"][dataset][mode] = score_rows(rows)
            if dataset == "dev":  # few-shot examples are scored on themselves; report without them too
                rest = [row for row in rows if not row["fewshot_example"]]
                report["datasets"][dataset][mode]["excluding_fewshot_examples"] = score_rows(rest)
        if (dataset, "zero_shot") in rows_by_plan and (dataset, "few_shot") in rows_by_plan:
            report["zero_vs_few"][dataset] = zero_vs_few(rows_by_plan[(dataset, "zero_shot")],
                                                         rows_by_plan[(dataset, "few_shot")])
        if with_baselines and dataset in TEST_DATASETS:
            items = items_by_dataset[dataset]
            baselines = baseline_results(dataset, items, benchmark=benchmark, paths=baseline_paths)
            model = next(iter(rows_by_plan.get((dataset, "zero_shot")) or [{}]), {}).get("model", "")
            claude = [claude_comparison_row(mode, len(items), report["datasets"][dataset].get(mode),
                                            test_data=test_data, model=model) for mode in MODES]
            report["comparison"][dataset] = comparison_rows(baselines, claude)
            summary, per_question = cross_model(dataset, items, {m: rows_by_plan[(dataset, m)] for m in MODES
                                                                 if (dataset, m) in rows_by_plan}, baselines)
            report["cross_model"][dataset] = summary
            report["per_question"][dataset] = per_question
    report["complete"] = all(r["status"] == "ok" for rows in rows_by_plan.values() for r in rows)
    report["planned_predictions"] = sum(len(rows) for rows in rows_by_plan.values())
    return report


def write_report(out_dir: Path, report: Mapping, rows_by_plan: Mapping[tuple[str, str], Sequence[Mapping]],
                 *, metrics_name: str = "metrics.json", write_predictions: bool = True) -> list[Path]:
    """Write prediction records (unless rescoring), confusion matrices, comparisons and metrics."""

    out_dir = Path(out_dir)
    written = []
    for (dataset, mode), rows in rows_by_plan.items():
        if write_predictions:
            path = predictions_path(out_dir, dataset, mode)
            write_csv(path, rows, PREDICTION_COLUMNS)
            written.append(path)
        metrics = report["datasets"][dataset][mode]["primary"]
        path = confusion_path(out_dir, dataset, mode)
        write_csv(path, confusion_rows(metrics), CONFUSION_COLUMNS)
        written.append(path)
    for dataset, rows in report.get("comparison", {}).items():
        path = out_dir / f"comparison_{DATASETS[dataset]['short']}.csv"
        write_csv(path, rows, COMPARISON_COLUMNS)
        written.append(path)
    for dataset, rows in report.get("per_question", {}).items():
        if rows:
            path = out_dir / f"per_question_{DATASETS[dataset]['short']}.csv"
            write_csv(path, rows, list(rows[0]))
            written.append(path)
    slim = {k: v for k, v in report.items() if k not in ("comparison", "per_question")}
    slim["comparison_files"] = [f"comparison_{DATASETS[d]['short']}.csv" for d in report.get("comparison", {})]
    path = out_dir / metrics_name
    path.write_text(json.dumps(slim, indent=2) + "\n", encoding="utf-8")
    written.append(path)
    return written

