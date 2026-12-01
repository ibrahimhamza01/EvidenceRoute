#!/usr/bin/env python3
"""Train the DistilBERT scope router (Issue #23) and compare it with the TF-IDF baselines.

All models train on the same data. Data roles:
  routing train      data/routing/questions.csv, split=train      training (all models)
  routing test       data/routing/questions.csv, split=eval       clean result, unseen templates
  benchmark dev      data/benchmark/questions.csv, eval_split=dev DistilBERT epoch selection only
  benchmark heldout  data/benchmark/questions.csv, heldout        clean final result (21 questions)

Baselines keep their fixed #6/#18 settings (no tuning). DistilBERT's only tuned setting
is the epoch count, chosen on dev, so dev scores are never reported as results.

Follow-up (--add-dev, decided after the main run): all models also train on the 44 dev
questions, so dev can no longer select epochs and DistilBERT trains for a fixed 5 epochs.
Success bar, fixed before running: mean heldout errors at or below 3/21, the result of
LogReg trained on the 44 dev questions in #18.

Run from the repository root:
    PYTHONPATH=Code/src python Code/scripts/train_transformer_router.py
    PYTHONPATH=Code/src python Code/scripts/train_transformer_router.py --add-dev
"""

from __future__ import annotations

import argparse
import csv
import json
import statistics
import time
from pathlib import Path

from train_routers import LABELS, evaluate  # same folder; train_routers only runs under __main__

from evidenceroute.routing.baselines import BaselineRouter
from evidenceroute.routing.transformer import TransformerConfig, TransformerRouter

ROOT = Path(__file__).resolve().parents[2]
ROUTING = ROOT / "data/routing/questions.csv"
BENCHMARK = ROOT / "data/benchmark/questions.csv"
SUCCESS_BAR = "mean heldout errors <= 3/21 (LogReg trained on the 44 dev questions, #18)"


def read(path: Path, column: str, value: str) -> dict:
    with path.open(encoding="utf-8", newline="") as f:
        rows = [r for r in csv.DictReader(f) if r[column] == value]
    return {"ids": [r["question_id"] for r in rows],
            "questions": [r["question"] for r in rows],
            "scopes": [r["scope"] for r in rows]}


def calibration(results, gold: list[str], bins: int = 10) -> dict:
    """Expected calibration error and mean confidence on correct vs wrong predictions."""
    correct = [r.scope == g for r, g in zip(results, gold)]
    conf = [r.confidence for r in results]
    ece = 0.0
    for b in range(bins):
        lo, hi = b / bins, (b + 1) / bins
        idx = [i for i, c in enumerate(conf) if lo < c <= hi or (b == 0 and c == 0)]
        if idx:
            accuracy = sum(correct[i] for i in idx) / len(idx)
            mean_conf = sum(conf[i] for i in idx) / len(idx)
            ece += len(idx) / len(conf) * abs(accuracy - mean_conf)
    right = [c for c, ok in zip(conf, correct) if ok]
    wrong = [c for c, ok in zip(conf, correct) if not ok]
    return {"ece": round(ece, 4),
            "mean_confidence_correct": round(statistics.mean(right), 4) if right else None,
            "mean_confidence_wrong": round(statistics.mean(wrong), 4) if wrong else None}


def score(router, data: dict) -> dict:
    """evaluate() from train_routers, plus the list of misrouted questions."""
    result = evaluate(router, data["questions"], data["scopes"])
    start = time.perf_counter()
    predictions = router.predict_many(data["questions"])
    result["inference_ms_per_question"] = round((time.perf_counter() - start) * 1000 / len(predictions), 3)
    wrong = [{"question_id": i, "question": q, "true": g, "predicted": p.scope,
              "confidence": round(p.confidence, 3)}
             for i, q, g, p in zip(data["ids"], data["questions"], data["scopes"], predictions)
             if p.scope != g]
    result["errors"] = f"{len(wrong)}/{len(predictions)}"
    result["misrouted"] = wrong
    return result, predictions


def write_confusion(path: Path, matrix: list[list[int]]) -> None:
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f, lineterminator="\n")
        writer.writerow(["true \\ predicted"] + LABELS)
        for label, counts in zip(LABELS, matrix):
            writer.writerow([label] + counts)


def mean_std(values: list[float]) -> dict:
    return {"mean": round(statistics.mean(values), 4),
            "std": round(statistics.stdev(values), 4) if len(values) > 1 else 0.0}


def main() -> None:
    parser = argparse.ArgumentParser(description="Train and compare the transformer router.")
    parser.add_argument("--seeds", type=int, nargs="+", default=[42, 43, 44])
    parser.add_argument("--epochs", type=int, default=TransformerConfig.epochs)
    parser.add_argument("--device", default=None, help="mps, cuda or cpu (default: best available)")
    parser.add_argument("--add-dev", action="store_true",
                        help="follow-up: also train on the 44 dev questions, fixed epochs, no selection")
    args = parser.parse_args()

    name = "routing_transformer_plus_dev" if args.add_dev else "routing_transformer"
    OUT_DIR = ROOT / "Code/results" / name
    MODEL_DIR = ROOT / "data/models" / name  # ignored by Git
    train = read(ROUTING, "split", "train")
    sets = {"routing_test": read(ROUTING, "split", "eval"),
            "heldout": read(BENCHMARK, "eval_split", "heldout")}
    dev = read(BENCHMARK, "eval_split", "dev")
    if args.add_dev:
        train = {k: train[k] + dev[k] for k in train}
        dev = None
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    report = {
        "experiment": "follow-up: routing train + dev, fixed epochs" if args.add_dev else "main",
        "success_bar": SUCCESS_BAR if args.add_dev else None,
        "counts": {"train": len(train["questions"]), "dev_selection": len(dev["questions"]) if dev else 0,
                   **{name: len(data["questions"]) for name, data in sets.items()}},
        "notes": ["Dev is used only to choose DistilBERT's epoch; its scores are not results.",
                  "Baselines use the fixed #6/#18 settings with no tuning.",
                  "Heldout has 21 questions: use error counts, not calibration, there."],
        "baselines": {}, "distilbert": {"config": {}, "seeds": {}, "summary": {}},
    }

    for kind in ("logreg", "naive_bayes"):
        start = time.perf_counter()
        router = BaselineRouter(kind).fit(train["questions"], train["scopes"])
        entry = {"train_seconds": round(time.perf_counter() - start, 3)}
        for name, data in sets.items():
            entry[name], predictions = score(router, data)
            if name == "routing_test":
                entry[name]["calibration"] = calibration(predictions, data["scopes"])
        write_confusion(OUT_DIR / f"confusion_heldout_{kind}.csv", entry["heldout"]["confusion_matrix"])
        report["baselines"][kind] = entry
        print(f"{kind:12} routing_test acc={entry['routing_test']['accuracy']:.3f}  "
              f"heldout errors={entry['heldout']['errors']}")

    for seed in args.seeds:
        config = TransformerConfig(seed=seed, epochs=args.epochs)
        report["distilbert"]["config"] = {k: v for k, v in config.__dict__.items() if k != "seed"}
        start = time.perf_counter()
        router = TransformerRouter(config, device=args.device).fit(
            train["questions"], train["scopes"],
            dev["questions"] if dev else None, dev["scopes"] if dev else None)
        entry = {"best_epoch": router.best_epoch, "epoch_history_dev_selection": router.history,
                 "train_seconds": round(time.perf_counter() - start, 1), "device": router.device}
        for name, data in sets.items():
            entry[name], predictions = score(router, data)
            if name == "routing_test":
                entry[name]["calibration"] = calibration(predictions, data["scopes"])
        router.save(MODEL_DIR / f"seed_{seed}")
        write_confusion(OUT_DIR / f"confusion_heldout_distilbert_seed{seed}.csv",
                        entry["heldout"]["confusion_matrix"])
        report["distilbert"]["seeds"][str(seed)] = entry
        print(f"distilbert seed={seed} best_epoch={router.best_epoch}  "
              f"routing_test acc={entry['routing_test']['accuracy']:.3f}  "
              f"heldout errors={entry['heldout']['errors']}")

    runs = report["distilbert"]["seeds"].values()
    report["distilbert"]["summary"] = {
        "best_epoch_per_seed": [r["best_epoch"] for r in runs],
        **{name: {"accuracy": mean_std([r[name]["accuracy"] for r in runs]),
                  "macro_f1": mean_std([r[name]["macro_f1"] for r in runs]),
                  "errors_per_seed": [r[name]["errors"] for r in runs]}
           for name in sets},
    }

    with (OUT_DIR / "metrics.json").open("w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)
        f.write("\n")
    if args.add_dev:
        mean_errors = statistics.mean(int(e.split("/")[0]) for e in report["distilbert"]["summary"]["heldout"]["errors_per_seed"])
        report["success_bar_met"] = mean_errors <= 3
        report["mean_heldout_errors"] = round(mean_errors, 2)
    s = report["distilbert"]["summary"]
    print(f"\ndistilbert heldout acc={s['heldout']['accuracy']['mean']:.3f} "
          f"± {s['heldout']['accuracy']['std']:.3f}  errors per seed {s['heldout']['errors_per_seed']}")
    print(f"Saved results to {OUT_DIR}")


if __name__ == "__main__":
    main()
