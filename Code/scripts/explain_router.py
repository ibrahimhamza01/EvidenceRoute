#!/usr/bin/env python3
"""Integrated Gradients for the main-run DistilBERT routers (Issue #23). No training.

Models: data/models/routing_transformer/seed_{42,43,44} (routing train only).
Questions: routing test (112) and benchmark dev (44); on heldout, only the questions each
seed already misrouted in Code/results/routing_transformer/metrics.json, with that seed's model.

Method: captum LayerIntegratedGradients on the word-embedding layer. The baseline keeps
[CLS]/[SEP], replaces every other token with [PAD], and uses the input's attention mask.
Word-piece scores are summed into words, then each question's word scores are divided by
their total absolute value (signs kept: positive pushes toward the target scope).

Compared with LogReg (trained on the same routing train) by sign and rank only, because an
attribution is per question while a LogReg weight is one number per word.

Run from the repository root:
    PYTHONPATH=Code/src python Code/scripts/explain_router.py
"""

from __future__ import annotations

import argparse
import csv
import json
import statistics
from collections import defaultdict
from itertools import combinations
from pathlib import Path

from evidenceroute.routing.baselines import BaselineRouter
from evidenceroute.routing.transformer import LABELS, TransformerRouter

ROOT = Path(__file__).resolve().parents[2]
ROUTING = ROOT / "data/routing/questions.csv"
BENCHMARK = ROOT / "data/benchmark/questions.csv"
MODEL_DIR = ROOT / "data/models/routing_transformer"
RESULTS = ROOT / "Code/results/routing_transformer"
SEEDS = [42, 43, 44]
N_STEPS = 50
DELTA_LIMIT = 0.05  # relative convergence delta above this means more steps are needed
MIN_COUNT = 5       # words must appear in at least this many analyzed questions

# Where each cue word came from, so post-hoc choices are visible in the report.
CUES = {
    "and": "#18 error analysis", "companies": "#18 error analysis",
    "these": "#18 error analysis", "filings": "#18 error analysis",
    "which": "#23 template design", "who": "#23 template design", "any": "#23 template design",
    "compare": "#23 template design", "across": "#23 template design",
    "each": "post-hoc: chosen after seeing heldout errors",
}


def read(path: Path, column: str, value: str) -> list[dict]:
    with path.open(encoding="utf-8", newline="") as f:
        return [r for r in csv.DictReader(f) if r[column] == value]


def explain(router: TransformerRouter, question: str, target: int):
    """Word-level normalized attributions toward one scope, plus the relative convergence delta."""
    import torch
    from captum.attr import LayerIntegratedGradients

    tok, model = router.tokenizer, router.model
    enc = tok(question, truncation=True, max_length=router.config.max_length, return_tensors="pt")
    ids = enc["input_ids"].to(router.device)
    mask = enc["attention_mask"].to(router.device)
    special = torch.tensor([[t in (tok.cls_token_id, tok.sep_token_id) for t in ids[0].tolist()]],
                           device=router.device)
    baseline = torch.where(special, ids, torch.full_like(ids, tok.pad_token_id))

    def forward(input_ids, attention_mask):
        return model(input_ids=input_ids, attention_mask=attention_mask).logits

    lig = LayerIntegratedGradients(forward, model.distilbert.embeddings.word_embeddings)
    attr, delta = lig.attribute(ids, baselines=baseline, additional_forward_args=(mask,),
                                target=target, n_steps=N_STEPS, return_convergence_delta=True)
    token_scores = attr.sum(dim=-1)[0].detach().cpu().tolist()
    total = sum(token_scores)
    relative_delta = abs(float(delta)) / max(abs(total - float(delta)), 1e-8)

    words: dict[int, list] = {}
    tokens = tok.convert_ids_to_tokens(ids[0].tolist())
    for position, word_id in enumerate(enc.word_ids()):
        if word_id is None:  # [CLS] and [SEP]
            continue
        text, score = words.get(word_id, ["", 0.0])
        words[word_id] = [text + tokens[position].removeprefix("##"), score + token_scores[position]]
    scale = sum(abs(s) for _, s in words.values()) or 1.0
    return [(w, s / scale) for w, s in words.values()], relative_delta


def top_words(word_scores, k=5):
    return {w for w, _ in sorted(word_scores, key=lambda x: -x[1])[:k]}


def main() -> None:
    parser = argparse.ArgumentParser(description="Integrated Gradients for the DistilBERT router.")
    parser.add_argument("--device", default=None, help="mps, cuda or cpu (default: best available)")
    args = parser.parse_args()

    analyzed = ([{**r, "set": "routing_test"} for r in read(ROUTING, "split", "eval")]
                + [{**r, "set": "dev"} for r in read(BENCHMARK, "eval_split", "dev")])
    heldout = {r["question_id"]: r for r in read(BENCHMARK, "eval_split", "heldout")}
    main_run = json.loads((RESULTS / "metrics.json").read_text(encoding="utf-8"))

    # sums[seed][scope][word] -> list of normalized scores toward that scope
    sums = {s: {scope: defaultdict(list) for scope in LABELS} for s in SEEDS}
    top5_by_question = defaultdict(dict)  # question_id -> seed -> top-5 words toward the true scope
    deltas, heldout_report = [], {}
    counts = defaultdict(int)  # number of analyzed questions containing each word (tokenizer's words)

    for seed in SEEDS:
        router = TransformerRouter.load(MODEL_DIR / f"seed_{seed}", device=args.device)
        router.model.eval()
        for row in analyzed:
            for t, scope in enumerate(LABELS):
                scores, delta = explain(router, row["question"], t)
                deltas.append(delta)
                for word, value in scores:
                    sums[seed][scope][word].append(value)
                if seed == SEEDS[0] and t == 0:
                    for word in {w for w, _ in scores}:
                        counts[word] += 1
                if scope == row["scope"]:
                    top5_by_question[row["question_id"]][seed] = top_words(scores)
        heldout_report[str(seed)] = []
        for err in main_run["distilbert"]["seeds"][str(seed)]["heldout"]["misrouted"]:
            q = heldout[err["question_id"]]["question"]
            entry = {"question_id": err["question_id"], "question": q, "true": err["true"],
                     "predicted": err["predicted"], "confidence": err["confidence"]}
            for label, scope in (("toward_predicted", err["predicted"]), ("toward_true", err["true"])):
                scores, delta = explain(router, q, LABELS.index(scope))
                deltas.append(delta)
                entry[label] = [[w, round(s, 3)] for w, s in scores]
            heldout_report[str(seed)].append(entry)
        print(f"seed {seed}: explained {len(analyzed)} questions x 3 scopes "
              f"and {len(heldout_report[str(seed)])} heldout errors")

    # Words seen often enough, ranked per scope by mean score (averaged over questions, then seeds).
    def seed_mean(scope, word):
        return statistics.mean(statistics.mean(sums[s][scope][word]) for s in SEEDS if sums[s][scope][word])
    ranking = {scope: sorted((w for w in sums[SEEDS[0]][scope] if counts.get(w, 0) >= MIN_COUNT),
                             key=lambda w: -seed_mean(scope, w)) for scope in LABELS}

    # LogReg trained on the same routing train, compared by sign and rank only.
    train = read(ROUTING, "split", "train")
    logreg = BaselineRouter("logreg").fit([r["question"] for r in train], [r["scope"] for r in train])
    vocab = logreg.pipeline.named_steps["tfidf"].vocabulary_
    clf = logreg.pipeline.named_steps["clf"]
    unigrams = [w for w in vocab if " " not in w]
    lr_rank = {}
    for i, scope in enumerate(clf.classes_):
        weights = {w: clf.coef_[i][vocab[w]] for w in unigrams}
        order = sorted(weights, key=lambda w: -weights[w])
        lr_rank[scope] = {w: (order.index(w) + 1, "+" if weights[w] > 0 else "-") for w in weights}

    cue_table = []
    for word, source in CUES.items():
        row = {"word": word, "source": source, "questions_containing": counts.get(word, 0)}
        for scope in LABELS:
            if any(sums[s][scope][word] for s in SEEDS):
                value = seed_mean(scope, word)
                rank = ranking[scope].index(word) + 1 if word in ranking[scope] else None
                row[f"distilbert_{scope}"] = {"sign": "+" if value > 0 else "-", "rank": rank,
                                              "of": len(ranking[scope])}
            if word in lr_rank[scope]:
                r, sign = lr_rank[scope][word]
                row[f"logreg_{scope}"] = {"sign": sign, "rank": r, "of": len(unigrams)}
        cue_table.append(row)

    overlaps = []
    for per_seed in top5_by_question.values():
        for a, b in combinations(SEEDS, 2):
            if a in per_seed and b in per_seed:
                overlaps.append(len(per_seed[a] & per_seed[b]) / 5)

    report = {
        "models": f"main run, seeds {SEEDS}", "n_steps": N_STEPS,
        "analyzed": {"routing_test": sum(r["set"] == "routing_test" for r in analyzed),
                     "dev": sum(r["set"] == "dev" for r in analyzed)},
        "notes": ["Cue words and the heldout selection were chosen after seeing results; see each cue's source.",
                  "DistilBERT vs LogReg is compared by sign and rank only, not magnitude.",
                  "Heldout: only each seed's own main-run errors, explained with that seed's model."],
        "convergence": {"limit": DELTA_LIMIT, "explanations": len(deltas),
                        "share_over_limit": round(sum(d > DELTA_LIMIT for d in deltas) / len(deltas), 4),
                        "median_relative_delta": round(statistics.median(deltas), 4)},
        "cross_seed_top5_overlap": {"mean": round(statistics.mean(overlaps), 3), "pairs": len(overlaps)},
        "cue_words": cue_table,
        "top_words": {scope: [[w, round(seed_mean(scope, w), 4)] for w in ranking[scope][:10]]
                      for scope in LABELS},
        "heldout_errors_by_seed": heldout_report,
    }
    (RESULTS / "attributions.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    c = report["convergence"]
    print(f"convergence: {c['share_over_limit']:.1%} over {DELTA_LIMIT} (median {c['median_relative_delta']})")
    print(f"cross-seed top-5 overlap: {report['cross_seed_top5_overlap']['mean']:.2f}")
    print(f"Saved {RESULTS / 'attributions.json'}")


if __name__ == "__main__":
    main()
