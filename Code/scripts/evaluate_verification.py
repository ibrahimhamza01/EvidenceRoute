"""Evaluate the LLM claim judge on the human-labeled claims (issue #30). See Code/docs/verification.md.

  estimate   count uncached prompts and estimate the cost of a run; no model call
  run        judge every claim of a split, then score it; writes predictions, metrics and confusion matrices
  freeze     freeze the verifier version, prompt, config and input-building code after the dev runs
  agreement  reviewer agreement (Cohen's kappa) for every split and view; no model call

Held-out runs (including --cache-only rescoring) refuse to start unless freeze.json matches the current
verifier exactly. The judge never sees gold labels, reviewer notes or perturbations.csv.

Paid runs: --provider claude needs CLAUDE_PROVIDER=bedrock and --cost-cap-usd, which caps the ledger total
over all runs. Responses are cached outside the repository, so a repeated run costs nothing.

Run with PYTHONPATH=Code/src from the repository root.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

from evidenceroute.verification import dataset, evaluation
from evidenceroute.verification.judge import (
    JudgeCache,
    JudgeConfig,
    LLMClaimJudge,
    MockJudgeLLM,
    build_claude_judge,
)

DEFAULT_CORPUS = Path("data/processed/full-v1/chunks.parquet")
DEFAULT_CLAIMS = Path("data/verification/claims.csv")
DEFAULT_RESULTS = Path("Code/results/verification")
RUN_HOME = Path.home() / "er-verification-runs" / "judge"
DEFAULT_CACHE = RUN_HOME / "cache"
DEFAULT_LEDGER = RUN_HOME / "judge-costs.jsonl"
MOCK_CONFIG = JudgeConfig(model_name="mock-judge")
TYPICAL_OUTPUT_TOKENS = 150


def _config(provider: str) -> JudgeConfig:
    return MOCK_CONFIG if provider == "mock" else JudgeConfig()


def _same(a: Path, b: Path) -> bool:
    return Path(a).expanduser().resolve() == Path(b).expanduser().resolve()


def _rows(path: Path, split: str) -> list[dict]:
    return [row for row in dataset.read_rows(path) if row["split"] == split]


def _corpus(path: Path):
    from evidenceroute.retrieval import load_chunks

    return load_chunks(path)


def _write_json(path: Path, data) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=2, sort_keys=False) + "\n", encoding="utf-8")


def check_freeze(freeze_path: Path, config: JudgeConfig) -> str | None:
    """None if held-out may run, otherwise why not."""

    if not freeze_path.is_file():
        return f"{freeze_path} not found: run the dev passes, then `freeze`, before held-out"
    frozen = json.loads(freeze_path.read_text(encoding="utf-8"))
    current = evaluation.fingerprint(config)
    if frozen.get("fingerprint") != current["fingerprint"]:
        changed = [key for key, value in current.items() if key != "fingerprint" and frozen.get(key) != value]
        return f"the verifier differs from the frozen one ({', '.join(changed) or 'fingerprint'}); held-out refused"
    return None


def _judge(args, config: JudgeConfig, *, cache_only: bool) -> LLMClaimJudge:
    if args.provider == "mock":
        cache = JudgeCache(args.cache_dir) if args.cache_dir else None
        return LLMClaimJudge(MockJudgeLLM(), config, cache=cache, cache_only=cache_only)
    return build_claude_judge(ledger=args.ledger, cost_cap_usd=args.cost_cap_usd or 0.0,
                              cache_dir=args.cache_dir, config=config, cache_only=cache_only)


def _guard(args) -> str | None:
    if args.provider == "mock":
        if _same(args.out_dir, DEFAULT_RESULTS):
            return f"mock results are test data; pass --out-dir outside {DEFAULT_RESULTS}"
        if args.cache_dir and _same(args.cache_dir, DEFAULT_CACHE):
            return "mock runs must not use the paid-run cache"
    if args.split == "heldout":
        return check_freeze(args.freeze or args.out_dir / "freeze.json", _config(args.provider))
    return None


def estimate(args) -> int:
    if args.provider == "mock":
        print("estimate is for --provider claude", file=sys.stderr)
        return 2
    config = _config(args.provider)
    rows = _rows(args.claims, args.split)
    judge = LLMClaimJudge(None, config, cache=JudgeCache(args.cache_dir), cache_only=True)
    predictions = evaluation.predict(rows, judge, _corpus(args.chunks))
    misses = [p for p in predictions if p["status"] == "cache_miss"]
    over = [p for p in predictions if p["status"] == "over_limit"]
    tokens = sum(p["estimated_input_tokens"] for p in misses)
    price_in, price_out = config.input_usd_per_million / 1e6, config.output_usd_per_million / 1e6
    typical = tokens * price_in + len(misses) * TYPICAL_OUTPUT_TOKENS * price_out
    worst = tokens * price_in + len(misses) * config.max_output_tokens * price_out
    print(f"{args.split}: {len(rows)} claims, {len(predictions) - len(misses) - len(over)} cached or not needing a "
          f"call, {len(misses)} model calls needed, {len(over)} over the {config.max_input_tokens}-token limit")
    print(f"input tokens (conservative bytes/3 estimate): {tokens}")
    print(f"estimated cost: about ${typical:.2f} (upper bound ${worst:.2f}) at ${config.input_usd_per_million}/M in, "
          f"${config.output_usd_per_million}/M out")
    return 0


def run(args) -> int:
    problem = _guard(args)
    if problem:
        print("refused:", problem, file=sys.stderr)
        return 2
    if args.provider == "claude" and not args.cache_only:
        if os.environ.get("CLAUDE_PROVIDER") != "bedrock":
            print("config error: --provider claude requires CLAUDE_PROVIDER=bedrock", file=sys.stderr)
            return 2
        if not args.cost_cap_usd or args.cost_cap_usd <= 0:
            print("config error: --cost-cap-usd is required for paid runs", file=sys.stderr)
            return 2
    config = _config(args.provider)
    rows = _rows(args.claims, args.split)
    corpus = _corpus(args.chunks)
    judge = _judge(args, config, cache_only=args.cache_only)
    if args.provider == "claude" and not args.cache_only:
        print(f"model={config.model_name} cap=${args.cost_cap_usd:.2f} ledger spent so far "
              f"${judge.client.spent():.4f} ({args.ledger})")

    def progress(number, total, prediction):
        if args.quiet:
            return
        cost = prediction["cost_usd"]
        print(f"[{number}/{total}] {prediction['status']:<16} {prediction['predicted']:<22}"
              + (f" ${cost:.4f}" if cost is not None and not prediction["cache_hit"] else ""))

    started = time.perf_counter()
    predictions = evaluation.predict(rows, judge, corpus, progress)
    wall = time.perf_counter() - started
    misses = [p["claim_id"] for p in predictions if p["status"] == "cache_miss"]
    if misses:
        print(f"refused: {len(misses)} cache misses in --cache-only mode; nothing written", file=sys.stderr)
        return 1
    # Gold labels are read from here on, after every prediction exists.
    report = evaluation.score(rows, predictions, split=args.split, config=config)
    stops = report["usage"]["status_counts"]
    report.update({
        "provider": args.provider, "test_data": args.provider == "mock", "cache_only": args.cache_only,
        "complete": not any(stops.get(key) for key in ("budget_stop", "provider_error", "over_limit")),
        "wall_seconds": wall, "run_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "freeze": evaluation.fingerprint(config),
    })
    out = args.out_dir
    _write_json(out / f"metrics_{args.split}.json", report)
    dataset.write_rows(out / f"predictions_{args.split}.csv", evaluation.prediction_rows(rows, predictions),
                       evaluation.PREDICTION_COLUMNS)
    names = {"all": args.split, "original_without_extra": f"{args.split}_original40"}
    for view, name in names.items():
        if view in report["views"]:
            dataset.write_rows(out / f"confusion_{name}.csv", evaluation.confusion_rows(report["views"][view]),
                               ("gold", *evaluation.PREDICTED_LABELS))
    for view, data in report["views"].items():
        judged = data.get("judged_only", {})
        print(f"{args.split}/{view}: n={data['n']} accuracy={data.get('accuracy', 0):.3f} "
              f"macro_f1={data.get('macro_f1', 0):.3f} coverage={data.get('coverage', 0):.3f} "
              f"judged_only_accuracy={judged.get('accuracy') if judged else None}")
    fresh = report["usage"]["fresh"]
    print(f"fresh calls={fresh['calls']} tokens={fresh['input_tokens']}+{fresh['output_tokens']} "
          f"cost=${fresh['cost_usd']:.4f}; status={stops}")
    if report["usage"]["over_limit"]:
        print(f"over the input limit: {report['usage']['over_limit']}")
    if not report["complete"]:
        print("WARNING: incomplete run (cost cap, provider errors or over-limit prompts); re-run to fill cache misses",
              file=sys.stderr)
    print(f"wrote {out}/metrics_{args.split}.json and predictions_{args.split}.csv")
    return 0


def freeze(args) -> int:
    config = JudgeConfig()
    current = evaluation.fingerprint(config)
    metrics_path = args.out_dir / "metrics_dev.json"
    if not metrics_path.is_file():
        print(f"refused: {metrics_path} not found; run dev first", file=sys.stderr)
        return 2
    dev = json.loads(metrics_path.read_text(encoding="utf-8"))
    if dev.get("provider") != "claude" or dev.get("freeze", {}).get("fingerprint") != current["fingerprint"]:
        print("refused: the latest dev run was not made with this exact verifier and provider claude", file=sys.stderr)
        return 2
    if not dev.get("complete"):
        print("refused: the dev run is incomplete; re-run dev to fill it", file=sys.stderr)
        return 2
    path = args.out_dir / "freeze.json"
    history = []
    if path.is_file():
        old = json.loads(path.read_text(encoding="utf-8"))
        history = old.get("history", [])
        if old.get("fingerprint") == current["fingerprint"]:
            print(f"already frozen: {current['fingerprint']}")
            return 0
        if (args.out_dir / "metrics_heldout.json").is_file() and not args.reason:
            print("refused: held-out results exist for the frozen verifier; re-freezing needs --reason", file=sys.stderr)
            return 2
        history.append({key: old.get(key) for key in ("fingerprint", "frozen_at", "prompt_version", "verifier_version")}
                       | {"replaced_because": args.reason or ""})
    _write_json(path, {**current, "frozen_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
                       "dev_run_at": dev.get("run_at"), "history": history})
    print(f"frozen {current['fingerprint']} (verifier {current['verifier_version']}, prompt {current['prompt_version']})")
    return 0


def agreement(args) -> int:
    rows = dataset.read_rows(args.claims)
    views = {
        "all": rows,
        "dev": [r for r in rows if r["split"] == "dev"],
        "heldout": [r for r in rows if r["split"] == "heldout"],
        "heldout_original_without_extra": [r for r in rows if r["split"] == "heldout"
                                           and not evaluation.is_extra_claim(r["claim_id"])],
        "heldout_extra_only": [r for r in rows if r["split"] == "heldout" and evaluation.is_extra_claim(r["claim_id"])],
    }
    result = {name: evaluation.reviewer_agreement(subset) for name, subset in views.items()}
    _write_json(args.out_dir / "agreement.json", result)
    for name, data in result.items():
        print(f"{name}: n={data['n_double_labeled']} raw={data['raw_agreement']} kappa={data['cohen_kappa']}")
    return 0


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    commands = parser.add_subparsers(dest="command", required=True)

    def common(sub, *, judge=True):
        sub.add_argument("--claims", type=Path, default=DEFAULT_CLAIMS)
        sub.add_argument("--out-dir", type=Path, default=DEFAULT_RESULTS)
        if judge:
            sub.add_argument("--split", choices=dataset.SPLITS, required=True)
            sub.add_argument("--provider", choices=("mock", "claude"), default="claude")
            sub.add_argument("--chunks", type=Path, default=DEFAULT_CORPUS)
            sub.add_argument("--cache-dir", type=Path, default=None, help=f"claude default: {DEFAULT_CACHE}")
            sub.add_argument("--ledger", type=Path, default=DEFAULT_LEDGER)

    sub = commands.add_parser("run")
    common(sub)
    sub.add_argument("--cost-cap-usd", type=float, default=None, help="cap on the ledger total, all runs")
    sub.add_argument("--cache-only", action="store_true", help="rescore from the cache; never call the model")
    sub.add_argument("--freeze", type=Path, default=None, help="default: OUT_DIR/freeze.json")
    sub.add_argument("--quiet", action="store_true")
    sub.set_defaults(func=run)
    sub = commands.add_parser("estimate")
    common(sub)
    sub.set_defaults(func=estimate)
    sub = commands.add_parser("freeze")
    common(sub, judge=False)
    sub.add_argument("--reason", default=None, help="required to re-freeze after held-out results exist")
    sub.set_defaults(func=freeze)
    sub = commands.add_parser("agreement")
    common(sub, judge=False)
    sub.set_defaults(func=agreement)
    args = parser.parse_args(argv)
    if getattr(args, "provider", None) == "claude" and args.cache_dir is None:
        args.cache_dir = DEFAULT_CACHE
    return args.func(args)


if __name__ == "__main__":
    raise SystemExit(main())
