"""Evaluate the prompted LLM scope router (Issue #36). See Code/docs/routing.md#prompted-llm-router-issue-36.

  estimate   render every planned prompt, count cache hits and misses, estimate cost; no model call
  freeze     write freeze.json and prompts.json (prompt hashes, examples, model settings, source and data hashes)
  run        classify every planned question with both prompts and write predictions, metrics and comparisons
  rescore    recompute every metric from the prediction CSVs (default) or check them against the cache; no
             paid call either way

Datasets: --dataset test = the 21 benchmark held-out questions and the 112 routing-test questions, each with the
zero-shot and few-shot prompt (266 predictions, reported per dataset). --dataset dev = the 44 benchmark dev
questions (optional output-format check; reported separately, never a test result).

Test runs (and rescoring from the cache) refuse to start unless OUT_DIR/freeze.json matches the current prompts,
examples, settings, router source and data files. Commit freeze.json before the first test run.

Paid runs (--provider claude) call Claude Sonnet 4.5 on AWS Bedrock through ClaudeClient (max_retries=0; the
router retries). --cost-cap-usd is a per-run cap (default $5): it is checked before every attempt against that
attempt's worst case, and once reached no further call is made. Successful responses are cached outside the
repository (~/er-llm-router-runs/cache) and every live attempt is appended to an audit ledger there; the ledger
never limits a run. --provider mock is offline test data: it must use its own --out-dir and cache.

Run with PYTHONPATH=Code/src from the repository root.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
import uuid
from collections import defaultdict
from pathlib import Path

from evidenceroute.routing import llm_evaluation as ev
from evidenceroute.routing.llm_router import (
    MOCK_MODEL,
    LLMRouter,
    MockScopeLLM,
    RouterCache,
    RunBudget,
    build_claude_router,
    estimate_input_tokens,
    few_shot_examples,
)

DEFAULT_RESULTS = ev.ROOT / "Code/results/routing_llm"
RUN_HOME = Path.home() / "er-llm-router-runs"
DEFAULT_CACHE = RUN_HOME / "cache"
DEFAULT_LEDGER = RUN_HOME / "ledger.jsonl"
DEFAULT_COST_CAP_USD = 5.0
TYPICAL_OUTPUT_TOKENS = 10  # {"scope": "multi_source"}


def _same(a: Path | None, b: Path) -> bool:
    return a is not None and Path(a).expanduser().resolve() == Path(b).expanduser().resolve()


def _write_json(path: Path, data) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")


def _settings(args):
    examples = few_shot_examples(args.benchmark)
    configs = ev.router_configs(args.provider, max_retries=args.max_retries)
    current = ev.fingerprint(configs, examples, benchmark=args.benchmark, routing=args.routing)
    return examples, configs, current


def _items(args, dataset_kind: str) -> dict[str, list[dict]]:
    datasets = sorted({d for d, _ in ev.PLANS[dataset_kind]}, key=list(ev.DATASETS).index)
    return {d: ev.load_dataset(d, benchmark=args.benchmark, routing=args.routing) for d in datasets}


def _guard(args) -> str | None:
    if args.provider == "mock":
        if _same(args.out_dir, DEFAULT_RESULTS):
            return f"mock results are test data; pass --out-dir outside {DEFAULT_RESULTS}"
        if _same(args.cache_dir, DEFAULT_CACHE):
            return "mock runs must not use the paid-run cache"
        if _same(args.ledger, DEFAULT_LEDGER):
            return "mock runs must not write the shared ledger"
    return None


def _freeze_problem(args, current) -> str | None:
    if args.dataset != "test":
        return None
    return ev.check_freeze(args.out_dir / "freeze.json", current)


def _ledger_totals(path: Path) -> dict:
    totals: dict = defaultdict(float)
    if path.is_file():
        for line in path.read_text(encoding="utf-8").splitlines():
            if line.strip():
                entry = json.loads(line)
                totals[entry.get("plan") or "other"] += float(entry.get("cost_usd") or 0.0)
    return dict(totals)


# -------------------------------------------------------------------------------------- estimate

def estimate(args) -> int:
    problem = _guard(args)
    if problem:
        print("refused:", problem, file=sys.stderr)
        return 2
    examples, configs, _ = _settings(args)
    items = _items(args, args.dataset)
    cache = RouterCache(args.cache_dir) if args.cache_dir else None
    total_typical = total_worst = 0.0
    total_misses = total_hits = 0
    for dataset, mode in ev.PLANS[args.dataset]:
        config = configs[mode]
        router = LLMRouter(None, config, cache=cache, cache_only=True, examples=examples)
        misses, tokens = 0, 0
        for item in items[dataset]:
            prediction = router.classify(item["question"])
            if prediction.status == "cache_miss":
                misses += 1
                tokens += estimate_input_tokens("", router.prompt_for(item["question"]))
        hits = len(items[dataset]) - misses
        price_in, price_out = config.input_usd_per_million / 1e6, config.output_usd_per_million / 1e6
        typical = tokens * price_in + misses * TYPICAL_OUTPUT_TOKENS * price_out
        worst = (config.max_retries + 1) * (tokens * price_in + misses * config.max_output_tokens * price_out)
        total_typical, total_worst = total_typical + typical, total_worst + worst
        total_misses, total_hits = total_misses + misses, total_hits + hits
        print(f"{dataset}/{mode}: {len(items[dataset])} questions, {hits} cached, {misses} need a call; "
              f"input about {tokens} tokens (bytes/3 estimate); about ${typical:.4f}, worst case ${worst:.4f} "
              f"with up to {config.max_retries} retries")
    cap = args.cost_cap_usd
    print(f"total: {total_hits + total_misses} predictions, {total_hits} cached, {total_misses} calls needed; "
          f"about ${total_typical:.4f}, worst case ${total_worst:.4f} at ${configs['zero_shot'].input_usd_per_million}"
          f"/M input and ${configs['zero_shot'].output_usd_per_million}/M output tokens")
    print(f"per-run cap ${cap:.2f}: ${cap - total_typical:.4f} left after the typical cost, "
          f"${cap - total_worst:.4f} after the worst case" + ("" if cap >= total_worst else
                                                              " (WARNING: the worst case exceeds the cap)"))
    totals = _ledger_totals(args.ledger)
    print(f"audit ledger {args.ledger} (information only; it does not limit a run): "
          + (", ".join(f"{k} ${v:.4f}" for k, v in sorted(totals.items())) or "empty"))
    return 0


# ---------------------------------------------------------------------------------------- freeze

def freeze(args) -> int:
    problem = _guard(args)
    if problem:
        print("refused:", problem, file=sys.stderr)
        return 2
    examples, _, current = _settings(args)
    path = args.out_dir / "freeze.json"
    history = []
    if path.is_file():
        old = json.loads(path.read_text(encoding="utf-8"))
        if old.get("fingerprint") == current["fingerprint"]:
            print(f"already frozen: {current['fingerprint']}")
            return 0
        tested = [p for d, m in ev.PLANS["test"] if (p := ev.predictions_path(args.out_dir, d, m)).is_file()]
        if tested and not args.reason:
            print("refused: test predictions exist for the frozen router; re-freezing needs --reason",
                  file=sys.stderr)
            return 2
        history = old.get("history", []) + [{"fingerprint": old.get("fingerprint"), "frozen_at": old.get("frozen_at"),
                                             "replaced_because": args.reason or ""}]
    dev_metrics = args.out_dir / "metrics_dev.json"
    dev = json.loads(dev_metrics.read_text(encoding="utf-8")) if dev_metrics.is_file() else {}
    _write_json(args.out_dir / "prompts.json", ev.prompts_document(examples))
    _write_json(path, {**current, "provider": args.provider, "frozen_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
                       "prompts_json": "prompts.json",
                       "dev_check": {"run_at": dev.get("run_at"), "same_fingerprint":
                                     dev.get("freeze_fingerprint") == current["fingerprint"]} if dev else None,
                       "not_fingerprinted": {"cost_cap_usd": "per run, cannot change a prediction",
                                             "pricing": ev.PRICING},
                       "history": history})
    print(f"frozen {current['fingerprint']} (prompts {current['prompt_versions']}, model {current['model_name']}, "
          f"examples {current['few_shot_example_ids']})")
    print(f"wrote {path} and {args.out_dir / 'prompts.json'}")
    return 0


# ------------------------------------------------------------------------------------------- run

def _routers(args, configs, examples, budget, run_id):
    routers = {}
    for mode, config in configs.items():
        context = {"run_id": run_id, "plan": args.dataset, "provider": args.provider}
        if args.provider == "mock":
            cache = RouterCache(args.cache_dir) if args.cache_dir else None
            routers[mode] = LLMRouter(MockScopeLLM(), config, budget=budget, cache=cache, examples=examples,
                                      ledger=args.ledger, ledger_context=context)
        else:
            routers[mode] = build_claude_router(config, budget=budget, cache_dir=args.cache_dir, ledger=args.ledger,
                                                ledger_context=context, examples=examples)
    return routers


def _print_summary(report) -> None:
    for dataset, modes in report["datasets"].items():
        for mode in ev.MODES:
            if mode not in modes:
                continue
            data = modes[mode]
            primary, rates, live = data["primary"], data["failure_rates"], data["usage"]["live"]
            print(f"{dataset}/{mode}: n={primary['n']} correct={primary['correct']} accuracy={primary['accuracy']:.3f} "
                  f"macro_f1={primary['macro_f1']:.3f} coverage={data['coverage']:.3f} status={data['status_counts']} "
                  f"first_attempt_invalid={rates['first_attempt']['invalid_output']} "
                  f"live_calls={live['calls']} live_cost=${live['estimated_cost_usd']:.4f}")


def run(args) -> int:
    problem = _guard(args)
    if problem:
        print("refused:", problem, file=sys.stderr)
        return 2
    examples, configs, current = _settings(args)
    problem = _freeze_problem(args, current)
    if problem:
        print("refused:", problem, file=sys.stderr)
        return 2
    plan = ev.PLANS[args.dataset]
    existing = [p for d, m in plan if (p := ev.predictions_path(args.out_dir, d, m)).is_file()]
    if existing and not args.overwrite:
        print(f"refused: {existing[0]} exists; rerunning would replace its live latency with cache hits. "
              "Use `rescore`, or pass --overwrite deliberately.", file=sys.stderr)
        return 2
    try:
        budget = RunBudget(args.cost_cap_usd)
    except ValueError as exc:
        print(f"config error: {exc}", file=sys.stderr)
        return 2
    items = _items(args, args.dataset)
    run_id = f"{time.strftime('%Y%m%dT%H%M%S')}-{uuid.uuid4().hex[:8]}"
    routers = _routers(args, configs, examples, budget, run_id)
    fewshot_ids = {e.question_id for e in examples}
    print(f"run {run_id}: provider={args.provider} model={configs['zero_shot'].model_name} "
          f"fingerprint={current['fingerprint'][:16]} per-run cap=${budget.cap_usd:.2f}")

    def progress(number, total, row):
        if not args.quiet and (number == total or number % 25 == 0 or row["status"] != "ok"):
            print(f"  [{row['dataset']}/{row['mode']} {number}/{total}] {row['question_id']} {row['status']}"
                  + (f" ({row['error']})" if row["error"] else ""))

    started = time.perf_counter()
    rows_by_plan = {}
    for dataset, mode in plan:  # fixed order: benchmark zero, benchmark few, routing zero, routing few
        rows_by_plan[(dataset, mode)] = ev.predict_dataset(routers[mode], items[dataset], dataset,
                                                           current["fingerprint"], fewshot_ids, progress)
    wall = time.perf_counter() - started
    # Labels are only compared from here on, after every prediction exists.
    report = ev.build_report(rows_by_plan, items, provider=args.provider, test_data=args.provider == "mock",
                             freeze=current, with_baselines=args.dataset == "test", benchmark=args.benchmark)
    report.update(run_id=run_id, run_at=time.strftime("%Y-%m-%dT%H:%M:%S"), wall_seconds=wall,
                  cost_cap_usd=budget.cap_usd, run_spent_usd=budget.spent_usd, budget_exhausted=budget.exhausted,
                  settings={m: c.settings() for m, c in configs.items()},
                  few_shot_example_ids=current["few_shot_example_ids"])
    name = "metrics.json" if args.dataset == "test" else "metrics_dev.json"
    ev.write_report(args.out_dir, report, rows_by_plan, metrics_name=name)
    _print_summary(report)
    print(f"run spent ${budget.spent_usd:.4f} of the ${budget.cap_usd:.2f} cap; {report['planned_predictions']} "
          f"records written to {args.out_dir} ({name})")
    if budget.exhausted:
        print("WARNING: the cost cap was reached; remaining questions are recorded as budget_exhausted",
              file=sys.stderr)
    if not report["complete"]:
        print("WARNING: some predictions failed; they are recorded and count as incorrect", file=sys.stderr)
    return 0


# --------------------------------------------------------------------------------------- rescore

def rescore(args) -> int:
    problem = _guard(args)
    if problem:
        print("refused:", problem, file=sys.stderr)
        return 2
    plan = ev.PLANS[args.dataset]
    items = _items(args, args.dataset)
    rows_by_plan = {}
    for dataset, mode in plan:
        path = ev.predictions_path(args.out_dir, dataset, mode)
        if not path.is_file():
            print(f"refused: {path} not found", file=sys.stderr)
            return 2
        rows = ev.read_predictions(path)
        problem = ev.validate_records(rows, dataset, mode, items[dataset])
        if problem:
            print("refused:", problem, file=sys.stderr)
            return 2
        rows_by_plan[(dataset, mode)] = rows
    fingerprints = {row["freeze_fingerprint"] for rows in rows_by_plan.values() for row in rows}
    frozen_path = args.out_dir / "freeze.json"
    frozen = json.loads(frozen_path.read_text(encoding="utf-8")) if frozen_path.is_file() else None
    if args.dataset == "test":
        if frozen is None or fingerprints != {frozen.get("fingerprint")}:
            print(f"refused: prediction fingerprints {sorted(f[:16] for f in fingerprints)} do not all match "
                  f"{frozen_path}", file=sys.stderr)
            return 2
    models = {row["model"] for rows in rows_by_plan.values() for row in rows}
    provider = "mock" if models == {MOCK_MODEL} else "claude"

    if args.source == "cache":
        examples, configs, current = _settings(args)
        problem = _freeze_problem(args, current)
        if problem:
            print("refused:", problem, file=sys.stderr)
            return 2
        cache = RouterCache(args.cache_dir)
        mismatches = misses = 0
        for (dataset, mode), rows in rows_by_plan.items():
            router = LLMRouter(None, configs[mode], cache=cache, cache_only=True, examples=examples)
            for row, item in zip(sorted(rows, key=lambda r: r["question_id"]),
                                 sorted(items[dataset], key=lambda i: i["question_id"])):
                prediction = router.classify(item["question"])
                if prediction.status == "cache_miss":
                    misses += row["status"] == "ok"  # failures are never cached
                elif prediction.scope != row["predicted_scope"]:
                    mismatches += 1
        print(f"cache check: {misses} committed ok predictions missing from the cache, {mismatches} cached scopes "
              f"differ from the committed predictions; nothing written")
        return 1 if misses or mismatches else 0

    report = ev.build_report(rows_by_plan, items, provider=provider, test_data=provider == "mock",
                             freeze=frozen, with_baselines=args.dataset == "test", benchmark=args.benchmark)
    report.update(rescored_at=time.strftime("%Y-%m-%dT%H:%M:%S"), rescored_from="prediction CSVs")
    old_path = args.out_dir / ("metrics.json" if args.dataset == "test" else "metrics_dev.json")
    if old_path.is_file():  # keep run metadata that is not derivable from the records
        old = json.loads(old_path.read_text(encoding="utf-8"))
        for key in ("run_id", "run_at", "wall_seconds", "cost_cap_usd", "run_spent_usd", "budget_exhausted",
                    "settings", "few_shot_example_ids"):
            if key in old:
                report[key] = old[key]
    ev.write_report(args.out_dir, report, rows_by_plan, metrics_name=old_path.name, write_predictions=False)
    _print_summary(report)
    print(f"rescored {report['planned_predictions']} records from {args.out_dir}; no model call")
    return 0


# ------------------------------------------------------------------------------------------ main

def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    commands = parser.add_subparsers(dest="command", required=True)

    def common(sub):
        sub.add_argument("--provider", choices=("claude", "mock"), default="claude")
        sub.add_argument("--dataset", choices=tuple(ev.PLANS), default="test")
        sub.add_argument("--out-dir", type=Path, default=DEFAULT_RESULTS)
        sub.add_argument("--cache-dir", type=Path, default=None,
                         help=f"claude default: {DEFAULT_CACHE}; mock default: OUT_DIR/cache")
        sub.add_argument("--ledger", type=Path, default=None,
                         help=f"audit ledger; claude default: {DEFAULT_LEDGER}; mock default: OUT_DIR/ledger.jsonl")
        sub.add_argument("--max-retries", type=int, default=2, help="router retries per question (fingerprinted)")
        sub.add_argument("--benchmark", type=Path, default=ev.BENCHMARK_QUESTIONS)
        sub.add_argument("--routing", type=Path, default=ev.ROUTING_QUESTIONS)

    sub = commands.add_parser("estimate", help="count uncached prompts and estimate cost; no model call")
    common(sub)
    sub.add_argument("--cost-cap-usd", type=float, default=DEFAULT_COST_CAP_USD)
    sub.set_defaults(func=estimate)
    sub = commands.add_parser("freeze", help="write freeze.json and prompts.json")
    common(sub)
    sub.add_argument("--reason", default=None, help="required to re-freeze after test predictions exist")
    sub.set_defaults(func=freeze)
    sub = commands.add_parser("run", help="classify every planned question (paid with --provider claude)")
    common(sub)
    sub.add_argument("--cost-cap-usd", type=float, default=DEFAULT_COST_CAP_USD, help="per-run cap in USD")
    sub.add_argument("--overwrite", action="store_true", help="replace existing prediction CSVs")
    sub.add_argument("--quiet", action="store_true")
    sub.set_defaults(func=run)
    sub = commands.add_parser("rescore", help="recompute metrics without any paid call")
    common(sub)
    sub.add_argument("--from", dest="source", choices=("predictions", "cache"), default="predictions")
    sub.set_defaults(func=rescore)
    args = parser.parse_args(argv)
    if args.cache_dir is None:
        args.cache_dir = DEFAULT_CACHE if args.provider == "claude" else args.out_dir / "cache"
    if args.ledger is None:
        args.ledger = DEFAULT_LEDGER if args.provider == "claude" else args.out_dir / "ledger.jsonl"
    return args.func(args)


if __name__ == "__main__":
    raise SystemExit(main())
