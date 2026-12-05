"""Run one strategy over benchmark questions and save StrategyRecords (Issue #25).

Each finished question is appended to ``records.jsonl`` at once, so an interrupted run
resumes where it stopped: questions already in the file for this run and system are skipped.
Every strategy uses the same retrieval configuration label, which the scorer checks.

    # Offline check (no API calls): mock LLM, BM25
    PYTHONPATH=Code/src python Code/scripts/run_strategy_eval.py --strategy rag \\
        --run-id smoke --provider mock --retrieval bm25 --limit 3

    # Live (paid): Standard RAG on the dev split with the shared retrieval config
    PYTHONPATH=Code/src python Code/scripts/run_strategy_eval.py --strategy rag \\
        --run-id live-v1 --provider claude --split dev

    # Live (paid): RLM runs through Code/scripts/rlm.py and converts each report.json
    PYTHONPATH=Code/src python Code/scripts/run_strategy_eval.py --strategy rlm \\
        --run-id live-v1 --provider claude --split dev --limit 2

Questions get no ticker or year filters: each strategy works from the question text, as a
user's question would arrive. Raw outputs go to ``<output-dir>/raw/`` (ignored by Git).
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

from evidenceroute.evaluation.benchmark import read_csv
from evidenceroute.evaluation.strategy_adapters import from_agentic_state, from_rlm_report, from_standard_rag
from evidenceroute.evaluation.strategy_records import append_record, read_records
from evidenceroute.research.retriever import DEFAULT_RERANK_CANDIDATES, RETRIEVAL_METHODS

ROOT = Path(__file__).resolve().parents[2]
DEFAULT_QUESTIONS = ROOT / "data/benchmark/questions.csv"
DEFAULT_CORPUS = ROOT / "data/processed/full-v1/chunks.parquet"
DEFAULT_INDEX = ROOT / "data/indexes/full-v1"
RESULTS = ROOT / "Code/results/strategy_eval"

# RLM budget preset per question scope (presets are defined in Code/scripts/rlm.py).
RLM_PRESETS = {"simple": "standard", "multi_source": "standard", "corpus_wide": "corpus"}


def retrieval_label(method: str, rerank_candidates: int) -> str:
    """One label for every strategy, e.g. ``hybrid-rerank@20``."""
    return f"{method}@{rerank_candidates}" if method == "hybrid-rerank" else method


def git_sha() -> str | None:
    try:
        return subprocess.run(["git", "rev-parse", "--short", "HEAD"], cwd=ROOT, capture_output=True,
                              text=True, check=True).stdout.strip() or None
    except Exception:
        return None


def select_questions(rows: list[dict], split: str, ids: list[str] | None, limit: int | None) -> list[dict]:
    if ids:
        wanted = set(ids)
        rows = [r for r in rows if r["question_id"] in wanted]
        missing = wanted - {r["question_id"] for r in rows}
        if missing:
            raise SystemExit(f"Unknown question IDs: {sorted(missing)}")
    elif split != "all":
        rows = [r for r in rows if r["eval_split"] == split]
    return rows[:limit] if limit is not None else rows


class RecordingRetriever:
    """Pass-through retriever that keeps the last ranked result list."""

    def __init__(self, inner):
        self.inner = inner
        self.last: list = []

    def search(self, query, top_k=10, filters=None):
        self.last = list(self.inner.search(query, top_k=top_k, filters=filters))
        return self.last

    def __getattr__(self, name):
        return getattr(self.inner, name)


def _write_raw(path: Path, payload: dict) -> str:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, default=str), encoding="utf-8")
    return str(path.relative_to(ROOT)) if path.is_relative_to(ROOT) else str(path)


def build_retriever(args):
    from evidenceroute.research.retriever import build_research_retriever
    from evidenceroute.retrieval import load_chunks

    corpus = load_chunks(args.chunks)
    retriever = build_research_retriever(corpus, args.retrieval, embedder_name=args.embedder,
                                         index_dir=args.index_dir, rerank_candidates=args.rerank_candidates)
    return corpus, retriever


def llm_client(args, question: str, strategy: str):
    if args.provider == "claude":
        from evidenceroute.research.claude_client import ClaudeClient
        # Always Bedrock: ClaudeClient otherwise falls back to the Anthropic API (and any personal key).
        return ClaudeClient(provider="bedrock", max_tokens=args.max_output_tokens,
                            timeout_seconds=args.llm_timeout_seconds)
    if strategy == "agentic":
        from evidenceroute.research.agentic.offline import OfflineAgentLLM
        return OfflineAgentLLM(question)
    sys.path.insert(0, str(ROOT / "Code/scripts"))
    from run_standard_rag import MockCitingLLM
    return MockCitingLLM()


def run_rag(args, row, retriever, common) -> object:
    from evidenceroute.research.budget import BudgetedLLMClient, ExecutionBudget, ExecutionLimits
    from evidenceroute.research.pipeline import run_standard_rag

    budget = ExecutionBudget(ExecutionLimits(max_llm_calls=args.max_llm_calls,
                                             max_total_tokens=args.max_total_tokens,
                                             max_seconds=args.max_seconds))
    recorder = RecordingRetriever(retriever)
    metrics: list = []
    response = run_standard_rag(row["question"], recorder, BudgetedLLMClient(llm_client(args, row["question"], "rag"),
                                                                              budget),
                                top_k=args.top_k, metrics_callback=metrics.append)
    raw = _write_raw(args.output_dir / "raw" / "rag" / f"{row['question_id']}.json", {
        "response": response.model_dump(mode="json"), "budget": budget.snapshot(),
        "metrics": vars(metrics[0]) if metrics else None,
        "retrieved": [{"chunk_id": r.chunk.chunk_id, "score": r.score} for r in recorder.last],
    })
    return from_standard_rag(response, retrieved=recorder.last, metrics=metrics[0] if metrics else None,
                             raw_trace_path=raw, **common)


def run_agentic(args, row, corpus, retriever, common) -> object:
    from evidenceroute.research.agentic.tools import SECTools
    from evidenceroute.research.agentic.workflow import run_agentic_rag
    from evidenceroute.research.budget import ExecutionLimits

    client = llm_client(args, row["question"], "agentic")
    started = time.perf_counter()
    state = run_agentic_rag(row["question"], SECTools(corpus, retriever),
                            client, top_k=args.top_k,
                            max_rounds=args.max_rounds, max_tool_calls=args.max_tool_calls,
                            limits=ExecutionLimits(max_llm_calls=args.max_llm_calls,
                                                   max_total_tokens=args.max_total_tokens,
                                                   max_seconds=args.max_seconds))
    latency = time.perf_counter() - started
    raw = _write_raw(args.output_dir / "raw" / "agentic" / f"{row['question_id']}.json", {
        **{k: v for k, v in state.items() if k != "evidence"},
        "evidence": [{"chunk_id": r.chunk.chunk_id, "score": r.score} for r in state.get("evidence", [])],
    })
    return from_agentic_state(state, latency_seconds=latency, raw_trace_path=raw,
                              model=getattr(client, "model_name", None), **common)


def dense_index_path(index_dir: Path, embedder: str) -> Path:
    """The per-model index directory that build_research_retriever uses, found without loading the model."""
    prefix = ("sentence-transformers_" + embedder).replace("/", "_").replace(":", "_")
    matches = [p for p in Path(index_dir).iterdir() if p.is_dir() and p.name.split("#", 1)[0] == prefix]
    if len(matches) != 1:
        raise SystemExit(f"Expected one dense index for {embedder} under {index_dir}, found {len(matches)}. "
                         "Run Standard RAG once with --retrieval hybrid to build it.")
    return matches[0]


def rlm_report_usable(report: dict) -> bool:
    """A saved report is reused only if the model actually answered: no run errors and tokens used."""
    return not report.get("errors") and (report.get("total_tokens") or 0) > 0


def run_rlm(args, row, common) -> object:
    rlm_id = f"{args.run_id}-{row['question_id']}"
    report_path = ROOT / ".rlm-runs" / rlm_id / "report.json"
    stale = report_path.exists() and not rlm_report_usable(json.loads(report_path.read_text(encoding="utf-8")))
    if not report_path.exists() or stale:
        extra = (["--no-rerank"] if args.retrieval == "hybrid"
                 else ["--rerank-candidates", str(args.rerank_candidates)])
        # Same dense index as Standard and Agentic RAG (rlm.py defaults to data/indexes/full-v1 itself).
        extra += ["--index-path", str(dense_index_path(args.index_dir, args.embedder).relative_to(ROOT))]
        preset = args.rlm_preset or RLM_PRESETS[row["scope"]]
        env = dict(os.environ, RLM_OVERWRITE="1") if stale else None  # replace a failed earlier attempt
        code = subprocess.call([sys.executable, str(ROOT / "Code/scripts/rlm.py"), "run", preset, rlm_id,
                                row["question"], *extra], cwd=ROOT, env=env)
        if not report_path.exists():
            raise RuntimeError(f"rlm.py exited with {code} and wrote no report for {rlm_id}")
    report = json.loads(report_path.read_text(encoding="utf-8"))
    return from_rlm_report(report, question_id=row["question_id"],
                           raw_trace_path=str(report_path.relative_to(ROOT)), **common)


def preflight(args) -> None:
    """One tiny Bedrock call before a paid run, so credential or access problems stop the run
    with the real error instead of being recorded as generation errors for every question."""
    from evidenceroute.research.claude_client import ClaudeClient
    try:
        result = ClaudeClient(provider="bedrock", max_tokens=8, timeout_seconds=60).generate("Reply with OK.")
    except Exception as exc:
        cause = exc.__cause__ or exc.__context__
        detail = f"{type(exc).__name__}: {exc}" + (f" (caused by {type(cause).__name__}: {cause})" if cause else "")
        raise SystemExit(f"Bedrock check failed, nothing was run. {detail}\n"
                         "Check: AWS keys exported in this terminal (aws sts get-caller-identity), "
                         "BEDROCK_REGION, and model access for BEDROCK_MODEL_ID.")
    print(f"Bedrock check passed ({result.model_name}).")


def split_errored(out: Path) -> set[str]:
    """Keep finished records; move error records aside so a rerun retries those questions."""
    if not out.exists():
        return set()
    records = read_records(out)
    errored = [r for r in records if r.error is not None]
    if errored:
        aside = out.with_name(out.name.replace(".records.jsonl", ".errors.jsonl"))
        with aside.open("a", encoding="utf-8") as f:
            for r in errored:
                f.write(r.model_dump_json() + "\n")
        kept = [r for r in records if r.error is None]
        out.write_text("".join(r.model_dump_json() + "\n" for r in kept), encoding="utf-8")
        print(f"Moved {len(errored)} error records to {aside}; those questions will be retried.")
    return {r.question_id for r in read_records(out)}


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--strategy", choices=["rag", "agentic", "rlm"], required=True)
    parser.add_argument("--run-id", required=True)
    parser.add_argument("--provider", choices=["mock", "claude"], default="mock")
    parser.add_argument("--split", choices=["dev", "heldout", "all"], default="dev")
    parser.add_argument("--question-id", action="append", dest="question_ids")
    parser.add_argument("--limit", type=int)
    parser.add_argument("--questions", type=Path, default=DEFAULT_QUESTIONS)
    parser.add_argument("--chunks", type=Path, default=DEFAULT_CORPUS)
    parser.add_argument("--index-dir", type=Path, default=DEFAULT_INDEX)
    parser.add_argument("--retrieval", choices=RETRIEVAL_METHODS, default="hybrid-rerank")
    parser.add_argument("--embedder", default="BAAI/bge-small-en-v1.5",
                        help="'hashing' runs the dense path offline (not semantic; smoke tests only)")
    parser.add_argument("--rerank-candidates", type=int, default=DEFAULT_RERANK_CANDIDATES)
    parser.add_argument("--top-k", type=int, default=5)
    parser.add_argument("--max-rounds", type=int, default=3)
    parser.add_argument("--max-tool-calls", type=int, default=24)
    parser.add_argument("--max-llm-calls", type=int, default=8)
    parser.add_argument("--max-total-tokens", type=int, default=32000)
    parser.add_argument("--max-seconds", type=float, default=180.0)
    parser.add_argument("--llm-timeout-seconds", type=float, default=150.0)
    # 4096 matches the setting the #21 live Agentic validation needed for complete synthesis.
    parser.add_argument("--max-output-tokens", type=int, default=4096)
    parser.add_argument("--rlm-preset", choices=["standard", "corpus", "large"],
                        help="Override the per-scope RLM preset")
    parser.add_argument("--output-dir", type=Path, help="Default: Code/results/strategy_eval/<run-id>")
    args = parser.parse_args(argv)

    if args.strategy == "rlm" and args.provider == "mock":
        parser.error("RLM has no offline provider; its own tests cover the workflow offline")
    if args.strategy == "rlm" and args.embedder == "hashing":
        parser.error("RLM needs the semantic index; --embedder hashing is for offline RAG smoke tests")
    if args.strategy == "rlm" and args.retrieval == "bm25":
        parser.error("Use --retrieval hybrid or hybrid-rerank for RLM (rlm.py's --bm25-only is a debug mode)")
    if args.provider == "claude" and args.limit is None and not args.question_ids and args.split == "all":
        parser.error("A paid run over every split needs --limit or --question-id")

    args.output_dir = args.output_dir or RESULTS / args.run_id
    out = args.output_dir / f"{args.strategy}.records.jsonl"
    done = split_errored(out)
    rows = [r for r in select_questions(read_csv(args.questions), args.split, args.question_ids, args.limit)
            if r["question_id"] not in done]
    print(f"{args.strategy}: {len(rows)} questions to run, {len(done)} already in {out}")
    if not rows:
        return 0

    if args.provider == "claude":
        preflight(args)

    corpus = retriever = None
    if args.strategy in ("rag", "agentic"):
        corpus, retriever = build_retriever(args)

    common_base = dict(run_id=args.run_id, provider="bedrock" if args.provider == "claude" else "mock",
                       retrieval_config=retrieval_label(args.retrieval, args.rerank_candidates),
                       git_sha=git_sha(), runner_filters=None)
    failures = 0
    recent_errors: list[str] = []
    for i, row in enumerate(rows, 1):
        common = dict(common_base, question_id=row["question_id"],
                      created_at=datetime.now(timezone.utc).isoformat(timespec="seconds"))
        started = time.perf_counter()
        try:
            if args.strategy == "rag":
                record = run_rag(args, row, retriever, common)
            elif args.strategy == "agentic":
                record = run_agentic(args, row, corpus, retriever, common)
            else:
                common.pop("question_id")
                record = run_rlm(args, row, common)
        except Exception as exc:  # keep going; a crashed question is reported, not recorded
            failures += 1
            print(f"[{i}/{len(rows)}] {row['question_id']} FAILED: {type(exc).__name__}: {exc}", file=sys.stderr)
            continue
        append_record(out, record)
        print(f"[{i}/{len(rows)}] {row['question_id']} {record.status} abstained={record.abstained} "
              f"cited={len(record.cited)} tokens={record.cost.total_tokens} "
              f"{time.perf_counter() - started:.1f}s")
        recent_errors = (recent_errors + [record.error])[-3:] if record.error else []
        if len(recent_errors) == 3 and len(set(recent_errors)) == 1:
            print(f"Stopping: three questions in a row ended with {recent_errors[0]}. "
                  "Fix the cause and rerun the same command; errored questions are retried.", file=sys.stderr)
            return 1
    print(f"Wrote {out}. Failed questions: {failures}.")
    return 1 if failures else 0


if __name__ == "__main__":
    raise SystemExit(main())
