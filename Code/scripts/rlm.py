"""Run the RLM research strategy. See Code/docs/rlm.md ("Running RLM") for the full guide.

    python Code/scripts/rlm.py check                          # check setup, no paid calls
    python Code/scripts/rlm.py build-index                    # build the local dense index (one time, no paid calls)
    python Code/scripts/rlm.py run PRESET RUN_ID "QUESTION"   # one paid research run
    python Code/scripts/rlm.py summary RUN_ID [RUN_ID ...]    # headline numbers of finished runs

PRESET is standard, corpus or large. Outputs go to .rlm-runs/RUN_ID/ (report.json, trace.jsonl, console.txt).
Extra CLI flags for run_rlm_research.py can follow the question, for example --no-verify.
"""

from __future__ import annotations

import argparse
import os
import re
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
SRC = ROOT / "Code" / "src"
CHUNKS = ROOT / "data/processed/full-v1/chunks.parquet"
INDEX = ROOT / "data/indexes/full-v1"
RUNS = ROOT / ".rlm-runs"

DEFAULT_MODEL = "us.anthropic.claude-sonnet-4-5-20250929-v1:0"
DEFAULT_REGION = "us-east-1"

# Budget ceilings. A run stops early when it is done.
PRESETS = {
    # A few companies, or one figure across companies (q058 workforce: about $0.60, 80 s).
    "standard": ["--max-provider-attempts", "40", "--max-corpus-operations", "150", "--max-tokens", "200000"],
    # One topic across all 25 companies and up to 75 filings (supply chain: about $1.65, 270 s).
    "corpus": ["--max-provider-attempts", "60", "--max-corpus-operations", "350", "--max-tokens", "350000"],
    # Several metrics across all companies (capital allocation: about $2.15, 260 s).
    "large": ["--max-provider-attempts", "110", "--max-corpus-operations", "600", "--max-tokens", "700000"],
}
COMMON = ["--max-depth", "3", "--max-partitions", "25", "--passages", "9", "--max-queries", "3",
          "--aggregate-threshold", "8", "--max-output-tokens", "8000", "--request-timeout-seconds", "150",
          "--deadline-seconds", "1200", "--max-retries", "1"]


def _environment() -> dict[str, str]:
    """Defaults used for every validated run. A variable that is already set wins."""
    env = dict(os.environ)
    env.setdefault("BEDROCK_MODEL_ID", DEFAULT_MODEL)
    env.setdefault("BEDROCK_REGION", env.get("AWS_REGION") or DEFAULT_REGION)
    env.setdefault("AWS_REGION", env["BEDROCK_REGION"])
    env.setdefault("AWS_DEFAULT_REGION", env["BEDROCK_REGION"])
    env.setdefault("RLM_CONCURRENCY", "4")
    env.setdefault("RLM_INPUT_USD_PER_MILLION", "3.3")
    env.setdefault("RLM_OUTPUT_USD_PER_MILLION", "16.5")
    env["PYTHONPATH"] = os.pathsep.join(filter(None, [str(SRC), env.get("PYTHONPATH")]))
    return env


def _line(label: str, value: str) -> None:
    print(f"{label:<28} {value}")


def check(env: dict[str, str]) -> int:
    ok = True
    _line("Repository root", str(ROOT))
    _line("Model", env["BEDROCK_MODEL_ID"])
    _line("Region", env["BEDROCK_REGION"])
    if sys.version_info >= (3, 10):
        _line("Python", sys.version.split()[0])
    else:
        _line("Python", f"{sys.version.split()[0]} is too old; use 3.10 or newer")
        ok = False
    try:
        import boto3  # noqa: F401
        import pyarrow  # noqa: F401
        import pydantic  # noqa: F401
        import qdrant_client  # noqa: F401
        import sentence_transformers  # noqa: F401
        _line("Python packages", "ok")
    except ImportError as exc:
        _line("Python packages", f"MISSING ({exc.name}): python -m pip install -r Code/requirements.txt")
        return 1
    if CHUNKS.exists():
        _line("Corpus chunks", "ok")
    else:
        _line("Corpus chunks", "MISSING: download data/processed/full-v1 (Code/README.md, S3 section)")
        ok = False
    if not INDEX.exists():
        _line("Dense index", "MISSING: python Code/scripts/rlm.py build-index")
        ok = False

    session = boto3.Session(region_name=env["BEDROCK_REGION"])
    credentials = session.get_credentials()
    if credentials is None:
        _line("AWS credentials", "MISSING: see 'AWS credentials' in Code/docs/rlm.md")
        ok = False
    else:
        try:
            arn = session.client("sts").get_caller_identity()["Arn"]
            _line("AWS credentials", f"ok, from {credentials.method} ({arn})")
        except Exception as exc:  # expired or invalid keys
            _line("AWS credentials", f"REJECTED ({type(exc).__name__}): keys expired or wrong; get new ones")
            ok = False
    if credentials is not None:
        model = env["BEDROCK_MODEL_ID"]
        try:
            bedrock = session.client("bedrock")
            if model.split(".")[0] in {"us", "eu", "apac", "global"}:
                bedrock.get_inference_profile(inferenceProfileIdentifier=model)
            else:
                bedrock.get_foundation_model(modelIdentifier=model)
            _line("Bedrock model", f"visible in {env['BEDROCK_REGION']}")
        except Exception:
            _line("Bedrock model", "NOT CONFIRMED (checking needs bedrock:GetInferenceProfile; "
                                    "a run needs bedrock:InvokeModel and model access)")

    if CHUNKS.exists() and INDEX.exists():
        sys.path.insert(0, str(SRC))
        from evidenceroute.retrieval import load_chunks
        from evidenceroute.retrieval.dense import DenseRetriever, SentenceTransformerEmbedder

        dense = DenseRetriever(load_chunks(CHUNKS), SentenceTransformerEmbedder(), index_path=INDEX)
        try:
            current = dense.is_current()
        finally:
            dense.close()
        if current:
            _line("Dense index", "current (matches the corpus)")
        else:
            _line("Dense index", "STALE: python Code/scripts/rlm.py build-index")
            ok = False
    print("Ready. No paid calls were made." if ok else "Fix the items above, then run check again.")
    return 0 if ok else 1


def build_index() -> int:
    if not CHUNKS.exists():
        print(f"Missing {CHUNKS.relative_to(ROOT)}. Download the processed corpus first (Code/README.md).")
        return 1
    print("Building or reusing data/indexes/full-v1 (BAAI/bge-small-en-v1.5). This can take 5-20 minutes on CPU.")
    sys.path.insert(0, str(SRC))
    from evidenceroute.retrieval import load_chunks
    from evidenceroute.retrieval.dense import DenseRetriever, SentenceTransformerEmbedder

    dense = DenseRetriever(load_chunks(CHUNKS), SentenceTransformerEmbedder(), index_path=INDEX)
    try:
        print("Rebuilt the index." if dense.ensure_index() else "The index is already current. Nothing to do.")
    finally:
        dense.close()
    return 0


def run(env: dict[str, str], preset: str, run_id: str, question: str, extra: list[str]) -> int:
    if not re.fullmatch(r"[A-Za-z0-9._-]+", run_id):
        print("RUN_ID may use letters, digits, '.', '_' and '-' only.")
        return 64
    out = RUNS / run_id
    if (out / "report.json").exists() and env.get("RLM_OVERWRITE") != "1":
        print(f".rlm-runs/{run_id}/report.json exists. Pick a new RUN_ID or set RLM_OVERWRITE=1.")
        return 1
    out.mkdir(parents=True, exist_ok=True)
    command = [
        sys.executable, str(ROOT / "Code/examples/run_rlm_research.py"),
        "--question-id", run_id, "--question", question,
        "--report", f".rlm-runs/{run_id}/report.json", "--trace", f".rlm-runs/{run_id}/trace.jsonl",
        *COMMON, *PRESETS[preset],
        "--concurrency", env["RLM_CONCURRENCY"],
        "--input-usd-per-million", env["RLM_INPUT_USD_PER_MILLION"],
        "--output-usd-per-million", env["RLM_OUTPUT_USD_PER_MILLION"],
        *extra,
    ]
    # Show the output live and keep a copy in console.txt.
    with open(out / "console.txt", "w", encoding="utf-8") as console:
        process = subprocess.Popen(command, cwd=ROOT, env=env, stdout=subprocess.PIPE,
                                   stderr=subprocess.STDOUT, text=True, encoding="utf-8", errors="replace")
        assert process.stdout is not None
        for line in process.stdout:
            sys.stdout.write(line)
            sys.stdout.flush()
            console.write(line)
        code = process.wait()
    print(f"Saved: .rlm-runs/{run_id}/report.json, trace.jsonl, console.txt")
    return code


def summary(env: dict[str, str], run_ids: list[str]) -> int:
    return subprocess.call([sys.executable, str(ROOT / "Code/examples/summarize_rlm_runs.py"), *run_ids],
                           cwd=ROOT, env=env)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Run the RLM research strategy (see Code/docs/rlm.md).")
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("check", help="check setup; no paid calls")
    commands.add_parser("build-index", help="build the local dense index; no paid calls")
    run_parser = commands.add_parser("run", help="one paid research run")
    run_parser.add_argument("preset", choices=sorted(PRESETS))
    run_parser.add_argument("run_id")
    run_parser.add_argument("question")
    summary_parser = commands.add_parser("summary", help="headline numbers of finished runs")
    summary_parser.add_argument("run_ids", nargs="+")
    args, extra = parser.parse_known_args(argv)
    if extra and args.command != "run":
        parser.error(f"unrecognized arguments: {' '.join(extra)}")

    env = _environment()
    if args.command == "check":
        return check(env)
    if args.command == "build-index":
        return build_index()
    if args.command == "run":
        return run(env, args.preset, args.run_id, args.question, extra)
    return summary(env, args.run_ids)


if __name__ == "__main__":
    raise SystemExit(main())
