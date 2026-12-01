"""Replay saved RLM research, offline unless --live explicitly enables Bedrock."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT / "Code" / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "Code" / "src"))

from evidenceroute.research.rlm.corpus import CorpusView
from evidenceroute.research.rlm.limits import ResourceLimits
from evidenceroute.research.rlm.provider import BedrockConverseTransport
from evidenceroute.research.rlm.replay import replay_synthesis


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path, help="Directory containing report.json and trace.jsonl")
    parser.add_argument("--output", type=Path, required=True, help="Directory for the replay artifacts")
    parser.add_argument("--live", action="store_true")
    parser.add_argument("--max-provider-attempts", type=int)
    parser.add_argument("--max-tokens", type=int)
    parser.add_argument("--deadline-seconds", type=float)
    parser.add_argument("--max-retries", type=int)
    parser.add_argument("--max-output-tokens", type=int, default=4000)
    parser.add_argument("--request-timeout-seconds", type=float, default=60)
    parser.add_argument("--input-usd-per-million", type=float)
    parser.add_argument("--output-usd-per-million", type=float)
    args = parser.parse_args()
    report, trace = args.output / "report.json", args.output / "trace.jsonl"
    if report.exists() or trace.exists():
        parser.error("Choose an output directory without an existing replay report or trace.")
    transport, limits = None, None
    if args.live:
        if any(value is None for value in (args.max_provider_attempts, args.max_tokens, args.deadline_seconds, args.max_retries)):
            parser.error("--live requires --max-provider-attempts, --max-tokens, --deadline-seconds, and --max-retries.")
        limits = ResourceLimits(
            max_provider_attempts=args.max_provider_attempts, max_tokens=args.max_tokens,
            deadline_seconds=args.deadline_seconds, max_retries=args.max_retries, max_corpus_operations=0,
            max_output_tokens=args.max_output_tokens, request_timeout_seconds=args.request_timeout_seconds,
            input_usd_per_million=args.input_usd_per_million, output_usd_per_million=args.output_usd_per_million,
        )
        transport = BedrockConverseTransport.from_env()
    result = replay_synthesis(
        args.source / "report.json", args.source / "trace.jsonl", CorpusView.from_canonical(),
        transport=transport, limits=limits, model_name=transport.model_id if transport else "archived",
        output_report=report, output_trace=trace,
    )
    print(result.response.answer)
    print(f"mode={result.report['replay']['mode']} status={result.report['synthesis']['status']} "
          f"attempts={result.report['provider_attempts']} tokens={result.report['total_tokens']} report={report}")
    if any("_persist_failed" in error for error in result.report["errors"]):
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
