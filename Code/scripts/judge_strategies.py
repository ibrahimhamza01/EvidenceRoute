"""Judge cached strategy outputs and append to a judgment cache (Issue #25).

Already-judged items are skipped, so the command can be resumed. ``--judge mock`` runs
offline. ``--judge claude`` uses the shared ``ClaudeClient`` (Anthropic API or Bedrock,
selected by ``CLAUDE_PROVIDER``).

    PYTHONPATH=Code/src python Code/scripts/judge_strategies.py --judge mock \
        --records Code/results/strategy_eval/mock/records.jsonl \
        --cache Code/results/strategy_eval/mock/judgments.jsonl
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from evidenceroute.evaluation.benchmark import read_csv
from evidenceroute.evaluation.judge import MockJudge, run_judge
from evidenceroute.evaluation.strategy_records import read_records

ROOT = Path(__file__).resolve().parents[2]


class ClaudeJudge:
    """Adapter from the shared ClaudeClient (``generate(prompt) -> LLMResult``) to ``complete``."""

    def __init__(self):
        try:
            from evidenceroute.research.claude_client import ClaudeClient
        except ImportError:
            sys.exit("evidenceroute.research.claude_client is not on this branch yet (Issue #15). "
                     "Use --judge mock, or rebase once #15 is merged.")
        # Always Bedrock: ClaudeClient otherwise falls back to the Anthropic API (and any personal key).
        self.client = ClaudeClient(provider="bedrock", max_tokens=1024, timeout_seconds=120)
        self.model = getattr(self.client, "model_name", "claude")

    def complete(self, prompt: str) -> str:
        return self.client.generate(prompt).text


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--records", type=Path, nargs="+", required=True)
    parser.add_argument("--cache", type=Path, required=True)
    parser.add_argument("--judge", choices=["mock", "claude"], default="mock")
    parser.add_argument("--questions", type=Path, default=ROOT / "data/benchmark/questions.csv")
    parser.add_argument("--chunks", type=Path, default=ROOT / "data/processed/full-v1/chunks.parquet",
                        help="Needed for citation-support judging")
    parser.add_argument("--no-citations", action="store_true", help="Skip citation-support judging")
    parser.add_argument("--limit", type=int, help="Judge only the first N records (live runs)")
    args = parser.parse_args(argv)

    if args.judge == "claude" and args.limit is None:
        parser.error("Live judging requires an explicit --limit")

    questions = {r["question_id"]: r for r in read_csv(args.questions)}
    records = read_records(*args.records)[: args.limit]
    lookup = None
    if not args.no_citations:
        if args.chunks.is_file():
            from evidenceroute.retrieval import load_chunks
            by_id = {c.chunk_id: c for c in load_chunks(args.chunks)}
            lookup = by_id.get
        else:
            print(f"{args.chunks} not found; skipping citation-support judging", file=sys.stderr)

    client = MockJudge() if args.judge == "mock" else ClaudeJudge()
    done = run_judge(client, records, questions, args.cache, chunk_lookup=lookup,
                     judge_citations=not args.no_citations)
    print(f"New judgments: {done or 0}. Cache: {args.cache}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
