"""Write synthetic strategy outputs for testing the Issue #25 scoring pipeline offline.

The records are random but deterministic (seeded by system and question ID). They only
exercise the scoring code; they are not results and must never be reported as such.

    PYTHONPATH=Code/src python Code/scripts/make_mock_strategy_outputs.py \
        --output Code/results/strategy_eval/mock/records.jsonl
"""

from __future__ import annotations

import argparse
import hashlib
import random
from pathlib import Path

from evidenceroute.evaluation.benchmark import read_csv
from evidenceroute.evaluation.strategy_adapters import RAG_ABSTENTION_MESSAGE
from evidenceroute.evaluation.strategy_records import (
    SYSTEMS, CitedChunk, CostInfo, RoutingInfo, StrategyRecord, write_records,
)

ROOT = Path(__file__).resolve().parents[2]
SCOPES = ("simple", "multi_source", "corpus_wide")
DEFAULT_MAPPING = {"simple": "rag", "multi_source": "agentic", "corpus_wide": "rlm"}
# Probability of a fully correct answer per (strategy, scope); arbitrary, for testing only.
P_CORRECT = {
    "rag": {"simple": 0.8, "multi_source": 0.4, "corpus_wide": 0.1},
    "agentic": {"simple": 0.75, "multi_source": 0.65, "corpus_wide": 0.3},
    "rlm": {"simple": 0.7, "multi_source": 0.6, "corpus_wide": 0.6},
}
COST = {"rag": (1, 4_000, 3.0), "agentic": (5, 20_000, 25.0), "rlm": (20, 120_000, 150.0)}


def _rng(*parts: str) -> random.Random:
    return random.Random(int(hashlib.sha256("|".join(parts).encode()).hexdigest()[:16], 16))


def mock_record(question: dict, gold_ids: list[str], noise_ids: list[str], system: str, run_id: str) -> StrategyRecord:
    rng = _rng(run_id, system, question["question_id"])
    scope = question["scope"]
    routing = None
    if system in ("rag", "agentic", "rlm"):
        strategy = system
    else:
        predicted = scope if system == "routed_oracle" or rng.random() < 0.8 else rng.choice(
            [s for s in SCOPES if s != scope])
        strategy = DEFAULT_MAPPING[predicted]
        routing = RoutingInfo(
            mode="oracle" if system == "routed_oracle" else "predicted",
            predicted_scope=None if system == "routed_oracle" else predicted,
            confidence=None if system == "routed_oracle" else round(rng.uniform(0.4, 0.99), 3),
            chosen_strategy=strategy,
        )
    # Routed systems behave like the strategy they chose on the same question.
    behaviour = _rng(run_id, strategy, question["question_id"])

    cited_ids = [c for c in gold_ids if behaviour.random() < P_CORRECT[strategy][scope] + 0.15]
    cited_ids += behaviour.sample(noise_ids, k=min(len(noise_ids), behaviour.randint(0, 2)))
    if question["answerable"] == "true":
        roll = behaviour.random()
        if roll < P_CORRECT[strategy][scope]:
            text = question["expected_answer"]
        elif roll < P_CORRECT[strategy][scope] + 0.15:
            text = question["expected_answer"].split(".")[0] + "."
        elif roll < P_CORRECT[strategy][scope] + 0.25:
            text, cited_ids = RAG_ABSTENTION_MESSAGE, []
        else:
            text = "The filings describe related matters but the figures differ from the reference."
    else:
        if behaviour.random() < 0.6:
            text, cited_ids = RAG_ABSTENTION_MESSAGE, []
        else:
            text = "The company reported a figure in its filing."
    cited_ids = list(dict.fromkeys(cited_ids))
    answer = text + "".join(f" [{c}]" for c in cited_ids)
    retrieved = list(dict.fromkeys(cited_ids + behaviour.sample(noise_ids, k=min(len(noise_ids), 8))))
    behaviour.shuffle(retrieved)

    calls, tokens, seconds = COST[strategy]
    abstained = text == RAG_ABSTENTION_MESSAGE
    return StrategyRecord(
        run_id=run_id, question_id=question["question_id"], system=system, strategy=strategy,
        retrieval_config="mock", provider="mock", model=None,
        status="no_evidence" if abstained else "success", answer=answer, abstained=abstained,
        retrieved_chunk_ids=retrieved, retrieval_ranked=strategy == "rag",
        cited=[CitedChunk(chunk_id=c) for c in cited_ids], routing=routing,
        cost=CostInfo(
            latency_seconds=round(seconds * behaviour.uniform(0.5, 1.5), 3),
            llm_calls=max(1, round(calls * behaviour.uniform(0.5, 1.5))),
            input_tokens=round(tokens * 0.9 * behaviour.uniform(0.5, 1.5)),
            output_tokens=round(tokens * 0.1 * behaviour.uniform(0.5, 1.5)),
        ),
    )


def make_records(questions: list[dict], gold_rows: list[dict], run_id: str = "mock") -> list[StrategyRecord]:
    gold_by_q: dict[str, list[str]] = {}
    for r in gold_rows:
        if r["relevance"] == "supporting" and r["chunk_ids"]:
            gold_by_q.setdefault(r["question_id"], []).extend(r["chunk_ids"].split(";"))
    all_ids = sorted({c for ids in gold_by_q.values() for c in ids})
    records = []
    for system in SYSTEMS:
        for q in questions:
            own = list(dict.fromkeys(gold_by_q.get(q["question_id"], [])))
            noise = [c for c in all_ids if c not in own]
            records.append(mock_record(q, own, noise, system, run_id))
    return records


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--questions", type=Path, default=ROOT / "data/benchmark/questions.csv")
    parser.add_argument("--gold", type=Path, default=ROOT / "data/benchmark/gold_evidence.csv")
    parser.add_argument("--run-id", default="mock")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args(argv)
    records = make_records(read_csv(args.questions), read_csv(args.gold), args.run_id)
    print(f"Wrote {write_records(args.output, records)} mock records to {args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
