# Jeongwon Yoo: individual code

These files are copies of the parts of the group repository that I wrote. The project runs from the group `Code/` folder at the repository root; these copies keep the same folder layout under `Code/` so each file can be matched to its place in the group code.

Snapshot taken on 2026-12-07 from branch `feat/strategy-evaluation`.

## Hybrid retrieval and reranking (Issues #4 and #17)

| File | Purpose |
| --- | --- |
| `src/evidenceroute/retrieval/corpus.py` | Loads and validates chunks; corpus fingerprint |
| `src/evidenceroute/retrieval/filters.py` | Ticker, fiscal year, document and section filters |
| `src/evidenceroute/retrieval/tokenization.py` | Tokenizer for BM25 |
| `src/evidenceroute/retrieval/bm25.py` | Okapi BM25 with a precomputed filter index |
| `src/evidenceroute/retrieval/dense.py` | Sentence-transformer embeddings in Qdrant; index reuse and staleness checks |
| `src/evidenceroute/retrieval/hybrid.py` | Reciprocal Rank Fusion of BM25 and dense rankings |
| `src/evidenceroute/retrieval/rerank.py` | Cross-encoder reranking |
| `src/evidenceroute/retrieval/base.py`, `factory.py`, `__init__.py` | Shared types and wiring |
| `scripts/benchmark_retrieval.py` | Indexing time, index size and query latency |
| `scripts/retrieval_queries.json` | 24 fixed engineering queries for the latency benchmark |
| `scripts/evaluate_retrieval.py` | Recall@K, MRR@10 and full coverage against gold evidence |
| `scripts/demo_retrieval.py` | Command-line search demo |
| `tests/test_retrieval_*.py` | Unit and integration tests |

## End-to-end strategy evaluation (Issue #25)

| File | Purpose |
| --- | --- |
| `src/evidenceroute/evaluation/strategy_records.py` | One record per system and question (JSON Lines) |
| `src/evidenceroute/evaluation/strategy_adapters.py` | Converts Standard RAG, Agentic RAG and RLM outputs into records |
| `src/evidenceroute/evaluation/judge.py` | LLM judge prompts, cached judgments, Cohen's kappa |
| `src/evidenceroute/evaluation/strategy_scoring.py` | All metrics, by split, system and scope; routing gap |
| `src/evidenceroute/evaluation/companies.py` | Company name to ticker matching for completeness |
| `src/evidenceroute/evaluation/resources/corpus_wide_answer_sets.csv` | Qualifying and distractor companies for corpus-wide questions |
| `scripts/run_strategy_eval.py` | Runs one strategy over a benchmark split |
| `scripts/judge_strategies.py` | Judges records not yet in the cache |
| `scripts/verify_strategies.py` | Runs the claim verifier (Issue #30) on records |
| `scripts/make_routed_records.py` | Builds oracle and predicted routed systems from the forced runs |
| `scripts/score_strategies.py` | Scores everything offline |
| `scripts/make_mock_strategy_outputs.py` | Synthetic records for offline tests only |
| `tests/test_strategy_evaluation.py` | 31 offline tests |

## Running

Run from the group repository root, not from this folder:

```bash
export PYTHONPATH=Code/src
python -m pytest Code/tests/test_retrieval_*.py Code/tests/test_strategy_evaluation.py
python Code/scripts/evaluate_retrieval.py --benchmark data/benchmark/questions.csv --gold data/benchmark/gold_evidence.csv
python Code/scripts/score_strategies.py --records Code/results/strategy_eval/heldout-v1/{rag,agentic,rlm,routed_oracle,routed_predicted}.records.jsonl \
  --judgments Code/results/strategy_eval/heldout-v1/judgments.jsonl --human Code/results/strategy_eval/heldout-v1/human_grades.csv \
  --chunks data/processed/full-v1/chunks.parquet --split heldout --output-dir /tmp/heldout_scores
```

Live strategy runs (`run_strategy_eval.py --provider claude`) call Claude on Amazon Bedrock and need AWS credentials; the full commands are in `Code/docs/evaluation.md` in the group repository.

Small edits I made in files owned by teammates are not copied here: the configurable rerank depth in `research/config.py`, `research/retriever.py` and the four RAG scripts (PR #31).
