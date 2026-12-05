# Strategy evaluation results

- Systems: rag
- Retrieval config(s): hybrid-rerank@20
- Same question set for every system: True
- Answer judgments used: 44 (judge: us.anthropic.claude-sonnet-4-5-20250929-v1:0)
- Validity violations: 0

## dev

### Answer and evidence quality

| System | n | Correctness | Correct | Cited recall | Cited full cov. | Recall@10 | MRR@10 | Citation gold rate | Citation support | Completeness |
|---|---|---|---|---|---|---|---|---|---|---|
| rag | 44 | 0.602 | 0.432 | 0.498 | 0.390 | 0.498 | 0.470 | 0.463 | 0.960 | 0.433 |

### Abstention and cost

| System | Unanswerable handled | Correct abstention | False abstention | Error rate | Mean latency (s) | Median latency (s) | LLM calls | Tokens | Usage complete |
|---|---|---|---|---|---|---|---|---|---|
| rag | 1.000 | 0.667 | 0.146 | 0.000 | 3.81 | 3.62 | 1.0 | 3002 | 1.000 |

### By scope

| System | Scope | n | Correctness | Cited recall | Cited full cov. | Completeness | Latency (s) |
|---|---|---|---|---|---|---|---|
| rag | simple | 16 | 0.844 | 0.786 | 0.786 | n/a | 3.41 |
| rag | multi_source | 16 | 0.531 | 0.333 | 0.067 | n/a | 4.27 |
| rag | corpus_wide | 12 | 0.375 | 0.369 | 0.333 | 0.433 | 3.72 |

