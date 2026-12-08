# Strategy evaluation results

- Systems: rag
- Retrieval config(s): hybrid-rerank@50
- Same question set for every system: True
- Answer judgments used: 44 (judge: us.anthropic.claude-sonnet-4-5-20250929-v1:0)
- Validity violations: 0

## dev

### Answer and evidence quality

| System | n | Correctness | Correct | Cited recall | Cited full cov. | Recall@10 | MRR@10 | Citation gold rate | Citation support | Completeness |
|---|---|---|---|---|---|---|---|---|---|---|
| rag | 44 | 0.648 | 0.455 | 0.547 | 0.415 | 0.547 | 0.511 | 0.538 | 0.976 | 0.558 |

### Abstention and cost

| System | Unanswerable handled | Correct abstention | False abstention | Error rate | Mean latency (s) | Median latency (s) | LLM calls | Tokens | Usage complete |
|---|---|---|---|---|---|---|---|---|---|
| rag | 1.000 | 0.667 | 0.073 | 0.000 | 12.61 | 6.55 | 1.0 | 2974 | 1.000 |

### By scope

| System | Scope | n | Correctness | Cited recall | Cited full cov. | Completeness | Latency (s) |
|---|---|---|---|---|---|---|---|
| rag | simple | 16 | 0.844 | 0.786 | 0.786 | n/a | 10.87 |
| rag | multi_source | 16 | 0.594 | 0.433 | 0.133 | n/a | 8.01 |
| rag | corpus_wide | 12 | 0.458 | 0.411 | 0.333 | 0.558 | 21.05 |

