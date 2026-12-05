# Strategy evaluation results

- Systems: rag, agentic, rlm
- Retrieval config(s): hybrid-rerank@20
- Same question set for every system: True
- Answer judgments used: 132 (judge: us.anthropic.claude-sonnet-4-5-20250929-v1:0)
- Validity violations: 0

## dev

### Answer and evidence quality

| System | n | Correctness | Correct | Cited recall | Cited full cov. | Recall@10 | MRR@10 | Citation gold rate | Citation support | Completeness |
|---|---|---|---|---|---|---|---|---|---|---|
| rag | 44 | 0.602 | 0.432 | 0.498 | 0.390 | 0.498 | 0.470 | 0.463 | 0.960 | 0.433 |
| agentic | 44 | 0.852 | 0.750 | 0.717 | 0.634 | n/a | n/a | 0.501 | n/a | 0.582 |
| rlm | 44 | 0.784 | 0.705 | 0.803 | 0.707 | n/a | n/a | 0.331 | n/a | 0.896 |

### Abstention and cost

| System | Unanswerable handled | Correct abstention | False abstention | Error rate | Mean latency (s) | Median latency (s) | LLM calls | Tokens | Usage complete |
|---|---|---|---|---|---|---|---|---|---|
| rag | 1.000 | 0.667 | 0.146 | 0.000 | 3.81 | 3.62 | 1.0 | 3002 | 1.000 |
| agentic | 1.000 | 0.667 | 0.000 | 0.000 | 8.76 | 7.90 | 2.0 | 6748 | 1.000 |
| rlm | 1.000 | 0.000 | 0.000 | 0.000 | 62.64 | 22.18 | 12.7 | 55743 | 1.000 |

### By scope

| System | Scope | n | Correctness | Cited recall | Cited full cov. | Completeness | Latency (s) |
|---|---|---|---|---|---|---|---|
| rag | simple | 16 | 0.844 | 0.786 | 0.786 | n/a | 3.41 |
| rag | multi_source | 16 | 0.531 | 0.333 | 0.067 | n/a | 4.27 |
| rag | corpus_wide | 12 | 0.375 | 0.369 | 0.333 | 0.433 | 3.72 |
| agentic | simple | 16 | 0.969 | 0.786 | 0.786 | n/a | 7.95 |
| agentic | multi_source | 16 | 0.938 | 0.833 | 0.733 | n/a | 9.72 |
| agentic | corpus_wide | 12 | 0.583 | 0.492 | 0.333 | 0.582 | 8.56 |
| rlm | simple | 16 | 0.906 | 1.000 | 1.000 | n/a | 22.79 |
| rlm | multi_source | 16 | 0.812 | 0.667 | 0.533 | n/a | 26.75 |
| rlm | corpus_wide | 12 | 0.583 | 0.743 | 0.583 | 0.896 | 163.61 |

