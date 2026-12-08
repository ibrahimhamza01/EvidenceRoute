# Strategy evaluation results

- Systems: rag, agentic, rlm, routed_oracle
- Retrieval config(s): hybrid-rerank@20
- Same question set for every system: True
- Answer judgments used: 176 (judge: us.anthropic.claude-sonnet-4-5-20250929-v1:0)
- Validity violations: 0

## dev

### Answer and evidence quality

| System | n | Correctness | Correct | Cited recall | Cited full cov. | Recall@10 | MRR@10 | Citation gold rate | Citation support | Completeness |
|---|---|---|---|---|---|---|---|---|---|---|
| rag | 44 | 0.602 | 0.432 | 0.498 | 0.390 | 0.498 | 0.470 | 0.463 | 0.960 | 0.433 |
| agentic | 44 | 0.852 | 0.750 | 0.717 | 0.634 | n/a | n/a | 0.501 | n/a | 0.582 |
| rlm | 44 | 0.943 | 0.909 | 0.876 | 0.780 | n/a | n/a | 0.343 | n/a | 0.979 |
| routed_oracle | 44 | 0.886 | 0.818 | 0.815 | 0.732 | 0.786 | 0.645 | 0.465 | 1.000 | 0.979 |

### Abstention and cost

| System | Unanswerable handled | Correct abstention | False abstention | Error rate | Mean latency (s) | Median latency (s) | LLM calls | Tokens | Usage complete |
|---|---|---|---|---|---|---|---|---|---|
| rag | 1.000 | 0.667 | 0.146 | 0.000 | 3.81 | 3.62 | 1.0 | 3002 | 1.000 |
| agentic | 1.000 | 0.667 | 0.000 | 0.000 | 8.76 | 7.90 | 2.0 | 6748 | 1.000 |
| rlm | 1.000 | 0.333 | 0.000 | 0.000 | 85.14 | 27.67 | 12.8 | 56318 | 0.977 |
| routed_oracle | 1.000 | 0.667 | 0.000 | 0.000 | 69.99 | 8.59 | 10.5 | 48972 | 0.977 |

### By scope

| System | Scope | n | Correctness | Cited recall | Cited full cov. | Completeness | Latency (s) |
|---|---|---|---|---|---|---|---|
| rag | simple | 16 | 0.844 | 0.786 | 0.786 | n/a | 3.41 |
| rag | multi_source | 16 | 0.531 | 0.333 | 0.067 | n/a | 4.27 |
| rag | corpus_wide | 12 | 0.375 | 0.369 | 0.333 | 0.433 | 3.72 |
| agentic | simple | 16 | 0.969 | 0.786 | 0.786 | n/a | 7.95 |
| agentic | multi_source | 16 | 0.938 | 0.833 | 0.733 | n/a | 9.72 |
| agentic | corpus_wide | 12 | 0.583 | 0.492 | 0.333 | 0.582 | 8.56 |
| rlm | simple | 16 | 0.969 | 1.000 | 1.000 | n/a | 23.51 |
| rlm | multi_source | 16 | 0.969 | 0.800 | 0.667 | n/a | 31.28 |
| rlm | corpus_wide | 12 | 0.875 | 0.826 | 0.667 | 0.979 | 239.12 |
| routed_oracle | simple | 16 | 0.844 | 0.786 | 0.786 | n/a | 3.41 |
| routed_oracle | multi_source | 16 | 0.938 | 0.833 | 0.733 | n/a | 9.72 |
| routed_oracle | corpus_wide | 12 | 0.875 | 0.826 | 0.667 | 0.979 | 239.12 |

## Judge and human agreement

- Items: 6; exact agreement 0.833; Cohen's kappa 0.714

