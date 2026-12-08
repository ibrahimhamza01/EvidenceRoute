# Strategy evaluation results

- Systems: rag, agentic, rlm, routed_predicted, routed_oracle
- Retrieval config(s): hybrid-rerank@20
- Same question set for every system: True
- Answer judgments used: 105 (judge: us.anthropic.claude-sonnet-4-5-20250929-v1:0)
- Validity violations: 0

## heldout

### Answer and evidence quality

| System | n | Correctness | Correct | Cited recall | Cited full cov. | Recall@10 | MRR@10 | Citation gold rate | Citation support | Completeness |
|---|---|---|---|---|---|---|---|---|---|---|
| rag | 21 | 0.762 | 0.619 | 0.556 | 0.444 | 0.611 | 0.574 | 0.536 | n/a | 0.722 |
| agentic | 21 | 0.810 | 0.714 | 0.630 | 0.556 | n/a | n/a | 0.419 | n/a | 0.556 |
| rlm | 21 | 0.905 | 0.857 | 0.898 | 0.833 | n/a | n/a | 0.346 | n/a | 0.889 |
| routed_predicted | 21 | 0.857 | 0.810 | 0.676 | 0.556 | 0.812 | 0.667 | 0.454 | n/a | 0.889 |
| routed_oracle | 21 | 0.857 | 0.810 | 0.676 | 0.611 | 0.875 | 0.729 | 0.436 | n/a | 0.889 |

### Abstention and cost

| System | Unanswerable handled | Correct abstention | False abstention | Error rate | Mean latency (s) | Median latency (s) | LLM calls | Tokens | Usage complete |
|---|---|---|---|---|---|---|---|---|---|
| rag | 1.000 | 0.667 | 0.111 | 0.000 | 4.87 | 4.87 | 1.0 | 2826 | 1.000 |
| agentic | 1.000 | 1.000 | 0.111 | 0.000 | 9.14 | 8.47 | 1.9 | 4303 | 1.000 |
| rlm | 1.000 | 1.000 | 0.000 | 0.000 | 101.10 | 32.30 | 13.1 | 58467 | 1.000 |
| routed_predicted | 1.000 | 1.000 | 0.056 | 0.000 | 62.40 | 5.49 | 8.2 | 38178 | 1.000 |
| routed_oracle | 1.000 | 1.000 | 0.056 | 0.000 | 83.98 | 10.26 | 10.7 | 50280 | 1.000 |

### By scope

| System | Scope | n | Correctness | Cited recall | Cited full cov. | Completeness | Latency (s) |
|---|---|---|---|---|---|---|---|
| rag | simple | 9 | 0.889 | 0.750 | 0.750 | n/a | 4.33 |
| rag | multi_source | 7 | 0.571 | 0.429 | 0.143 | n/a | 5.33 |
| rag | corpus_wide | 5 | 0.800 | 0.333 | 0.333 | 0.722 | 5.20 |
| agentic | simple | 9 | 0.889 | 0.875 | 0.875 | n/a | 6.28 |
| agentic | multi_source | 7 | 0.857 | 0.500 | 0.429 | n/a | 13.60 |
| agentic | corpus_wide | 5 | 0.600 | 0.278 | 0.000 | 0.556 | 8.07 |
| rlm | simple | 9 | 1.000 | 1.000 | 1.000 | n/a | 23.38 |
| rlm | multi_source | 7 | 0.857 | 0.786 | 0.714 | n/a | 40.48 |
| rlm | corpus_wide | 5 | 0.800 | 0.889 | 0.667 | 0.889 | 325.89 |
| routed_predicted | simple | 9 | 0.889 | 0.750 | 0.750 | n/a | 4.49 |
| routed_predicted | multi_source | 7 | 0.929 | 0.571 | 0.429 | n/a | 11.37 |
| routed_predicted | corpus_wide | 5 | 0.700 | 0.722 | 0.333 | 0.889 | 238.07 |
| routed_oracle | simple | 9 | 0.889 | 0.750 | 0.750 | n/a | 4.33 |
| routed_oracle | multi_source | 7 | 0.857 | 0.500 | 0.429 | n/a | 13.60 |
| routed_oracle | corpus_wide | 5 | 0.800 | 0.889 | 0.667 | 0.889 | 325.89 |

### Routing gap (predicted minus oracle, n=21, router accuracy 0.857)

| Metric | Predicted | Oracle | Gap |
|---|---|---|---|
| correctness_score | 0.857 | 0.857 | 0.000 |
| cited_recall | 0.676 | 0.676 | 0.000 |
| cited_full_coverage | 0.556 | 0.611 | -0.056 |
| completeness | 0.889 | 0.889 | 0.000 |
| false_abstention | 0.056 | 0.056 | 0.000 |
| latency_seconds | 62.396 | 83.981 | -21.585 |
| total_tokens | 38178.381 | 50279.714 | -12101.333 |

## Judge and human agreement

- Items: 24; exact agreement 0.917; Cohen's kappa 0.812

