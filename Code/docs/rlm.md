# RLM-inspired recursive research

This is the Issue #16 research strategy. It is **RLM-inspired recursive long-context processing**: Python holds the corpus and the budget, and Claude Sonnet 4.5 is called on bounded subsets, then on compact findings. The root model does not browse the corpus through an open tool loop.

It is not a general research-management framework. Standard RAG, Agentic RAG, routing, and the API are unchanged.

## Division of labor

Python resolves companies, years, documents, and sections from canonical metadata. It partitions filings, runs hybrid retrieval, attaches provenance, deduplicates identical observations, checks arithmetic, validates citation identifiers, accounts for coverage, and enforces resource limits.

Claude interprets the question, states research criteria, reads excerpts, extracts observations (including counterevidence), requests a narrower follow-up when the evidence reveals a new entity, metric, mechanism, or unresolved question, and writes the synthesis. Claude is not asked to regenerate filing metadata.

## Workflow

1. **Plan.** One JSON plan: objective, criteria, search queries, and optional ticker, year, document, and section restrictions. The planner sees a metadata catalog, not filing text.
2. **Resolve.** Python turns that plan and the question text into real filings.
   - A strong phrase such as "every company" or "all companies" expands to every applicable company. "Each company" does that only when the question has not already named companies.
   - Company names and uppercase tickers in the question are kept even if the plan omits them, and extra companies proposed by the plan are not added.
   - "Which companies" with no named company expands to the whole applicable set.
   - Years named in the question are kept. A year that is not in the corpus is recorded as missing and is not silently replaced.
   - A section id the question names is kept, and the plan cannot add or drop it. A plan that names sections restricts retrieval to those sections. An explicit section that is not in the corpus is recorded as missing and does not cause a search of every other section. Child tasks inherit that restriction.
   - If the question names nothing and the plan names nothing, the applicable set is the whole corpus. If the plan names only unknown tickers, the scope stays empty and the miss is recorded.
   - There is no global cap on how many sources a question may name.
3. **Partition.** Filings for the same company stay together so years can be compared. Companies are packed round-robin into at most `max_partitions` partitions. Packing never drops a filing. Partition ids, document ids, and order are stored on the report.
4. **Investigate.** Each depth-1 call answers the portion of the original question covered by its assigned filings. The prompt lists exact document IDs and treats the original question and criteria as context. Searches run per filing. The window keeps the first hit of the primary query, promotes passages that rank across several queries, and interleaves filings before giving any filing a second slot. The trace records both the per-query hits and the selected window. Passages preserve the corpus text and line breaks.
5. **Reinvestigate.** Follow-ups run in later breadth-first waves and inherit their parent's document and section restrictions. Python resolves exact IDs and unambiguous filing labels against that inventory and records rejected references. A follow-up can request one immediate neighbor before or after a delivered chunk in the same filing section. The read counts as one corpus operation and uses the existing passage window. The final-synthesis reserve applies to follow-ups and intermediate aggregation.
6. **Aggregate.** Original findings and chunk provenance stay in the report. For batches above the aggregation threshold, the model consolidates claims using evidence from the batch's own filings and short excerpts. Checked calculations carry through to the final call. Final synthesis compares across batches and writes cited Markdown.
7. **Publish.** Python checks `[chunk:CHUNK_ID]` citations against the evidence supplied to final synthesis and the resolved scope. It removes statements with unavailable citations and qualifies statements that mix available and unavailable citations. When final synthesis fails, the publisher can still show accepted findings. The answer adds a concise coverage note and can state material content gaps. The report records the detailed diagnostics.

Depth counts investigation calls. Planning and aggregation spend provider attempts and tokens, not investigation depth. `max_depth` 1 runs the initial partitions and still allows a final synthesis. `max_depth` 2 also allows one follow-up wave.

## Provider contract

Planning returns a small JSON object with the objective, criteria, queries and optional source restrictions. Investigation returns findings, focused follow-ups and uncertainties.

```json
{
  "findings": [{"claim": "...", "evidence_ids": ["..."], "uncertainty": null}],
  "follow_ups": [{"objective": "...", "queries": ["..."], "document_ids": null, "evidence_ids": null, "adjacent": null}],
  "unresolved": []
}
```

An investigation can attach `calculation: {op, operands: [{value, unit, evidence_id}], result, result_unit}` to the finding that depends on it. Intermediate aggregation returns a JSON object with consolidated `findings`. Final synthesis returns directly cited Markdown. If a legacy JSON response is appended to the Markdown, the publisher keeps the cited Markdown and records the unexpected suffix in diagnostics.

Claude Sonnet 4.5 is called through the Bedrock Converse API. Configuration is `BEDROCK_MODEL_ID` and `BEDROCK_REGION` or `AWS_REGION`. A truncated or unparseable response gets one bounded recovery attempt, within `max_retries` and the provider-attempt cap. A failed call keeps findings already accepted and the run returns an incomplete result. Tests inject a fake transport. Nothing in the test suite sends a paid request.

## Provenance, numbers, and coverage

Each accepted finding stores the canonical chunk fields: company, ticker, fiscal year, document id, section id, chunk id, `char_start`, `char_end`, and the SEC URL. Those fields are copied from the chunk record. The same sentence from two filings stays two pieces of evidence.

For quantitative questions, the prompts require the model to establish the reporting entity, period, scope and units from headings, tables and notes. They prefer directly reported consolidated values when the question concerns the company as a whole. The model requests focused evidence or states uncertainty when a derived number conflicts with a direct disclosure or when a passage is missing material context.

The validator treats raw, `chunk:`-prefixed and bracketed IDs as equivalent for findings, operands and rereads. A derived finding passes only if each operand number appears in its cited passage, addition and subtraction use matching units, the arithmetic matches, and the evidence carries no declared uncertainty. A rejected finding is withheld from synthesis and fallback. The publisher also suppresses unsupported restatements of a known rejected result in a line citing the same evidence.

Coverage counts are not the same thing as semantic support:

| Record | Meaning |
| --- | --- |
| Assigned | Filings the question resolved to |
| Searched | A retrieval query actually ran |
| Retrieved | The query returned a passage |
| Inspected | A passage was delivered to a completed model call |
| `not_checked` | Citations exist and were not dropped; entailment was not independently verified |

`verification_status="supported"` is not used. A retrieval miss is reported as a miss, not as proof that a disclosure is absent. The answer always says it is not an exhaustive review. Searching every assigned filing does not change that sentence.

## Resource limits and reports

`ResourceLimits` is enforced by the host before each provider call and corpus operation: `max_depth`, `max_provider_attempts`, `max_partitions`, `max_tokens`, `deadline_seconds`, `max_retries`, `max_corpus_operations`. `passages_per_call`, `max_queries`, and `aggregate_threshold` bound prompt size. They are not caps on how many sources or conclusions a question may have. These configured numbers are not raised to make a call fit.

Before each model call the host reserves a conservative input estimate (about one token per three characters) plus the call's maximum output allowance. If that reservation does not fit in the remaining token budget, the call is not sent. The request timeout is the smaller of `request_timeout_seconds` and the time left before the deadline. After the call, actual usage replaces the reservation. If the provider reports more tokens than the estimate, the output allowance, or `max_tokens`, the report sets `token_overrun`. The result of that call is kept.

When input and output prices in USD per million tokens are both set, the report includes `approximate_cost_usd`. There is no pricing catalog.

`run_research` returns a `ResearchResponse` with `strategy="rlm"` plus a JSON report. The report records the question id, the published answer, tasks, assigned and inspected sources, filings that could not be reached, evidence ids, findings, attempts, actual tokens, the input estimate, the reserved output allowance, overruns, latency, incomplete coverage, errors, and cost. An optional JSONL trace records each call's sanitized system prompt, user prompt, and response text, plus token estimates. It does not record credentials, authorization headers, or hidden reasoning. If writing the files fails, the in-memory result is still returned and the report's error list says the write failed.

## Files

| File | Role |
| --- | --- |
| `Code/src/evidenceroute/research/rlm/workflow.py` | Plan, investigate, aggregate, publish |
| `Code/src/evidenceroute/research/rlm/scope.py` | Deterministic source resolution |
| `Code/src/evidenceroute/research/rlm/partition.py` | Fair filing partitions |
| `Code/src/evidenceroute/research/rlm/corpus.py` | Read-only corpus view |
| `Code/src/evidenceroute/research/rlm/provider.py` | JSON and text calls, fake transport, Bedrock |
| `Code/src/evidenceroute/research/rlm/findings.py` | Provenance and arithmetic |
| `Code/src/evidenceroute/research/rlm/limits.py` | Budgets |
| `Code/src/evidenceroute/research/rlm/report.py` | JSON and JSONL output |
| `Code/examples/run_rlm_research.py` | Owner-operated live command |

The corpus view reads `data/filings_manifest.csv`, `data/companies.csv`, and `data/processed/full-v1/`. Live search uses in-memory BM25, the existing `BAAI/bge-small-en-v1.5` Qdrant index, reciprocal rank fusion, and the BGE cross-encoder. The command refuses to build or rebuild the vector index.

## Offline tests

From the repository root, with the existing environment:

```bash
PYTHONPATH=Code/src /home/ubuntu/dl-venv/bin/python -m pytest Code/tests/test_rlm_research.py -q
```

The tests use synthetic filings and the real manifest. They do not call Bedrock.

## Corrections before the first live run

The simplified architecture is unchanged. These host corrections are in place:

- Retrieval is per filing and interleaved across filings and queries. A filing that is not searched is listed in `documents_not_reached`.
- Token checks reserve an input estimate and the maximum output allowance before the request. The timeout cannot exceed the remaining deadline. Estimates and overruns are reported. Budgets are unchanged.
- One-finding-per-company sets are batched across companies when they exceed `aggregate_threshold`. Original findings stay in the report. Optional follow-ups and aggregation leave a final-synthesis reserve.
- Sections named in the question, or requested by the plan, stay in force for child tasks.
- A statement or finding that cites evidence the model was not given is removed or qualified, and the problem is reported. Search misses and failed analysis remain in the incomplete section.
- The JSON report includes the published answer. The optional trace includes the sanitized request and response.

## First live run and targeted corrections

The archived `dev-q1` run at `63506e17e43b7e569a95fe45ac06881a935beef3` completed in 77.18 seconds with 8 provider attempts, 34,780 tokens, 24 corpus operations and estimated cost of $0.232452. Its report, provider trace and terminal output are under `.rlm-runs/dev-q1/`.

- Each initial investigator tried to research the other company. With no document IDs in those requests, the old scheduler ran the queries against the investigator's own filings. The two follow-ups consumed 12 corpus operations. A later follow-up for the correct Goldman Sachs FY2024 filing supplied a ticker and year before the exact ID, which the old resolver rejected. The corrected prompts localize the work, and the host rejects follow-ups naming only companies outside their authorized inventory. It resolves unambiguous labels to exact IDs.
- The archived answer used parent-only interest income and expense to infer a decline from $6.88 billion to $5.74 billion. The FY2024 consolidated statement instead reports $8,056 million for 2024 and $6,351 million for 2023. The FY2024 MD&A reports a 27% increase. It attributes the increase to higher interest income, partly offset by higher interest expense, and specifies the drivers of each. The parent-only note begins mid-sentence, and the filing's volume/rate table spans multiple chunks.
- Local hybrid and cross-encoder replay of the six archived FY2024 Goldman Sachs searches reproduced the logged top six for each query. The consolidated MD&A discussion ranked 6th, 11th and 4th in the fused candidates for the three initial searches, then 3rd, 4th and 2nd after reranking. The previous interleave filled the six-passage window before reaching it. The consolidated statement was outside the 20 candidates on those archived searches. A focused query for the consolidated statements and metric brought that statement to hybrid rank 17 and reranked position 6. With the archived hits and the corrected selection, the MD&A discussion reaches slot 4 of the same six-passage window. No shared retrieval change was needed.
- The trace contains three and seven findings from the two aggregation calls. The old validator rejected all ten because their IDs carried a `chunk:` prefix. Replay with normalized IDs accepted all ten in their original batch scopes. The final response contained cited Markdown followed by JSON with an uncited answer. The old publisher selected the JSON and fell back to intermediate findings. Text-mode replay retains the cited Markdown and drops the suffix. Replaying the old text tests publication mechanics, while the factual result depends on supplying and correctly interpreting the recovered passages in a new run.

The corrections were checked locally with the archived artifacts, cached retrieval models, the canonical corpus and focused offline tests. The model, limits and overall workflow are unchanged. A fresh owner-operated `dev-q1` run is the next step for live validation, followed by different questions to test generalization.

## Owner-operated live gate

Run from the repository root when ready to make paid requests. The first command reruns dev-q1 with the original limits.

Set the model id your account is allowed to call. A typical US inference profile is `us.anthropic.claude-sonnet-4-5-20250929-v1:0`; confirm the id in the Bedrock console.

```bash
export PYTHONPATH=Code/src
export BEDROCK_MODEL_ID="your-sonnet-4.5-model-or-profile-id"
export BEDROCK_REGION="us-east-1"
```

A third-party snapshot of Bedrock regional on-demand prices for Claude Sonnet 4.5, checked 29 Nov 2026, listed **$3.30 per million input tokens** and **$16.50 per million output tokens**. Confirm the price for your model id and region before running. The commands pass those figures so the report can compute a cost. The ceiling prices every configured token at the output rate, which overestimates a normal mix of input and output:

`ceiling_usd = max_tokens / 1000000 * 16.50`

| Gate | Question | Attempts | Partitions | Tokens | Deadline | Corpus ops | Ceiling |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 1 | Bank of America and Goldman Sachs, net interest income, 2023–2024 | 8 | 2 | 40,000 | 240 s | 24 | $0.66 |
| 2 | Pfizer and Johnson & Johnson, patent expiration, FY2024 | 8 | 2 | 40,000 | 240 s | 24 | $0.66 |
| 3 | Visa, Cisco, Intel, and Meta, FY2024 share repurchases | 14 | 4 | 70,000 | 420 s | 48 | $1.16 |

Shared settings: depth 2, one retry, 6 passages per call, 3 queries, aggregation threshold 8, cross-encoder candidate depth 20. Output tokens per call are capped at 2,500. Reports go under `.rlm-runs/`, which is gitignored.

These questions are not in `data/benchmark/questions.csv`. They use different companies, topics, and shapes: a quantitative causal comparison, a qualitative comparison, and a four-company aggregation.

```bash
PYTHONPATH=Code/src python Code/examples/run_rlm_research.py \
  --question-id dev-q1 \
  --question "How did Bank of America and Goldman Sachs describe the change in net interest income between 2023 and 2024, and what causes did each company give?" \
  --report .rlm-runs/dev-q1/report.json \
  --trace .rlm-runs/dev-q1/trace.jsonl \
  --max-depth 2 --max-provider-attempts 8 --max-partitions 2 \
  --max-tokens 40000 --deadline-seconds 240 --max-retries 1 \
  --max-corpus-operations 24 --passages 6 --max-queries 3 \
  --rerank-candidates 20 --max-output-tokens 2500 \
  --input-usd-per-million 3.30 --output-usd-per-million 16.50

PYTHONPATH=Code/src python Code/examples/run_rlm_research.py \
  --question-id dev-q2 \
  --question "How do Pfizer and Johnson & Johnson describe patent expirations or loss of exclusivity in their fiscal 2024 annual reports?" \
  --report .rlm-runs/dev-q2/report.json \
  --trace .rlm-runs/dev-q2/trace.jsonl \
  --max-depth 2 --max-provider-attempts 8 --max-partitions 2 \
  --max-tokens 40000 --deadline-seconds 240 --max-retries 1 \
  --max-corpus-operations 24 --passages 6 --max-queries 3 \
  --rerank-candidates 20 --max-output-tokens 2500 \
  --input-usd-per-million 3.30 --output-usd-per-million 16.50

PYTHONPATH=Code/src python Code/examples/run_rlm_research.py \
  --question-id dev-q3 \
  --question "Across Visa, Cisco, Intel, and Meta, what did each fiscal 2024 filing say about share repurchases, and how do those descriptions differ?" \
  --report .rlm-runs/dev-q3/report.json \
  --trace .rlm-runs/dev-q3/trace.jsonl \
  --max-depth 2 --max-provider-attempts 14 --max-partitions 4 \
  --max-tokens 70000 --deadline-seconds 420 --max-retries 1 \
  --max-corpus-operations 48 --passages 6 --max-queries 3 \
  --rerank-candidates 20 --max-output-tokens 2500 \
  --input-usd-per-million 3.30 --output-usd-per-million 16.50
```

The script loads the canonical corpus and the existing full-v1 index. It exits before any model call if the index is missing or stale. It has no rebuild switch. `--bm25-only` is a downgrade for debugging; do not use it for this gate.

### What to accept

Read the answer and the report. Mocked tests do not satisfy this gate.

- The report file exists and `stopped_reason` is null, or the answer explains a limit that actually tripped.
- Provider attempts, tokens, and corpus operations are within the flags above.
- `approximate_cost_usd` is at or below the ceiling.
- Citations are real `chunk_id` values. Their tickers and years match the question. Opening `source_url` shows the cited passage.
- The answer addresses that question with filing-specific content.
- The coverage note is present, says a retrieval miss is not absence when any filing had no hit, and says the review is not exhaustive.
- Gate 3's trace shows four initial partition calls and a final answer call.
- A follow-up, if the model requests one, appears only after those initial calls and stays inside the named companies.

Reject the gate if the answer is generic, cites the wrong company or year, treats a search miss as historical absence, or claims the filing was exhaustively reviewed.

## Limitations

- The host schedules recursion. This is not an open-ended root agent with a free corpus tool loop.
- Citation checks prove that a delivered chunk was named. They do not prove entailment.
- Python checks structured arithmetic and delivered citations. Correct interpretation of reporting scope, units and table columns still depends on the model. A wrong number stated only in prose can survive.
- Passage, query, and aggregation thresholds bound prompts. They can hide a relevant passage. A filing skipped because the corpus budget ran out is reported as not reached.
- The pre-call token reserve can refuse a call that would have fit the actual, smaller usage. That refusal is `token_limit`, not a larger budget.
- Unrecognized company names are recorded when the planner emits them, not by guessing from arbitrary words.
- Aggregation quality and follow-up quality depend on the model.
- No live answer has been accepted yet.

## Issue #16 status

The first Claude Sonnet 4.5 run completed and failed factual acceptance. The targeted offline corrections are implemented. The owner's follow-up live run remains open.

| Acceptance item | Status |
| --- | --- |
| Architecture documented, and described as RLM-inspired | Done in this file |
| Read-only access to the canonical corpus | Implemented |
| Recursive analysis of subsets | Implemented and covered offline |
| Intermediate findings keep SEC provenance | Implemented and covered offline |
| Aggregation across companies and years | Implemented and covered offline |
| Coverage is inspectable | Implemented |
| Uncertain findings can trigger another look | Implemented and covered offline |
| Depth, tokens, calls, and latency are tracked | Implemented |
| Resource limits are enforced by the host | Implemented and covered offline |
| Final claims point at original passages | Tested offline with cited Markdown and scoped evidence |
| Incomplete coverage is not called exhaustive | Implemented |
| Tests run without paid calls | `Code/tests/test_rlm_research.py` |
| Reproducible Claude demonstration | First dev-q1 run archived. Corrected rerun pending. |
| Ingestion, retrieval, and RAG tests remain | Not modified by this work |
