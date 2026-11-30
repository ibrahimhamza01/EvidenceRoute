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
4. **Investigate.** Each partition is a depth-1 sub-model call. Retrieval is scoped to one required filing at a time and the hits are interleaved, so the first query or filing cannot fill the passage window. Every required filing gets an initial evidence slot before any filing gets a second passage. A filing the corpus budget stops before searching is recorded as not reached. The child returns findings and optional follow-ups. A follow-up is another sub-model call at depth + 1. It inherits the parent documents and any explicit section restriction, and may narrow that restriction but cannot widen it. Requests outside that scope are clipped and recorded. A follow-up that repeats the same objective, documents, queries, and sections is not run again.
5. **Aggregate.** Original findings and their chunk provenance stay in the report. When there are more than `aggregate_threshold` findings, the host consolidates them in batches of that size, including a simple cross-company batch when each company contributed one finding. Those calls receive claims, evidence ids, and short excerpts. They do not receive the raw passages again. One provider attempt and a token cushion inside the existing cap are held back for the final synthesis before any optional follow-up or aggregation call. A final call writes the answer.
6. **Reinvestigate.** Follow-ups are a later breadth-first wave. Every partition gets its initial call before any follow-up is started. Duplicate follow-ups are skipped. Follow-ups are skipped when spending them would consume the final-synthesis reserve.
7. **Publish.** The answer cites `[chunk:CHUNK_ID]`. Python keeps citations whose chunk was delivered to a completed model call and whose document was in the resolved scope. A statement whose only citations were not delivered is removed. A statement that mixes a delivered citation with an unavailable one is kept and qualified. A finding that cites an id the model was not given is omitted, or kept only with its delivered evidence and an explicit qualification. The problem is recorded. Valid findings remain when other prose or a calculation fails. Missing source evidence and a failed analysis stay in the incomplete section. A host-written coverage note is always appended.

Depth counts investigation calls. Planning and aggregation spend provider attempts and tokens, not investigation depth. `max_depth` 1 runs the initial partitions and still allows a final synthesis. `max_depth` 2 also allows one follow-up wave.

## Provider contract

Investigation and synthesis share one JSON object:

```json
{
  "findings": [{"claim": "...", "evidence_ids": ["..."], "uncertainty": null}],
  "follow_ups": [{"objective": "...", "queries": ["..."], "document_ids": null, "evidence_ids": null}],
  "unresolved": [],
  "calculations": [],
  "answer": null
}
```

The final call sets `answer` and may include calculations `{op, operands: [{value, unit, evidence_id}], result, result_unit}`. The plan call uses a smaller object: `objective`, `criteria`, `queries`, `tickers`, `fiscal_years`, `document_ids`, `section_ids`.

Claude Sonnet 4.5 is called through the Bedrock Converse API. Configuration is `BEDROCK_MODEL_ID` and `BEDROCK_REGION` or `AWS_REGION`. A truncated or unparseable response gets one bounded recovery attempt, within `max_retries` and the provider-attempt cap. A failed call keeps findings already accepted and the run returns an incomplete result. Tests inject a fake transport. Nothing in the test suite sends a paid request.

## Provenance, numbers, and coverage

Each accepted finding stores the canonical chunk fields: company, ticker, fiscal year, document id, section id, chunk id, `char_start`, `char_end`, and the SEC URL. Those fields are copied from the chunk record. The same sentence from two filings stays two pieces of evidence.

A calculation is published only when the operand numbers occur in the cited chunks, addition and subtraction use one unit, and the arithmetic matches. A failed calculation is omitted and the rest of the answer remains.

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

Before each model call the host reserves a conservative input estimate (about one token per three characters) plus the call's maximum output allowance. If that reservation does not fit in the remaining token budget, the call is not sent. The request timeout is the smaller of `request_timeout_seconds` and the time left before the deadline. After the call, actual usage replaces the reservation. If the provider reports more tokens than the estimate, the output allowance, or `max_tokens`, the report sets `token_overrun` and the answer notes it. The result of that call is kept.

When input and output prices in USD per million tokens are both set, the report includes `approximate_cost_usd`. There is no pricing catalog.

`run_research` returns a `ResearchResponse` with `strategy="rlm"` plus a JSON report. The report records the question id, the published answer, tasks, assigned and inspected sources, filings that could not be reached, evidence ids, findings, attempts, actual tokens, the input estimate, the reserved output allowance, overruns, latency, incomplete coverage, errors, and cost. An optional JSONL trace records each call's sanitized system prompt, user prompt, and response text, plus token estimates. It does not record credentials, authorization headers, or hidden reasoning. If writing the files fails, the in-memory result is still returned and the report's error list says the write failed.

## Files

| File | Role |
| --- | --- |
| `Code/src/evidenceroute/research/rlm/workflow.py` | Plan, investigate, aggregate, publish |
| `Code/src/evidenceroute/research/rlm/scope.py` | Deterministic source resolution |
| `Code/src/evidenceroute/research/rlm/partition.py` | Fair filing partitions |
| `Code/src/evidenceroute/research/rlm/corpus.py` | Read-only corpus view |
| `Code/src/evidenceroute/research/rlm/provider.py` | JSON calls, fake transport, Bedrock |
| `Code/src/evidenceroute/research/rlm/findings.py` | Provenance and arithmetic |
| `Code/src/evidenceroute/research/rlm/limits.py` | Budgets |
| `Code/src/evidenceroute/research/rlm/report.py` | JSON and JSONL output |
| `Code/examples/run_rlm_research.py` | Owner-operated live command |

The corpus view reads `data/filings_manifest.csv`, `data/companies.csv`, and `data/processed/full-v1/`. It does not write them. Live search uses the existing BM25 index, `BAAI/bge-small-en-v1.5` Qdrant index, reciprocal rank fusion, and the BGE cross-encoder. The command refuses to build or rebuild the vector index.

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

The next milestone is one real Claude Sonnet 4.5 answer. Run only the first command below. Do not run dev-q2, dev-q3, or a 25-company question until that answer has been read.

## Owner-operated live gate

Do not run these until you intend to spend money. They have not been run. Run them from the repository root. The exact first live command is dev-q1. Stop after that answer.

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
- Only structured calculations are checked. A wrong number written only in prose can survive.
- Passage, query, and aggregation thresholds bound prompts. They can hide a relevant passage. A filing skipped because the corpus budget ran out is reported as not reached.
- The pre-call token reserve can refuse a call that would have fit the actual, smaller usage. That refusal is `token_limit`, not a larger budget.
- Unrecognized company names are recorded when the planner emits them, not by guessing from arbitrary words.
- Aggregation quality and follow-up quality depend on the model.
- No live answer has been accepted yet.

## Issue #16 status

Not complete. Offline behavior is implemented and tested. The live demonstration has not been run, so the acceptance item that requires a real Claude Sonnet 4.5 result is open.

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
| Final claims point at original passages | Implemented offline; not yet shown on a live answer |
| Incomplete coverage is not called exhaustive | Implemented |
| Tests run without paid calls | `Code/tests/test_rlm_research.py` |
| Reproducible Claude demonstration | First command is dev-q1 above; not executed |
| Ingestion, retrieval, and RAG tests remain | Not modified by this work |
