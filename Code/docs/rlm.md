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
   - SEC Item restrictions named in the question bind every search, including follow-ups. An explicitly requested Item missing from the corpus is recorded as unavailable. Sections selected by the planner are initial search preferences. If a preferred-section search returns no passages, the host can retry across the filing's indexed sections within the same budgets.
   - If the question names nothing and the plan names nothing, the applicable set is the whole corpus. If the plan names only unknown tickers, the scope stays empty and the miss is recorded.
   - There is no global cap on how many sources a question may name.
3. **Partition.** Filings for the same company stay together so years can be compared. Companies are packed round-robin into at most `max_partitions` partitions. Packing never drops a filing. Partition ids, document ids, and order are stored on the report.
4. **Investigate.** Depth-1 calls process their assigned filings. If a partition contains more filings than can each receive a passage, the host visits it in batches within the same depth and interleaves those batches across partitions. Searches run per filing. The RLM corpus view promotes unique exact heading and table-row labels within the filing and requested sections. A matched table row brings its immediate predecessor when the window has room. Other slots retain primary and cross-query-ranked hits. Selected passages are interleaved by filing. The trace records per-query retrieval, exact matches and the selected window.
5. **Reinvestigate.** Distinct material follow-ups run breadth-first through the configured depth. Siblings from different parents are interleaved. Each child sees accepted ancestor findings within its scope as context and cites only current excerpts for new claims. Explicit filing and section limits stay binding. Follow-ups may widen section preferences or request one immediate neighbor of a delivered passage. Earlier excerpts are kept when the corpus-operation limit ends retrieval partway through a task.
6. **Aggregate.** Original findings stay in the report. A single pass batches company groups across partitions. Each group's summary is evaluated separately by its estimated synthesis input size. The host retains originals when a summary omits cited evidence, numeric literals or uncertainty. It also retains originals for groups with no usable compression. Synthesis uses this compact context and carries through checked calculations.
7. **Publish.** Python resolves model aliases and checks citations against the supplied synthesis evidence and assigned scope. It removes uncited or unauthorized substantive material and cleans up empty Markdown. When content is removed, accepted original findings can supplement the surviving synthesis. A cited findings-based answer remains available when synthesis fails. The coverage note distinguishes filings reviewed from filings cited by accepted findings.

Depth counts investigation levels. `max_depth=1` allows depth-1 batches and `max_depth=3` allows two follow-up waves. Planning, aggregation and the final answer spend attempts and tokens independently of depth. A lower depth continues to bind even if other budgets have room.

## Provider contract

Planning returns a small JSON object with the objective, criteria, queries and optional source restrictions. Investigation returns findings, focused follow-ups and uncertainties.

```json
{
  "findings": [{"claim": "...", "evidence_ids": ["E1"], "uncertainty": null}],
  "follow_ups": [{"objective": "...", "queries": ["..."], "document_ids": null, "section_ids": null, "evidence_ids": null, "adjacent": null}],
  "unresolved": []
}
```

An investigation can attach `calculation: {op, operands: [{value, unit, evidence_id}], result, result_unit}` to the finding that depends on it. Intermediate aggregation returns a JSON object with consolidated `findings`. Final synthesis returns directly cited Markdown using markers such as `[chunk:E1]`, which Python expands to public canonical citations. If a legacy JSON response is appended to the Markdown, the publisher keeps the cited Markdown and records the unexpected suffix in diagnostics.

Claude Sonnet 4.5 is called through the Bedrock Converse API. Configuration is `BEDROCK_MODEL_ID` and `BEDROCK_REGION` or `AWS_REGION`. A truncated or unparseable response gets one bounded recovery attempt, within `max_retries` and the provider-attempt cap. A failed call keeps findings already accepted and the run returns an incomplete result. Tests inject a fake transport. Nothing in the test suite sends a paid request.

## Provenance, numbers, and coverage

Each accepted finding stores the canonical chunk fields: company, ticker, fiscal year, document id, section id, chunk id, `char_start`, `char_end`, and the SEC URL. Those fields are copied from the chunk record. The same sentence from two filings stays two pieces of evidence.

For quantitative questions, the prompts require the model to establish the reporting entity, period, scope and units from headings, tables and notes. They prefer directly reported consolidated values when the question concerns the company as a whole. Investigations must use visible cells and their labels, request adjacent context when a relevant row is missing, and leave unsupported values unresolved.

Python assigns aliases such as `E1` in each call's evidence order. The trace lists the exact alias-to-chunk map in `evidence_aliases` events. A follow-up reread resolves aliases from its parent call. Findings, calculations and publication each validate against the evidence for the applicable call. Exact canonical IDs from that evidence can also be resolved during archived replay. A derived finding passes only if each operand appears in its cited passage, addition and subtraction use matching units, the arithmetic matches, and the evidence carries no declared uncertainty. Rejected findings and unsupported restatements of known rejected results are withheld.

Coverage counts are not the same thing as semantic support:

| Record | Meaning |
| --- | --- |
| Assigned | Filings the question resolved to |
| Searched | A retrieval query actually ran |
| Retrieved | The query returned a passage |
| Inspected | A passage was delivered to a completed model call |
| Cited by an accepted finding | An accepted finding cites at least one passage from the filing |
| `not_checked` | Citations exist and were not dropped; entailment was not independently verified |

`verification_status="supported"` is not used. A retrieval miss is reported as a miss, not as proof that a disclosure is absent. The answer always says it is not an exhaustive review. Searching every assigned filing does not change that sentence.

## Resource limits and reports

`ResourceLimits` is enforced by the host before each provider call and corpus operation: `max_depth`, `max_provider_attempts`, `max_partitions`, `max_tokens`, `deadline_seconds`, `max_retries`, `max_corpus_operations`. `passages_per_call`, `max_queries`, and `aggregate_threshold` bound prompt size. They are not caps on how many sources or conclusions a question may have. These configured numbers are not raised to make a call fit.

Before each model call the host reserves a conservative input estimate (about one token per three characters) plus the call's maximum output allowance. Optional follow-ups and aggregation leave attempts and a token allowance for final synthesis and its first retry when enabled. The allowance uses the rendered final prompt estimate, with a 3,000-input-token floor per final attempt. Prior context and lower-priority excerpts can be trimmed to fit an investigation. The request timeout is the smaller of `request_timeout_seconds` and the time left before the deadline. After the call, actual usage replaces the reservation. If the provider reports more tokens than the estimate, the output allowance, or `max_tokens`, the report sets `token_overrun`. The result of that call is kept.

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
- Original findings stay in the report. Optional follow-ups and aggregation leave a final-synthesis reserve.
- Explicit sections stay in force for child tasks.
- A statement or finding that cites evidence the model was not given is removed or qualified, and the problem is reported. Search misses and failed analysis remain in the incomplete section.
- The JSON report includes the published answer. The optional trace includes the sanitized request and response.

## First live run and targeted corrections

The archived `dev-q1` run at `63506e17e43b7e569a95fe45ac06881a935beef3` completed in 77.18 seconds with 8 provider attempts, 34,780 tokens, 24 corpus operations and estimated cost of $0.232452. Its report, provider trace and terminal output are under `.rlm-runs/dev-q1/`.

- Each initial investigator tried to research the other company. With no document IDs in those requests, the old scheduler ran the queries against the investigator's own filings. The two follow-ups consumed 12 corpus operations. A later follow-up for the correct Goldman Sachs FY2024 filing supplied a ticker and year before the exact ID, which the old resolver rejected. The corrected prompts localize the work, and the host rejects follow-ups naming only companies outside their authorized inventory. It resolves unambiguous labels to exact IDs.
- The archived answer used parent-only interest income and expense to infer a decline from $6.88 billion to $5.74 billion. The FY2024 consolidated statement instead reports $8,056 million for 2024 and $6,351 million for 2023. The FY2024 MD&A reports a 27% increase. It attributes the increase to higher interest income, partly offset by higher interest expense, and specifies the drivers of each. The parent-only note begins mid-sentence, and the filing's volume/rate table spans multiple chunks.
- Local hybrid and cross-encoder replay of the six archived FY2024 Goldman Sachs searches reproduced the logged top six for each query. The consolidated MD&A discussion ranked 6th, 11th and 4th in the fused candidates for the three initial searches, then 3rd, 4th and 2nd after reranking. The previous interleave filled the six-passage window before reaching it. The consolidated statement was outside the 20 candidates on those archived searches. A focused query for the consolidated statements and metric brought that statement to hybrid rank 17 and reranked position 6. With the archived hits and the corrected selection, the MD&A discussion reaches slot 4 of the same six-passage window. No shared retrieval change was needed.
- The trace contains three and seven findings from the two aggregation calls. The old validator rejected all ten because their IDs carried a `chunk:` prefix. Replay with normalized IDs accepted all ten in their original batch scopes. The final response contained cited Markdown followed by JSON with an uncited answer. The old publisher selected the JSON and fell back to intermediate findings. Text-mode replay retains the cited Markdown and drops the suffix. Replaying the old text tests publication mechanics, while the factual result depends on supplying and correctly interpreting the recovered passages in a new run.

## Diverse live gate and reliability corrections

The following reports, traces and terminal logs are archived under `.rlm-runs/` at baseline `6f539cd2aa7336d6feeae80426343d01365f66f3`.

| Run | Attempts | Tokens | Corpus operations | Seconds | Estimated cost | Result |
| --- | ---: | ---: | ---: | ---: | ---: | --- |
| `dev-q1-r2` | 8 | 20,242 | 13 | 35.16 | $0.109025 | Passed. The answer cited the reported Bank of America decrease and Goldman Sachs consolidated increase, including the stated drivers. |
| `dev-q2` | 8 | 32,461 | 12 | 76.01 | $0.214371 | Useful qualitative comparison with unsupported Pfizer product dates. |
| `dev-q3` | 14 | 56,906 | 21 | 117.47 | $0.341147 | Failed final-answer acceptance. Synthesis truncated at the output allowance and the attempt cap prevented retry. |

- **Intel scope.** The planner selected Item 7 and Item 8. Intel's investigator asked to search further, but both follow-ups stayed in those sections. The canonical FY2024 text includes an issuer-purchases subsection in the `item_1c` chunk `291a825c3be7c7c3b35376ef`. It states that Intel repurchased no shares under its program in FY2024, last repurchased in Q1 2021, and had $7.2 billion available under a $110.0 billion authorization. The Business section chunk `f2d2493ef3bd7054c60c3580` says Intel prioritized investment and did not expect repurchases until cash flows improved. With cached models and the existing index, the three restricted query replays matched the archived top six. Without that section filter, the issuer-purchases chunk ranked first for the first two archived queries and the capital-allocation chunk ranked first for the third. There is no separate canonical `item_5` for this filing. The indexed subsection provides the direct evidence. No corpus or shared retrieval changes were needed.
- **Pfizer table.** The archived finding cited `8a854899a0f2d7b55c0e94fb`, which begins mid-table and omits the rows for Eliquis, Ibrance, Xeljanz, Vyndaqel, Xtandi and Prevnar. The immediate preceding chunk contains those rows. For example, it lists Ibrance at 2027, 2028 and 2028 across the three regions, while the answer gave a 2027–2033 range. The tightened prompt forbids completing missing rows or supplying unseen dates and directs the investigator to request the neighboring chunk when the detail matters.
- **Visa citation.** The trace delivered the $25.0 billion authorization in `9ff9eb5d3d385b0d915b0bae`. The response cited `9ff9eb5d3d385b0bae`, so the validator rejected the finding. Replaying the same claim with the exact assigned alias `E1` attaches the original chunk. The mistyped ID still fails validation.
- **Synthesis overhead.** Dev-q3 used one planning call, four initial investigations, three follow-ups and five aggregation calls before its truncated final response. One aggregation call had a singleton input. The final prompt still contained 33 findings and 28,577 characters. In a scripted replay using the archived 34 original findings and an unsuitable archived aggregation response, the scheduler used one aggregation batch, retained the 34 diagnostic findings and sent a 3,658-character final prompt with 12 fallback findings. It retained an attempt for recovery after replaying the archived truncation. This checks orchestration and the citation path. Factual acceptance still requires a fresh live response.

### Dev-q3-r2 publication correction

The archived run at `bd85e62b90da8ef90c06c56e9b1ae55d5e50ad48` used 7 calls, 21,672 tokens and 12 corpus operations in 37.81 seconds, at an estimated cost of $0.113784. It investigated all four companies. One aggregation call reduced 12 findings to four company summaries, and final synthesis completed within the output allowance.

The synthesis prompt showed findings with grouped aliases such as `[E1, E2, E3]`, while its instructions requested individual markers such as `[chunk:E1]`. Claude used the grouped format. The publisher removed all six substantive paragraphs for lack of recognized citations and displayed the four summaries. The prompt now uses individual markers consistently. Before validation, the publisher expands grouped aliases into individual markers and uses the final call's exact alias map. The existing delivered-evidence and filing-scope checks still apply.

Offline replay of the archived response retained all six substantive paragraphs with 13 unique canonical citations. Replay validates publication. The archived comparison still overstates a link between Intel's CHIPS Act dividend restrictions and repurchases. Intel discussed those dividend restrictions separately from its cash-flow and investment outlook for repurchases. Meta explicitly described its repurchase program as imposing no specific repurchase obligation. Visa's cited buyback passages describe execution discretion. The final prompt now requires evidence for each company and activity before attributing a restriction, obligation or cause.

## Fresh-q1 reliability review

The archive in `.rlm-runs/fresh-q1/` identifies baseline `3d8d78b105d09d08e2c67bd495894238daebf61d`. The run used 8 provider attempts, 27,502 tokens and 30 corpus operations in 56.11 seconds, at an estimated cost of $0.142712. It had 6 attempts, 42,498 tokens and 18 corpus operations left. Microsoft's proposed cash-flow-statement search and Amazon's proposed reconciliation stopped at the configured depth of 2. The archive has only one proposed child on each active branch, so the one-child rule was a separate scheduler limitation, rather than the reason Microsoft's depth-3 task stopped. The previous follow-up prompts supplied the new objective and excerpts with no accepted findings from the prior investigations.

### Microsoft retrieval replay

The canonical Item 8 chunk `44738a9fdca73123fdbabdd5` contains the FY2024 cash-flow row for additions to property and equipment, including cash outflows of $44,477 million for FY2024 and $28,107 million for FY2023. The preceding chunk `288e639af396c01d60b10d99` supplies the fiscal-year columns and units. The FY2023 filing has the row in `4f3b1804117709b4ed7e033d`. Its immediate predecessor starts mid-header, so confirming all of that filing's column labels can require another adjacent read.

The replay used the archived filters, the existing canonical index and cached retrieval models, with 20 reranker candidates. The twelve initial and depth-2 query/filing pairs reproduced the archived top six. Each cell lists BM25 / dense / fused / reranked rank for that filing's row. A dash means the row was outside the inspected top 50 for that first-stage ranking or outside the 20 reranked candidates.

| Wave | Archived query | FY2023 row | FY2024 row |
| --- | --- | --- | --- |
| Initial | capital expenditures fiscal 2024 2023 | 47 / – / – / – | 45 / – / – / – |
| Initial | additions to property and equipment | 3 / – / 14 / 3 | 4 / – / 17 / 2 |
| Initial | reasons for changes in capital spending | 18 / 41 / 17 / 14 | 18 / – / 34 / – |
| Depth 2 | property and equipment additions fiscal 2024 2023 amount | 3 / – / 39 / – | 5 / – / 40 / – |
| Depth 2 | capital expenditures table fiscal 2024 2023 | 28 / 46 / 39 / – | 31 / 47 / 38 / – |
| Depth 2 | cash flows investing activities property equipment | 1 / 14 / 4 / 2 | 1 / 19 / 6 / 2 |
| Depth 3, skipped live | additions to property and equipment fiscal 2024 2023 | 3 / 50 / 20 / 1 | 4 / – / 41 / – |
| Depth 3, skipped live | cash flows from investing activities property equipment purchases fiscal 2024 2023 | 1 / 26 / 7 / 2 | 1 / 39 / 12 / 18 |
| Depth 3, skipped live | consolidated statements of cash flows investing activities | 3 / 6 / 3 / 10 | 3 / 4 / 2 / 14 |

The old six-passage selection excluded both rows at depths 1 and 2, even though each wave had a query with both rows among its top hits. Consensus across queries favored recurring passages. The old depth-3 selection would have included only FY2023, in slot 2. A separate Item 8 replay of the bare row label ranked both rows first after reranking. The RLM exact heading and row lookup is scoped to the filing and sections, and it uses the existing query operation and passage cap. With the original initial queries and six slots, it recovered both rows in slots 1–2 and their immediate predecessors in slots 3–4. The shared retrievers and index were left intact. Queries with ambiguous or paraphrased labels still depend on normal ranking.

### Aggregation and publication replay

The archived aggregation returned three citation-valid summaries of 86, 57 and 67 words. The old batch-level cap rejected all three because the Amazon summary exceeded 80 words. The corrected pass accepted the Alphabet and Microsoft summaries independently and retained seven originals. In the Amazon group, preserving omitted evidence, exact figures and caveats would have made the replacement longer under the rendered prompt estimate, so it kept the original findings. The decision now follows estimated context size and retained content. A focused regression accepts a grounded summary over 80 words that actually compresses its group, retains an omitted figure, and rejects an unauthorized sibling summary.

The archived final response had uncited comparison rows for all three companies. The old publisher stripped the rows and left their header because other cited prose survived. The corrected replay removed the empty table and heading, kept the cited prose and recovered Amazon and Alphabet's primary figures from accepted original findings. The archived input contained no accepted Microsoft absolute figures to recover. The replay of the prior `dev-q3-r2` response still retains all six substantive paragraphs with their original canonical references. These are publication and scheduling checks. A fresh response is needed to assess whether the model interprets the newly delivered figures and their scope correctly.

## Corpus-wide capacity and proposed live configuration

Full-v1 contains 25 companies and 75 filings, up to three filings per company. With 25 partitions and nine passages per call, a first wave can deliver three excerpts per filing when each search supplies enough hits. A six-passage window gives each of three filings at most two slots when every filing fills its share. Fewer partitions can make the windows thinner still. Batching gives oversized partitions additional first-wave visits, which use model attempts and can split a company's years across calls.

Three queries per filing require 225 search operations for the first wave alone. The library default of 200 cannot finish that shape. With all 25 companies investigated and up to seven aggregation batches at threshold 8, the first pass can need 34 calls before a final retry or any follow-up. The library default of 32 cannot reliably cover that shape. Set the depth and provider, corpus, token and deadline caps together.

Proposed owner-operated full-corpus trial, using the current model and retrieval pipeline:

```text
--max-depth 3 --max-partitions 25 --passages 9 --max-queries 3
--max-provider-attempts 60 --max-corpus-operations 350 --max-tokens 350000
--deadline-seconds 1200 --request-timeout-seconds 60 --max-retries 1
--aggregate-threshold 8 --rerank-candidates 20 --max-output-tokens 4000
```

The proposed envelope leaves 125 corpus operations and 25 provider attempts beyond 225 initial searches and a 35-attempt path that includes one final retry. Extra research, retrieval retries and failed calls draw from that headroom. At the development report's configured output-token rate, pricing every token at that rate gives a $5.775 ceiling. These values are a proposal and leave committed settings unchanged.

An offline capacity check used all 75 canonical filing IDs, three fixture-selected canonical excerpts per filing and a scripted transport. It delivered 225 distinct excerpts in 225 corpus operations and completed 34 calls, including seven aggregation calls and synthesis, with 176,572 simulated usage tokens. This checks that the host can visit every filing in the proposed shape. It does not measure live retrieval quality, actual provider usage, or semantic coverage. A few excerpts per filing can still miss key disclosures. Review the separate search, delivery and accepted-finding counts before judging coverage or increasing the scope.

## Owner-operated live gate

Run from the repository root when ready to make paid requests. The commands use the original development limits and fresh output directories for the owner’s validation.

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
  --report .rlm-runs/dev-q1-r3/report.json \
  --trace .rlm-runs/dev-q1-r3/trace.jsonl \
  --max-depth 2 --max-provider-attempts 8 --max-partitions 2 \
  --max-tokens 40000 --deadline-seconds 240 --max-retries 1 \
  --max-corpus-operations 24 --passages 6 --max-queries 3 \
  --rerank-candidates 20 --max-output-tokens 2500 \
  --input-usd-per-million 3.30 --output-usd-per-million 16.50

PYTHONPATH=Code/src python Code/examples/run_rlm_research.py \
  --question-id dev-q2 \
  --question "How do Pfizer and Johnson & Johnson describe patent expirations or loss of exclusivity in their fiscal 2024 annual reports?" \
  --report .rlm-runs/dev-q2-r2/report.json \
  --trace .rlm-runs/dev-q2-r2/trace.jsonl \
  --max-depth 2 --max-provider-attempts 8 --max-partitions 2 \
  --max-tokens 40000 --deadline-seconds 240 --max-retries 1 \
  --max-corpus-operations 24 --passages 6 --max-queries 3 \
  --rerank-candidates 20 --max-output-tokens 2500 \
  --input-usd-per-million 3.30 --output-usd-per-million 16.50

PYTHONPATH=Code/src python Code/examples/run_rlm_research.py \
  --question-id dev-q3 \
  --question "Across Visa, Cisco, Intel, and Meta, what did each fiscal 2024 filing say about share repurchases, and how do those descriptions differ?" \
  --report .rlm-runs/dev-q3-r3/report.json \
  --trace .rlm-runs/dev-q3-r3/trace.jsonl \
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
- The final synthesis completes and addresses the question concisely with filing-specific content.
- The coverage note is present, says a retrieval miss is not absence when any filing had no hit, and says the review is not exhaustive.
- Gate 2's product dates, if included, match the cited rows, regions and footnotes.
- Gate 3's trace shows four initial partition calls. The answer compares the four filings, including Intel's directly reported inactivity and Visa's authorization when supported by the delivered excerpts.
- A follow-up, if the model requests one, appears only after those initial calls and stays inside the named companies.

Reject the gate if the answer is generic, cites the wrong company or year, treats a search miss as historical absence, or claims the filing was exhaustively reviewed.

## Limitations

- The host schedules recursion. This is not an open-ended root agent with a free corpus tool loop.
- Citation checks prove that a delivered chunk was named. They do not prove entailment.
- Python checks structured arithmetic and delivered citations. Reporting scope, units, table cells and prose facts still depend on the model's reading of the indexed passages.
- Search is limited to canonical indexed sections. An evidence gap can persist after broadening or reading a neighbor.
- Passage, query, and aggregation thresholds bound prompts. They can hide a relevant passage. A filing skipped because the corpus budget ran out is reported as not reached.
- The pre-call estimate can decline work that would have fit by actual usage. A long final prompt or required calls near a cap can still prevent recovery.
- Unrecognized company names are recorded when the planner emits them, not by guessing from arbitrary words.
- Aggregation quality and follow-up quality depend on the model.
- Summary retention protects cited evidence, numeric literals and explicit caveats. It cannot independently detect a dropped qualitative distinction or conflict that shares the same citations. Original findings remain available in the report.
- The latest corrections have been checked offline. Live acceptance on the diverse gate and corpus-wide behavior remain open.

## Issue #16 status

Dev-q1-r2 passed. Dev-q2 and dev-q3 still require live acceptance after the targeted corrections.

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
| Reproducible Claude demonstration | Three baseline live runs archived. Owner validation of the latest corrections is pending. |
| Ingestion, retrieval, and RAG tests remain | Not modified by this work |
