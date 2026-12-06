# RLM-inspired research (Issue #16)

[Quick start](../README.md) · [Retrieval](retrieval.md) · [Standard RAG](standard-rag.md) · [GitHub issue #16](https://github.com/ibrahimhamza01/EvidenceRoute/issues/16)

RLM is EvidenceRoute's strategy for questions that span many filings, such as "across all 25 companies, how did supply-chain disclosures change from FY2022 to FY2024?" Standard RAG retrieves one top-k set of passages for the whole question. That cannot cover 75 filings. RLM splits the question into per-company research tasks, gives Claude Sonnet 4.5 a small window of passages for each, and combines the local answers into one cited answer. The idea comes from Recursive Language Models (RLM). The model works on a large context through bounded sub-calls instead of reading it all at once.

The model never runs code and never calls tools. Python (the "host") owns the corpus, the budget, retrieval, scheduling and every check on the output. The model only plans, reads passages and writes.

Contents: [Running RLM](#running-rlm) · [Architecture](#architecture) · [Pipeline](#pipeline) · [Budgets](#budgets) · [Outputs](#outputs) · [Results](#results) · [Limitations](#limitations) · [Tests](#tests) · [Development history](#development-history)

## Running RLM

### What you need

| Requirement | Detail |
| --- | --- |
| Python 3.10+ | With `python -m pip install -r Code/requirements.txt` (boto3, qdrant-client, sentence-transformers, pyarrow, pydantic). |
| Processed corpus | `data/processed/full-v1/` (sections and chunks Parquet). Download it from S3 or regenerate it, as in the [quick start](../README.md#s3). |
| Dense index | `data/indexes/full-v1/`, built once from the corpus with `python Code/scripts/rlm.py build-index`. It is not in Git. |
| Model weights | `BAAI/bge-small-en-v1.5` (embeddings) and `BAAI/bge-reranker-base` (reranker, about 1.1 GB). Both download from Hugging Face on first use. |
| AWS credentials | See [AWS credentials](#aws-credentials) below. |
| Bedrock access | Model access to Claude Sonnet 4.5 enabled in the Bedrock console, and IAM permission `bedrock:InvokeModel` on the inference profile `us.anthropic.claude-sonnet-4-5-20250929-v1:0` and its underlying model. The `us.` profile can route to us-east-1, us-east-2 and us-west-2, so allow the model ARN in all three. |

### Environment variables

`Code/scripts/rlm.py` sets all of these with the defaults below. Export a variable only to change it.

| Variable | Default | Meaning |
| --- | --- | --- |
| `BEDROCK_MODEL_ID` | `us.anthropic.claude-sonnet-4-5-20250929-v1:0` | Bedrock model or inference profile. Required by the Python CLI when not using the script. |
| `BEDROCK_REGION` | `AWS_REGION`, else `us-east-1` | Region for Bedrock calls. The CLI falls back to `AWS_REGION`, then `AWS_DEFAULT_REGION`, then the AWS profile region. |
| `AWS_REGION`, `AWS_DEFAULT_REGION` | `BEDROCK_REGION` | Used by boto3. |
| `PYTHONPATH` | `Code/src` | Set by the script. |
| `RLM_CONCURRENCY` | `4` | Investigation calls in flight at once. |
| `RLM_INPUT_USD_PER_MILLION`, `RLM_OUTPUT_USD_PER_MILLION` | `3.3`, `16.5` | Prices used only for the cost estimate in the report. Update them if the Bedrock price changes. |
| `RLM_OVERWRITE` | `0` | Set to `1` to reuse a run ID that already has a report. |
| `HF_TOKEN` | unset | Optional. Removes the "unauthenticated requests to the HF Hub" warning and raises download limits. |

Extra flags for the CLI go after the question, for example `python Code/scripts/rlm.py run standard q1 "..." --no-verify`.

### AWS credentials

boto3 looks for credentials in this order and uses the first it finds. Use one of these.

**1. Temporary keys (AWS access portal, SSO, or a lab or class account).** Copy the three values from the portal's "Access keys" or "Command line access" page and export them in the terminal you run from:

```bash
export AWS_ACCESS_KEY_ID=ASIA...
export AWS_SECRET_ACCESS_KEY=...
export AWS_SESSION_TOKEN=...
```

Keys that start with `ASIA` are temporary and always need `AWS_SESSION_TOKEN`. They expire, often after 1 to 12 hours. When they do, runs fail with `aws_authentication`, and you need to copy fresh values. Exports last only for that terminal, so a new terminal or tmux window needs them again.

**2. Long-lived IAM user keys.** Keys that start with `AKIA` need only `AWS_ACCESS_KEY_ID` and `AWS_SECRET_ACCESS_KEY`. Store them once with `aws configure` instead of exporting them each time. If you do export them, unset any old `AWS_SESSION_TOKEN`, because a leftover token makes valid keys fail.

**3. A named profile.** After `aws configure --profile evidenceroute` or `aws configure sso`, run `export AWS_PROFILE=evidenceroute` (for SSO, run `aws sso login --profile evidenceroute` first).

**4. An EC2 instance role.** On an EC2 instance with an IAM role attached, set nothing. Exported keys override the role, so unset them if you want the role used.

`python Code/scripts/rlm.py check` prints which source was used (`env`, `shared-credentials-file`, `sso`, `iam-role`) and the identity behind it, and says when keys are rejected or expired.

Never put keys in code, in `.env` files inside the repository, in commit messages or in shared notebooks. If a key is ever committed, deactivate it in IAM immediately.

### Steps

Run everything from the repository root.

```bash
# 1. Check the setup. Makes no paid calls. Every line should say ok or current.
python Code/scripts/rlm.py check

# 2. Build the dense index once (no paid calls; 5-20 minutes on CPU). Re-run after the corpus changes.
python Code/scripts/rlm.py build-index

# 3. Run a question. This makes paid Bedrock calls.
python Code/scripts/rlm.py run standard q058 "Which company has the largest workforce among the fiscal 2024 filers?"

# 4. Print the headline numbers of one or more runs.
python Code/scripts/rlm.py summary q058
```

A run prints one progress line per model call, then a summary block and the answer. Everything is saved under `.rlm-runs/RUN_ID/`: `report.json`, `trace.jsonl` and `console.txt`. Read long answers with `less .rlm-runs/RUN_ID/console.txt`. The script refuses to overwrite an existing report unless `RLM_OVERWRITE=1` is set.

### Choosing a preset

The preset sets the budget ceilings. A run stops when it has finished, so a ceiling is not what a run costs. The prices are from real runs on this code (Claude Sonnet 4.5 at $3.30 / $16.50 per million input / output tokens).

| Preset | Model calls / tokens / corpus operations | Use for | Measured example |
| --- | --- | --- | --- |
| `standard` | 40 / 200,000 / 150 | A few named companies, or one figure across all companies (ranking, threshold) | q058 workforce ranking: $0.59, 82 s |
| `corpus` | 60 / 350,000 / 350 | One topic across all 25 companies and up to 75 filings | Supply chain FY2022–2024: $1.65, 271 s |
| `large` | 110 / 700,000 / 600 | Several metrics across all companies | Capital allocation, 5 metrics: $2.14, about 260 s |

All presets share depth 3, 9 passages per call, 3 queries, aggregation batches of 8, 8,000 output tokens per call, a 150 s request timeout, a 1,200 s deadline and one retry. The worst-case cost if every token were billed as output is printed at the start of each run ($3.30 for `standard`, $5.78 for `corpus`, $11.55 for `large`).

### Running without the script

The script only fills in defaults. The equivalent direct command is:

```bash
export PYTHONPATH=Code/src AWS_REGION=us-east-1 BEDROCK_REGION=us-east-1 \
       BEDROCK_MODEL_ID=us.anthropic.claude-sonnet-4-5-20250929-v1:0
python Code/examples/run_rlm_research.py \
  --question-id q058 --question "Which company has the largest workforce among the fiscal 2024 filers?" \
  --report .rlm-runs/q058/report.json --trace .rlm-runs/q058/trace.jsonl \
  --max-depth 3 --max-partitions 25 --max-provider-attempts 40 --max-corpus-operations 150 \
  --max-tokens 200000 --deadline-seconds 1200 --max-retries 1 \
  --passages 9 --max-queries 3 --aggregate-threshold 8 --max-output-tokens 8000 \
  --request-timeout-seconds 150 --concurrency 4 \
  --input-usd-per-million 3.3 --output-usd-per-million 16.5
```

The seven budget flags (`--max-depth`, `--max-provider-attempts`, `--max-partitions`, `--max-tokens`, `--deadline-seconds`, `--max-retries`, `--max-corpus-operations`) are required, so a paid run never starts on a silent default. Other flags: `--no-verify` skips the claim check, `--no-overlap` turns off overlapped retrieval, `--no-rerank` and `--bm25-only` change retrieval, `--index-path` points to another index, and `--model` / `--region` override the environment. The CLI refuses to build or rebuild the index.

### Troubleshooting

| Symptom | Cause and fix |
| --- | --- |
| `argparse` usage error listing the required flags | The budget flags did not reach the CLI. Use the script, or check that your flag variables are set and not quoted as one string. |
| `Index directory does not exist` or `does not match the canonical corpus` | Run `python Code/scripts/rlm.py build-index`. |
| `Set BEDROCK_MODEL_ID` | Export it, or use the script. |
| `aws_authentication` in the report errors | Credentials are missing, expired, mixed (an old `AWS_SESSION_TOKEN` left over with new keys), or the identity lacks `bedrock:InvokeModel` or model access. Run `python Code/scripts/rlm.py check`: it says whether the keys work. If they do, the problem is IAM permissions or Bedrock model access. |
| `aws_configuration` in the report errors | Bedrock rejected the model ID or region. Check `BEDROCK_MODEL_ID` and `BEDROCK_REGION`. |
| `ThrottlingException` | The account's Bedrock quota is low. Lower `RLM_CONCURRENCY` to 2 or 1. |
| `UserWarning: Local mode is not recommended ...` | Harmless. The local Qdrant index has 24,766 points and is fast enough. |
| You cannot scroll back in tmux | Use `less .rlm-runs/RUN_ID/console.txt`, or press `Ctrl-b [` to scroll and `q` to leave. |

## Architecture

```
                 question
                    │
            ┌───────▼────────┐   catalog: companies, fiscal years, SEC Items, document IDs
            │  1. Plan       │── 1 model call ──► objective, queries, companies, years, sections, answer type
            └───────┬────────┘
            ┌───────▼────────┐
            │  Scope         │   host resolves the plan against the manifest (or abstains)
            └───────┬────────┘
            ┌───────▼────────┐
            │  Partition     │   one task per company, all its fiscal years together
            └───────┬────────┘
   ┌────────────────▼─────────────────┐
   │  2. Investigate (waves)          │   per task: hybrid search + rerank → passages E1..En
   │     depth 1: every company       │── model call ──► cited findings, gaps, follow-ups
   │     depth 2-3: follow-ups        │   follow-ups become the next wave
   └────────────────┬─────────────────┘   (4 calls in parallel, retrieval overlapped)
            ┌───────▼────────┐
            │  Year-over-year│   host compares "new"/"unchanged" claims with the earlier filing (no tokens)
            └───────┬────────┘
            ┌───────▼────────┐
            │  3. Aggregate  │── 1 call per batch of 8 companies, only when the packet is too big
            └───────┬────────┘
            ┌───────▼────────┐
            │  4. Synthesize │── 1 call ──► Markdown answer citing passages
            └───────┬────────┘
            ┌───────▼────────┐
            │  5. Publish    │   host: resolve citations, drop uncited text, fix counts, ranking table
            └───────┬────────┘
            ┌───────▼────────┐
            │  6. Claim check│── up to 8 parallel calls ──► supported / partial / unsupported per sentence
            └───────┬────────┘
                    ▼
     answer + coverage note, report.json, trace.jsonl
```

### Components

All RLM code is in `Code/src/evidenceroute/research/rlm/`. It reuses the corpus loader and retrievers from `evidenceroute.retrieval` and the shared `ResearchResponse` schema from `evidenceroute.schemas`.

| Module | Responsibility |
| --- | --- |
| `workflow.py` | `run_research()`, the entry point. Runs the stages above, schedules tasks and waves, manages concurrency, runs publication and builds the report. |
| `corpus.py` | `CorpusView`: read-only access to the 75 filings, 416 sections and 24,766 chunks. It offers filing metadata, scoped search, chunk lookup and neighbouring chunks, and counts every corpus operation. |
| `scope.py` | Turns the plan into canonical filings. It matches company names against the registry, applies explicit company, year and Item restrictions from the question, and flags anything outside the corpus. |
| `partition.py` | Groups filings into deterministic per-company tasks, so one task can compare a company's years. |
| `prompts.py` | The system prompts for the plan, investigation, aggregation, final answer, retry and claim-check calls. |
| `provider.py` | `JsonClient` (JSON and text completions with retries, backoff and truncation handling), `BedrockConverseTransport` (Bedrock Converse API) and `ScriptedTransport` (recorded replies for tests and replay). |
| `limits.py` | `ResourceLimits` (the caps) and `Budget`, which admits each call only if its estimated tokens fit, holds reservations for later stages and is thread-safe. |
| `findings.py` | The finding format, citation aliases (`E1` maps to a chunk ID), provenance records and checked arithmetic. |
| `novelty.py` | Year-over-year wording checks (duplicate, modified or new). |
| `values.py` | Host validation and ordering of reported figures for ranking and threshold questions. |
| `verify.py` | Splits the published answer into sentence units, matches numbers and builds the claim-check calls. |
| `sentences.py` | Sentence splitting that respects citation markers, abbreviations and numbers. |
| `report.py` | Writes `report.json` and `trace.jsonl`. |
| `replay.py` | Re-runs synthesis from a saved run, offline from recorded replies or live. |

| Entry point | Purpose |
| --- | --- |
| `Code/scripts/rlm.py` | Setup check, index build, preset runs and summaries. Use this. |
| `Code/examples/run_rlm_research.py` | The CLI that the script calls. It builds the retriever and transport and prints progress and the answer. |
| `Code/examples/summarize_rlm_runs.py` | Headline numbers from saved reports. |
| `Code/examples/novelty_audit.py` | Lists each year-over-year check next to the published wording and flags contradictions. |
| `Code/examples/replay_rlm_synthesis.py` | Rebuilds the answer of a saved run without new retrieval. |

## Pipeline

### 1. Plan and scope

One model call receives the question and a catalog: company names, fiscal years, SEC Items and exact document IDs. It returns an objective, criteria, up to `--max-queries` search queries, and the companies, fiscal years and sections the question needs. For "which company has the most X" or "which are above X" questions it also returns `answer_type` (`ranking` or `threshold`) and the metric.

The host resolves this against the manifest. Companies, years and Items named in the question are binding.

**Company names.** A company is named when the question contains its ticker (case-sensitive) or one of its registry aliases: the registry name without suffixes such as Inc., Corp. or & Co., and its first word when that word is distinctive (not in `_BLOCKED_TOKENS`). An alias matches when one or more consecutive whole words of the question spell it, with or without its spaces, so "JPMorganChase", "JPMorgan Chase" and "J.P. Morgan Chase" all resolve to JPM, and "ExxonMobil" resolves to Exxon Mobil. Matching is on word boundaries only: "meta" is not found in "metadata", nor "intel" in "intelligence". The planner's section choices are only search preferences. If every requested company or year is outside the corpus (for example fiscal 2025), the run answers "Insufficient evidence" after this one call. If only part is outside, the answer opens with an "Outside the corpus" line and covers the rest.

### 2. Investigate

Each company becomes one task covering all its fiscal years in scope. Every company is investigated once (depth 1) before any follow-up runs.

**Retrieval.** For each filing, the host runs the planned queries through hybrid retrieval: BM25 plus dense `bge-small-en-v1.5` embeddings in a local Qdrant index, fused with Reciprocal Rank Fusion and reranked by `bge-reranker-base` over 20 candidates. All planned queries run when filings × queries fits in 65% of the corpus-operation budget. Otherwise fewer queries run, and `report["query_plan"]` records how many. Passages are interleaved across the task's filings and labelled `E1`, `E2`, and so on. Small runs (six filings or fewer) also search each filing without the preferred-section filter, so a disclosure in an unexpected Item is still found.

**First-pass sizing.** Before the first wave, the host estimates the cost of one investigation call. If all depth-1 calls would not fit next to the final answer's reservation, it reduces passages per call (down to 3) so that every company is still investigated. `report["first_pass"]` records the decision.

**The call.** The model answers the original question for its assigned filings only. It returns JSON with:
- `findings`: claims, each citing `evidence_ids`, with optional `uncertainty`, `calculation` and `value`;
- `unresolved`: gaps it could not close;
- `follow_ups`: targeted searches or neighbouring chunks that could close a gap.

The host checks every citation, re-checks any arithmetic against the cited numbers, and drops what it cannot verify.

**Follow-ups.** Follow-ups run breadth first, as the next wave, up to depth 3. A follow-up call sees its parent's findings and new passages. It can add findings or replace one with a complete correction. A follow-up that would only repeat the same evidence path is not scheduled. Broad runs allow one prioritized follow-up per company. Tasks that fail with a timeout or throttling error retry with a smaller output, and a failed depth-1 task is re-queued ahead of the follow-ups.

**Concurrency.** With `--concurrency 4`, up to four model calls run at once. One retrieval thread prepares the next tasks while earlier tasks wait on the model. Results are applied in task order, so a run gives the same report as a serial run whenever the budget is not the limit. If the overlapped path fails, the rest of the wave runs sequentially and `timing.overlap_fallbacks` counts it.

### Year-over-year check

Claims such as "Meta added generative AI risk language in FY2024" are easy for a model to get wrong. The model sees only excerpts and cannot know the earlier filing already had the sentence. After investigation, the host checks every finding that claims something is new, added, removed, expanded, unchanged or identical, and cites one fiscal year. It finds the cited sentence closest to the claim and searches the same company's previous filing in scope lexically. This uses a reserved share of corpus operations and no tokens.

| Outcome | Rule | Effect |
| --- | --- | --- |
| duplicate | Exact match or token Jaccard ≥ 0.9, with no added content words | A "new" claim is withheld from synthesis and replaced by "Similar language appears in FY{y}". |
| modified | Jaccard 0.5–0.9, or ≥ 0.9 with added words or a quoted phrase found only in the later filing | The claim stays. The earlier wording is added as evidence so synthesis can describe the change. |
| new | Jaccard < 0.5 | The claim stays unchanged. |

Claims of unchanged wording are checked the other way round: "identical" needs the same text, while "substantially similar" accepts a close edit. Negated claims ("did not introduce new risks") count as unchanged claims. `report["novelty_checks"]` lists every check. A lexical search can miss a heavy rewrite, so `new` does not prove novelty.

### 3. Aggregate

When the cited findings fit the synthesis packet, they go straight to the final call. Otherwise companies are condensed in batches of `--aggregate-threshold` (8). Each batch returns one cited bullet per company, and the report keeps the originals.

### 4. Synthesize

One call writes the Markdown answer from the packet. Each claim in the packet is labelled with its company, fiscal year and SEC Item, and original passages are included for checking. The prompt requires:
- a cited lead that directly answers the question;
- one comparison organized around the question, with no recap;
- each company in only one category, and a category count only when every member is named;
- no claim that a filing lacks a disclosure, only that the reviewed excerpts did not show it.

If the reply hits its output limit, one reserved retry asks for a cited lead and a compact table. If no usable answer survives, the run publishes a short fallback of local conclusions and marks coverage partial.

### 5. Publish

The host processes the answer in this order:

1. Resolve `E` aliases to canonical chunk IDs and drop any unit that cites a chunk outside the delivered evidence.
2. Remove sentences that state a fact (a number, an agreement or an acquisition) without a citation. A plain topic sentence is kept when the next sentence is cited. An uncited sentence is also kept when the next citation in its paragraph covers it: every cited chunk is from the delivered evidence; all of them, and any citations earlier in the paragraph, are from one company; the paragraph names that company at or before the sentence; and the sentence names no other company and is not about a group ("companies", "filers", …). This matches the synthesis prompt, which asks for evidence markers at the end of each paragraph. `report["sentence_cleanup"]["kept_by_paragraph_citation"]` counts these sentences, and the claim check judges each against the citation that covers it.
3. Remove sentences that repeat an earlier sentence (90% word containment and Jaccard ≥ 0.5).
4. Correct "all N companies/filings" when N disagrees with the scope.
5. Correct "Four companies ..." group counts in the first two sentences of a paragraph. When the count's own sentence lists the companies (it cites or names them), only that sentence counts, and the number is corrected only when the companies it names and the companies it cites are the same set. A count sentence that cites companies without naming them, or names a different set than it cites, is left uncorrected. A topic sentence that neither names nor cites companies ("Four companies changed wording.") is checked against the companies cited in the rest of its paragraph. Corrections are in `report["count_fixes"]`.
6. For ranking and threshold questions, insert the host table after the lead paragraph (see below).
7. Rewrite filing-level absence wording ("does not disclose", "contains no") to "did not show, in the reviewed excerpts".
8. Run the claim check.
9. Append the coverage note.

**Host ranking table.** For ranking and threshold questions, a finding can carry a `value` with a number, unit, period and a quote. The host accepts the value only if the quote appears in the cited chunk and the number and scale agree with the quote. The host then sorts the accepted values, one row per company using the latest period, and inserts the table. Companies without an accepted value are listed as missing. The model is told the table is authoritative and must not write its own. `report["ranking"]` records accepted and dropped values with the reasons.

### 6. Claim check

The published answer is split into sentence units (a table row is one unit; the host table is exempt). For each unit:

- **Number check.** The host looks for every number in the unit in the chunks the unit cites. Years, Item labels and checked arithmetic operands are exempt.
- **Support check.** Units are packed into up to 8 parallel calls of about 7,000 input tokens each, riskiest first (numbers, totals, novelty and absence wording). Each call sends the 700-character window of each cited chunk that best matches the sentence. The model returns `supported`, `partial` or `unsupported` for each unit.

Only an explicit `unsupported` verdict removes a sentence. A `partial` verdict, or `supported` with a number not found, counts as partial and leaves the sentence unchanged: the answer text carries no tag. Units that no call covered are counted as `unchecked` and kept. The counts and each unit's verdict and reason are in `report["verification"]`, and the coverage note gives the counts. Answers saved before this change carry a "(partially supported)" tag after partial sentences; `verification/extract.py` masks it when reading them. This is a model judgement over excerpts, not a proof.

### Coverage note and status fields

Every answer ends with a coverage note. It states the scope (companies, filings, fiscal years), how many filings were reviewed and cited, how many chunks were sampled out of how many eligible, the claim-check counts, and how many optional follow-ups were not run.

| Field | Values | Meaning |
| --- | --- | --- |
| `coverage_status` | `complete`, `partial` | `partial` only when an assigned filing was not analyzed, part of the scope is outside the corpus, a depth-1 task never completed, synthesis fell back or was recovered, or a company with findings has no citation in the answer. `coverage_reasons` lists why. Skipped optional follow-ups do not make a run partial. |
| `verification_status` | `supported`, `partial`, `not_checked`, `unsupported` | The shared schema field. `supported` needs every remaining unit checked and supported, which is rare, so `partial` is the normal value for a good answer. |
| `stopped_reason` | `null`, `synthesis_reserved`, `corpus_operation_limit`, `deadline`, `token_limit`, … | Why research stopped admitting new work. `synthesis_reserved` means optional work stopped to protect the final answer, not that the answer failed. |

## Budgets

`ResourceLimits` (in `limits.py`) holds the caps. The host enforces them, and nothing the model returns can raise them.

| Flag | Field | Meaning |
| --- | --- | --- |
| `--max-depth` | `max_depth` | Deepest follow-up level (depth 1 is the first pass). |
| `--max-provider-attempts` | `max_provider_attempts` | Total model calls, retries included. |
| `--max-partitions` | `max_partitions` | Maximum number of research groups. With 25, each company is its own group. |
| `--max-tokens` | `max_tokens` | Total input plus output tokens. |
| `--max-corpus-operations` | `max_corpus_operations` | Searches and chunk reads. |
| `--deadline-seconds` | `deadline_seconds` | Wall-clock limit for the run. |
| `--max-retries` | `max_retries` | Retries per call for retryable errors (backoff 2 s, then 6 s). |
| `--max-output-tokens` | `max_output_tokens` | Output ceiling per call. |
| `--passages` | `passages_per_call` | Passages in one investigation call. |
| `--max-queries` | `max_queries` | Planned search queries per filing. |
| `--aggregate-threshold` | `aggregate_threshold` | Companies per aggregation batch. |
| `--request-timeout-seconds` | `request_timeout_seconds` | Timeout per Bedrock request. |

`Budget` admits a call only when its estimated input and its output ceiling fit in what is left, after holding back reservations for the stages that must still run: the final answer, its retry, aggregation and one claim-check call. Time is reserved the same way, using the output speed observed in the run. Optional work (follow-ups) is refused first, so a tight budget gives a shorter answer, not a missing one. Provider-reported usage replaces each estimate after the call. With concurrency, calls in flight hold their reservation until their usage is recorded, so the budget is never double-spent.

## Outputs

`report.json` has everything needed to audit a run. The most useful keys:

| Key | Content |
| --- | --- |
| `answer`, `citation_ids` | The published answer and its chunk IDs. |
| `coverage_status`, `coverage_reasons`, `verification_status`, `coverage` | Status fields and coverage details. |
| `scope`, `partitions`, `query_plan`, `first_pass` | What was assigned and how the budget was split. |
| `tasks`, `findings`, `local_answers` | Every investigation task, finding and local answer, with citations. |
| `novelty_checks`, `ranking`, `verification` | Year-over-year checks, host table data and claim-check results. |
| `sentence_cleanup`, `count_fixes` | What publication removed or corrected. |
| `provider_attempts`, `input_tokens`, `output_tokens`, `total_tokens`, `approximate_cost_usd`, `corpus_operations`, `latency_seconds`, `timing` | Usage, cost and timing. |
| `incomplete`, `errors` | Stop reason, skipped tasks and provider errors. |

`trace.jsonl` has one event per line: the scope, every model request (prompts with credentials stripped) and the provider's raw reply. `replay_rlm_synthesis.py` and the tests use it to reproduce a run without new model calls.

## Results

All numbers come from live runs with Claude Sonnet 4.5 on Bedrock, hybrid retrieval with the cross-encoder, and $3.30 / $16.50 per million input / output tokens.

### Same question, from the first version to the final one

The supply-chain question over all 25 companies and 75 filings (FY2022–2024), under the same 60-call and 350,000-token ceilings:

| Version | Time | Tokens | Cost | Answer |
| --- | ---: | ---: | ---: | --- |
| First implementation (old branch, `1cc978f4`) | 855 s | 291,401 | $1.78 | Unusable: synthesis failed and the answer was a 14,227-word dump of local findings. |
| Rewrite, first full run (`corpus-q1`) | 725 s | 299,397 | $1.65 | 24 of 25 companies; JPMorgan dropped by the table retry. |
| Timeout requeue and absence rewrite (`corpus-q1-r3`) | 677 s | 296,150 | $1.61 | 25 of 25 companies; claims not checked. |
| Parallel model calls and first claim check (`corpus-q1-r4`) | 422 s | 301,243 | $1.65 | 2 claims supported, 14 unchecked; coverage partial. |
| **Final: overlapped retrieval, sentence-level claim check (`corpus-q1-r5`)** | **271 s** | 307,737 | **$1.65** | **75 of 75 filings, coverage complete; claim check 39 supported, 8 partial, 5 removed, 0 unchecked.** |

From the first version to the final one, **run time fell by 68%** (855 s to 271 s) and **cost fell by 7%**. Token use stayed about the same, because a broad run spends the budget it is given. The extra value is in what those tokens buy. The final version produces a complete, checked answer where the first produced none. The speed-up comes from parallel model calls and from overlapping retrieval with them. In `corpus-q1-r5` the model calls added up to 437 s, but the investigation stage took 169 s of wall time.

**A year-over-year question.** The old branch's full-corpus novelty experiment used about 1.12 million tokens and left all 25 novelty conclusions unresolved. The final version answered the AI-risk novelty question (`ai-novelty-r3`) over all 25 companies with 215,329 tokens (**81% fewer**), $1.03 and 167 s, with coverage complete and 71 host novelty checks.

**A ranking question.** q058 ("largest workforce among fiscal 2024 filers"). The first run answered Amazon ($0.57, 106 s) because the budget refused the Walmart and Exxon tasks. The final version answers Walmart, about 2.1 million, correctly in every one of three runs, with a host-checked ranking table ($0.59, 82 s; claim check 34 supported, 0 unchecked).

### Cost compared with reading the full filings

The simplest alternative to RLM is to give the model every filing in scope. The corpus has 38,940,707 characters in 24,766 chunks, about 9.7 million tokens at 4 characters per token. The FY2022 and FY2024 filings alone are 25,973,478 characters, about 6.5 million tokens. That is far more than one 200,000-token context, so reading the full filings would take at least 32 to 49 separate calls, and their answers would still have to be combined.

| Question | Full filings, input only | RLM, whole run | Saving |
| --- | --- | --- | --- |
| Supply chain, 75 filings (`corpus-q1-r5`) | 9.7M tokens, $32.13 | 307,737 tokens, $1.65 | 96.8% fewer tokens, 94.9% cheaper |
| AI-risk novelty, 75 filings (`ai-novelty-r3`) | 9.7M tokens, $32.13 | 215,329 tokens, $1.03 | 97.8% fewer tokens, 96.8% cheaper |
| Capital allocation, 50 filings (`val-q10-capital-big`) | 6.5M tokens, $21.43 | 450,125 tokens, $2.14 | 93.1% fewer tokens, 90.0% cheaper |

The full-filing figures count input only, at $3.30 per million tokens. They leave out output tokens and the calls needed to combine the partial answers, so they understate that approach. The RLM figures include every call: planning, investigation, follow-ups, aggregation, synthesis and the claim check. The token counts for the full filings are estimates (characters ÷ 4). The RLM counts are the usage Bedrock reported.

The saving comes from sampling. RLM reads about 2–3% of the eligible chunks (432 of 16,517 in the capital-allocation run), so it can miss facts a full read would find. See [Limitations](#limitations).

### Validation round on the final code

The code was frozen, then tested on benchmark and new questions:

| Question | Cost / time | Result |
| --- | --- | --- |
| q058 largest workforce (`standard`) | $0.59 / 82 s | Pass: Walmart, about 2.1 million; consistent over 3 runs. |
| Workforce above 300,000 (threshold) | — | Pass: all 6 companies correct, Microsoft correctly excluded. |
| q064 fiscal 2025 revenue | $0.01 / 4 s | Pass: "Insufficient evidence" after one call; FY2025 is outside the corpus. |
| Supply chain FY2022–2024 (`corpus`) | $1.65 / 271 s | Pass: 75 of 75 filings, coverage complete. |
| AI-risk novelty over 3 years | $1.03 / 167 s | Pass: all 25 companies, FY2023 and FY2024 introductions separated. |
| q056 Item 1C cybersecurity | $0.37 / 68 s | Pass: 15 companies (12 full disclosures, 3 cross-references); Apple's "Not applicable" excluded; filings without Item 1C reported as not analyzed. |
| Third-party cyber risk FY2023→FY2024 | — | Pass with a limit: category counts correct; AMD's claim removed by the claim check, so coverage was correctly partial. |
| q055 NIST Cybersecurity Framework | — | Partial: all 10 expected companies found, plus one false positive (Pfizer mentions "NIST industry standards", not the Framework). |
| q063 oil and gas acquisitions | — | Partial: Exxon–Pioneer and ConocoPhillips–Marathon found; Chevron–Hess (pending) missed. |
| Capital allocation, 5 metrics (`corpus`) | — | Weak: stopped on budget, Cisco missing, many numbers unmatched. |
| Same question (`large`) | $2.14 / about 260 s | Partial: all 50 filings covered and most figures correct, but large one-off deals (Activision, Splunk, Hess) missed and 24 claims unchecked. |

## Limitations

- **Coverage is sampled.** A corpus-wide run reads a few hundred of about 16,000–25,000 eligible chunks (432 of 16,517 in the capital-allocation run). The coverage note says so on every answer. A fact that retrieval never surfaces is missed. This is how Chevron–Hess and Microsoft–Activision were missed.
- **A search miss is not evidence of absence.** Answers say "the reviewed excerpts did not show" rather than "the filing does not disclose". The year-over-year check is lexical, so `new` does not prove novelty.
- **The claim check is a model judgement over excerpts.** It can be wrong in both directions, and it does not see text outside the cited windows. Exact figures from cash-flow tables are often only "partially supported". A false `unsupported` verdict removes the whole sentence, including any correct clause in it. In the dev q010 run, "Approximately 95% of Costco's employees are employed in membership warehouses…, while approximately 5% are represented by unions" was removed although the cited excerpt states both. That sentence was the answer to the second half of the question.
- **Numbers taken from the question make units partial.** The number check looks for every number in the cited chunks, including numbers that restate the question rather than report a filing figure, such as a threshold ("fewer than 30,000 employees" in dev q059) or a derived share ("approximately 66%"). Such a unit is counted as partial even when the model judged it supported. This affects `report["verification"]` counts and `verification_status` only, not the answer text.
- **The planner can narrow an ambiguous question.** For "where do most of those employees work?" (dev q010) the planner searched for a geographic breakdown, and the answer led with countries rather than the type of workplace. Nothing on the host checks the planner's reading of the question.
- **Short common-word aliases can match by accident.** "visa" and "meta" are aliases, so "the visa process" or "a meta-analysis" names Visa or Meta. A ticker is matched case-sensitively, so a question quoting the registry name "BANK OF AMERICA CORP /DE/" also names Deere (DE).
- **A corpus-wide run can stop on its operation limit with optional follow-ups unrun.** In dev q062 (75 filings) the run used 318 of 350 corpus operations, and 5 depth-3 follow-ups were skipped. Several follow-ups asked for sections that are not indexed (Item 2, Exhibit 21). The limit was not why NVIDIA's Israel headcount was missing: research had found it, and the publish step removed it because its citation was at the end of the paragraph. The paragraph-citation rule in publish step 2 now keeps such sentences.
- **Precision depends on the model's reading.** The model judges whether a term matches. Pfizer's "NIST industry standards" was accepted as the NIST Cybersecurity Framework.
- **Broad numeric questions need the `large` budget.** Multi-metric questions across all companies exceed the `corpus` budget.
- **The figures above are from single runs.** The model is not deterministic, so results vary slightly from run to run.

## Tests

The RLM tests make no paid calls. They use `ScriptedTransport` with recorded or hand-written replies.

```bash
PYTHONPATH=Code/src python -m pytest Code/tests/test_rlm_research.py -q   # 149 RLM tests
PYTHONPATH=Code/src python -m pytest -q                                   # whole suite
```

Some tests need the canonical Parquet files, the original HTML or the model weights, and are skipped or fail without them (see the [quick start](../README.md#tests)). The RLM tests cover:
- planning and scope resolution, including abstention outside the corpus;
- partitioning, recursion and follow-up rules;
- budget admission and reservations, timeouts, retries and requeues;
- concurrency giving the same result as a serial run;
- every publication step, the host ranking table, the claim check and the year-over-year rules;
- replay of archived provider replies.

To rebuild the answer of a saved run without new model calls:

```bash
PYTHONPATH=Code/src python Code/examples/replay_rlm_synthesis.py .rlm-runs/RUN_ID --output /tmp/RUN_ID-replay
```

Add `--live` and budget flags to run a fresh synthesis from the saved research (this makes paid calls).

## Development history

1. **First implementation (old branch).** It reached 588 tests but failed in live runs. Synthesis broke on a large corpus question, and a novelty experiment spent about 1.12 million tokens without resolving anything. It was replaced by a simpler design on `feat/rlm-simple`.
2. **Gates 1–2.** Fresh synthesis from saved research, then end-to-end runs on two-company questions (net interest income, patent exclusivity, repurchases). The fixes scoped each task to its own companies, carried earlier conclusions through follow-ups, labelled every claim with its company and year, and searched beyond the preferred SEC Items in small runs.
3. **Gates 3–4.** Corpus-wide runs exposed dropped companies, timeouts and absence claims drawn from samples. The fixes added the timeout retry and requeue, absence rewriting, abstention outside the corpus, `coverage_status`, and first-pass sizing so that every company is investigated before any optional work.
4. **Reliability round.** Added the host ranking table, the claim check, the year-over-year check and concurrency.
5. **Validation rounds 1–2.** Fixed counts that confused companies and filings, moved the claim check to sentence-level units, reserved corpus operations for the year-over-year check, made sentence cleanup work per sentence, and overlapped retrieval with model calls.
6. **Validation round 3.** Small additions to a long passage are no longer called duplicates, "did not introduce new" claims are read correctly, group counts follow citations, and a crash on citation-only sentences was fixed.

The detailed engineering record is in the Git history of `feat/rlm-simple`.
