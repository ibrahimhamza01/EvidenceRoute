# Claim verification (issue #30)

`evidenceroute.verification` checks a generated answer the same way for Standard RAG, Agentic RAG, RLM and the
router. It splits the answer into factual claims, checks every citation against the canonical corpus
(`data/processed/full-v1/chunks.parquet`), checks whether each cited chunk was in the evidence given to the
generation model, and records a support verdict per claim. Strategy code is not changed.

## Summary

**What it does.**
- Splits an answer into factual claims: sentences, bullets and table rows.
- Checks each citation against the canonical corpus, and whether it was among the evidence given to the
  generation model.
- Asks an LLM judge (Claude Sonnet 4.5, prompt `j2`) whether the cited evidence supports each claim. The labels
  are `supported`, `partially_supported`, `unsupported` and `insufficient_evidence`.
- If a claim cannot be judged, it is marked `not_checked`, never `supported`.
- The answer itself is not changed.

**Held-out results** (frozen judge, 2 human reviewers; details in [section 6](#6-results)):

| | All 54 claims | Original 40 claims |
|---|---|---|
| Accuracy | 0.759 | 0.800 |
| Macro-F1 | 0.728 | 0.713 |
| Judge vs gold kappa | 0.668 | 0.696 |
| Reviewer vs reviewer kappa | 0.920 | 0.919 |
| Coverage (claims judged) | 0.981 | 0.975 |
| `unsupported` recall | 0.562 | 0.800 |

The original 40 leave out the 14 claims added in a later labeling round. Cost was about $0.012 per claim, with
a mean of 2.3 s per call.

**Main weaknesses** (details in [section 7](#7-known-limitations)):
- The judge often labels `unsupported` claims as `insufficient_evidence`: 7 of 16 on held-out.
- Uncited claims are judged poorly: 0.579 accuracy, n = 19.
- The judge agrees with the gold labels much less than the two reviewers agree with each other.
- The prompt and some guideline clarifications were tuned on dev errors after labeling.
- The samples are small and many claims are constructed.
- Extraction precision is 0.800; recall is 1.000.

**How to use it.**
- Verify one answer: see [section 2](#2-interface-for-25-and-the-strategies), or
  [section 8](#8-running-the-verifier-on-saved-strategy-records-note-for-25) for saved strategy records.
- Reproduce the evaluation: see [section 5](#5-verifier-evaluation). With the response cache, re-scoring needs no
  paid call:
  `PYTHONPATH=Code/src python Code/scripts/evaluate_verification.py run --split heldout --cache-only`.
- The labeling rules are in [section 1](#1-labeling-guidelines), and the dataset workflow in
  [section 4](#4-claim-dataset-workflow).

## 1. Labeling guidelines

Write the label from the evidence alone, before looking at any verifier output. A **cited** claim is judged
against the chunks it cites. An **uncited** claim is judged against the full generation evidence. If that
evidence is not available, label the uncited claim `insufficient_evidence`.

### Labels

| Label | Use when | Example (full-v1 evidence) |
|---|---|---|
| `supported` | The evidence states the whole claim, or the claim follows from it directly. | "NVIDIA had about 29,600 employees in 36 countries at the end of fiscal 2024." Evidence: *"As of the end of fiscal year 2024, we had approximately 29,600 employees in 36 countries"* (NVDA FY2024 Item 1, `8b7deb3e2b688baf905dd233`). |
| `partially_supported` | The evidence supports part of the claim, and the rest is not stated but is not contradicted either. Examples: a correct figure with an added cause the evidence does not give, or one side of a two-part claim. | "Costco employed 333,000 people at the end of 2024, about 95% in warehouses and distribution centers, and its headcount grew 5% from 2023." Evidence: *"At the end of 2024, we employed 333,000 employees worldwide. Approximately 95% are employed in our membership warehouses and distribution…"* (COST FY2024 Item 1, `492b5289bb94028dd5b8945b`); the cited chunk says nothing about growth. If the added part contradicts the evidence, use `unsupported` instead. |
| `unsupported` | The evidence covers the claim's subject and contradicts it, or does not support its core assertion. | "AMD's Gaming revenue rose in 2024." The same chunk says it *"decreased by 58%"* → `unsupported`, reason `contradicted`. |
| `insufficient_evidence` | No usable evidence covers the claim's subject, so the claim cannot be judged. | "NVIDIA's Automotive operating income was $1.1 billion in fiscal 2024." The cited chunk gives Automotive **revenue** of $1.1 billion (`7e23fd18069a752d023595c6`) and nothing about operating income. Also: a claim citing an off-topic chunk, or an uncited claim when the generation evidence is unknown. |

`not_checked` is not a gold label. The verifier uses it when it did not judge a claim, for example after a
provider failure, a malformed response or a budget stop. It never counts as supported.

### `unsupported` vs `insufficient_evidence`

Ask: **does the usable evidence talk about the claim's subject?**
- Yes, and it disagrees or fails to back the core assertion → `unsupported`.
- No, the evidence is silent or off-topic → `insufficient_evidence`.

A wrong number about a metric the evidence reports is `unsupported` (`wrong_number_or_unit`). A number for a
metric the evidence does not report at all is `insufficient_evidence`. The NVIDIA Automotive operating income
example above is `insufficient_evidence` even though $1.1 billion appears in the chunk, because the chunk
reports a different metric.

### Reasons (`gold_reason`, optional)

`contradicted` (required for contradictions), `wrong_number_or_unit`, `wrong_attribution`,
`unsupported_comparison`, `beyond_evidence`, `absence_not_established`, `no_generation_evidence`. The
verifier-only reasons `provider_error`, `malformed_output` and `budget_exhausted` go with `not_checked`.

### Specific rules

- **Numbers and units.** Value, scale (thousand, million, billion), currency, percent vs percentage points,
  period and sign must all match. Rounding is fine if it is stated ("about", "approximately") or stays within
  the precision of the source ($2.6 billion for $2,595 million). A number that appears in the chunk is not, by
  itself, proof: check that it is the same metric, entity and period.
- **Company and fiscal-year attribution.** A correct fact attributed to the wrong company, segment or fiscal
  year is `unsupported` (`wrong_attribution`). Fiscal and calendar years differ by company (NVIDIA's fiscal
  2024 ends January 2024), so follow the filing's wording.
- **Contradictions.** Always `unsupported` with reason `contradicted`, even if other parts are right.
- **Tables.** Each data row is one claim, read with its header row. All cells must be supported. If the
  evidence gives a different "as of" date than the row, the row is `unsupported` with reason `contradicted`.
  If the value is supported but the evidence does not state the date at all, the row is `partially_supported`.
- **Comparisons and conclusions** ("larger than", "the only", "more than doubled"). Both sides and the
  direction must be supported. A comparison drawn from values that are each supported, but for different
  periods or units, is `unsupported` (`unsupported_comparison`).
- **Corpus-wide and absence claims** ("the largest among all filers", "no other company disclosed",
  "did not mention"). Never `supported` unless the evidence shows the search was complete, for example a table
  covering every company in scope. Otherwise use `insufficient_evidence` (`absence_not_established`). If the
  evidence shows a counterexample, use `unsupported`.
- **Claims beyond the evidence.** Interpretation or forecasting that the filing does not state is
  `unsupported` (`beyond_evidence`) when the evidence covers the topic, and `insufficient_evidence` otherwise.

### Clarifications added after labeling (judge prompt `j2`)

These points were written after both reviewers had labeled every claim, while tuning the judge on dev errors.
They spell out cases the rules above leave open. They match how the dev labels were already assigned. No label
was changed because of them.

- **The question is context, not a requirement.** Judge only what the claim asserts. Conditions in the question
  ("the largest", "new in FY2024", "not present in FY2023") do not apply to a claim that does not state them,
  and a claim that does not answer the question is judged on what it does say. A table row asserts only its
  cells. "We" or "the company" refers to the filer of the evidence.
- **A supported part plus an unverifiable ranking, comparison or absence statement is `partially_supported`.**
  This holds when the evidence supports the claim's own figure or fact but cannot check the attached "second
  largest", "more than its peers" or "no other company disclosed it". Use reason `unsupported_comparison` or
  `absence_not_established`. `insufficient_evidence` is only for a claim of which no part is covered by the
  evidence, such as a claim that is nothing but an absence statement. This narrows "Corpus-wide and absence
  claims" above: its `insufficient_evidence` case applies when the claim has no other supported part.
- **An added detail the evidence does not mention is `partially_supported`.** This covers an added cause or
  interpretation, with reason `beyond_evidence`. It is `unsupported` only if the evidence states something
  incompatible with it. Evidence that gives one cause does not, by itself, rule out a different added cause. This
  narrows "Claims beyond the evidence" above: its `unsupported` case applies when the interpretation is the
  claim's core assertion, not a detail added to a supported fact.
- **The same statement under another company or year is `unsupported` (`wrong_attribution`).** If the evidence
  contains the claimed fact or statement but for a different company, segment or fiscal year than the claim
  names, the evidence covers the subject and places it elsewhere. That is not `insufficient_evidence`.

### What counts as a factual claim

A factual claim is a statement about the filings or the companies that could be true or false: figures,
dates, events, causes, risk disclosures, comparisons, rankings, and absence ("X did not disclose Y").

Not claims, so the extractor skips them and they are not labeled:
- headings, bold labels, horizontal rules, code blocks;
- table separator rows and header rows (the header is kept as context for its rows);
- lead-ins ending in ":" ("Key points:");
- fixed abstention and service messages ("Insufficient evidence in the supplied SEC filings…") and RLM
  run notes ("**Coverage.** …");
- other sentences starting "Insufficient evidence", "Insufficient verified evidence" or "Coverage:", but
  only when they have no citation marker and no figure other than a year. "Insufficient evidence for AMD,
  but NVIDIA reported revenue of $60.9 billion [chunk:abc]." is a claim;
- fragments with fewer than three words.

A sentence, bullet or table row that contains a digit or a citation marker is **never** skipped as short, as a
label or as a lead-in.

### Citation status (separate from the support label)

| Field | Values |
|---|---|
| `citation_status` | `cited`, `uncited`, `invalid_citation` (a cited chunk is missing from the corpus or does not match its canonical record) |
| `provenance_status` | `valid`, `not_in_corpus`, `metadata_mismatch`, `text_mismatch`, `not_checked`, `not_applicable` (uncited) |
| `context_status` | `in_context`, `not_in_context`, `not_checked` (generation evidence unknown, or the claim is uncited) |

**Citation rule (strict).** A `[chunk:ID]` marker belongs to the sentence it follows. A sentence without its
own marker is `uncited`, even when another sentence on the same line has one. A table row uses the markers in
that row.

## 2. Interface (for #25 and the strategies)

```python
from evidenceroute.verification import verify_answer, to_response_status

report = verify_answer(
    question,                      # original question
    response.answer,               # answer text, returned unchanged in report.answer
    response.citations,            # cited chunks (ResearchResponse.citations)
    corpus=corpus,                 # ChunkCorpus from retrieval.load_chunks(...); None -> provenance not_checked
    generation_evidence=evidence,  # every Chunk the generation model saw; None -> context not_checked
    judge=None,                    # ClaimJudge; None -> every support verdict is not_checked
)
status = to_response_status(report)  # "not_checked" | "supported" | "partial" | "unsupported"
```

`ResearchResponse.citations` contains only cited chunks, so the full generation evidence must be passed
separately:
- **Standard RAG:** the results of `retriever.search` (all of them are put in the prompt).
- **Agentic RAG:** `run_agentic_rag(...)["evidence"]`.
- **RLM:** the chunks in `report["inspected_evidence_ids"]`.

`VerificationReport` fields: `question`, `answer`, `claims[]` (`claim_id`, `text`, `raw_text`, `kind`,
`line`/`start`/`end`, `context`, `chunk_ids`, `citation_status`, `context_status`, `support`, `reason`,
`explanation`, `unmatched_numbers`), `citations[]` (`chunk_id`, `status`, `mismatched_fields`,
`in_generation_context`), `provenance_status`, `context_status`, `context_missing_ids`, `counts` (per label
plus `not_checked`), `unsupported_rate` (unsupported ÷ checked claims, `None` if none were checked),
`coverage` (checked ÷ all claims), `overall_status`, `usage` (model calls, tokens, latency, estimated cost),
`verifier_version`.

`unmatched_numbers` lists numbers in the claim that no cited chunk contains. It is a signal only and never a
verdict.

### Mapping to `ResearchResponse.verification_status`

| Report | `verification_status` |
|---|---|
| No claims, or no claim was checked | `not_checked` |
| Some claims checked, none `supported` or `partially_supported` | `unsupported` |
| Every claim `supported` and `cited`, and every citation `valid` in the corpus | `supported` |
| Anything else: any `not_checked`, `partially_supported`, uncited or invalid citation | `partial` |

Unchecked claims never count as supported. The verifier does not remove or rewrite anything in the answer.

### Judge contract

`ClaimJudge.judge(question, claims, evidence) -> JudgeOutput(verdicts={claim_id: Verdict(label, reason,
explanation)}, usage)`. `verifier.judge_claims` calls it and decides what evidence it gets.

**The judge only sees canonical corpus text.**
- A cited claim is judged only against the canonical records (`corpus.get`) of its own cited chunks. Supplied
  chunk text is never used.
- A cited ID that is not in the corpus is dropped. If none of a claim's cited IDs is in the corpus, the claim
  is `insufficient_evidence` and the judge is not called. A citation with mismatched metadata or text is judged
  on the canonical text, and its `citation_status` stays `invalid_citation`.
- With `corpus=None`, cited claims stay `not_checked`.
- An uncited claim is judged against the canonical copies of the generation evidence. When that evidence is
  unknown, the claim is `insufficient_evidence` / `no_generation_evidence` and the judge is not called.
- The judge is called at most twice per answer: once for the cited claims with their cited chunks, and once for
  the uncited claims with the generation evidence.

A missing verdict, or an unknown label or reason, becomes `not_checked` / `malformed_output`. An exception
becomes `not_checked` / `provider_error`.

### LLM judge (`verification/judge.py`)

```python
from evidenceroute.verification.judge import build_claude_judge
judge = build_claude_judge(ledger="judge-costs.jsonl", cost_cap_usd=1.0, cache_dir="judge-cache")
report = verify_answer(question, answer, citations, corpus=corpus, generation_evidence=evidence, judge=judge)
```

- **Model and settings.** Claude Sonnet 4.5 on Bedrock (`us.anthropic.claude-sonnet-4-5-20250929-v1:0`),
  temperature 0, through `ClaudeClient`. `JudgeConfig` holds the defaults: 600 max output tokens, a 100k
  estimated input-token limit per prompt, a 90 s timeout, and $3.3/M input and $16.5/M output.
- **Prompt.** One call per claim. The prompt is `JUDGE_SYSTEM`, rendered by `render_prompt`, version
  `JUDGE_PROMPT_VERSION` (currently `j2`). It condenses section 1 of these guidelines, including the
  clarifications added after labeling. Its worked examples are about an invented
  company, so no dataset chunk or claim appears in it (a test checks this). After the instructions come:
  - the question;
  - the claim, with citation markers removed, and its table header if it is a table row;
  - whether the claim is cited or uncited;
  - the full text of each evidence chunk, with company, ticker, fiscal year and section.
- **What the model never sees.** The claim is called `C1`, never by its dataset claim ID. The model never sees
  gold labels, reviewer notes, the claim origin or `perturbations.csv`.
- **Output.** `{"claim": "C1", "label", "reason", "explanation"}`. The model cannot return `not_checked`.

| Failure | Result |
|---|---|
| Client error, timeout or other exception | `not_checked` / `provider_error` |
| Not one JSON object, or an unknown label or reason | `not_checked` / `malformed_output` |
| Cost cap reached (ledger total plus the call's worst case would pass the cap) | `not_checked` / `budget_exhausted`; no later call is made |
| Prompt over `max_input_tokens` | `not_checked` / `budget_exhausted`; listed under `usage.over_limit` in the metrics |

- **Cost cap.** `capture.CostCappedLLMClient` enforces it and logs every call to a JSONL ledger.
- **Cache.** One file per prompt under the cache directory, which is outside the repository. The key is the
  model, the prompt version, the max output tokens and the full prompt. The cache keeps the raw output and the
  usage of the original call. Errors are not cached.
- **Usage.** `report.usage` counts fresh calls only. `judge.log` records, per claim, whether the cache was hit,
  and the tokens, latency, cost and status.
- **Offline testing.** `MockJudgeLLM` is an offline client for tests and dry runs.

## 3. Reused code

| Reused | From | Use |
|---|---|---|
| `extract_citation_ids`, `CITATION_PATTERN` | `research/citations.py` | citation markers |
| `sentence_spans` | `research/rlm/sentences.py` | sentence splitting (abbreviations, numbers, markers) |
| `unmatched_numbers` (uses `findings.number_in_text`) | `research/rlm/verify.py` | number signal |
| `PARTIAL_NOTE` | `research/rlm/verify.py` | ignore the "(partially supported)" tags in saved RLM answers (current RLM answers no longer carry them) |
| `ABSTENTION_MESSAGE`, `BUDGET_ERROR_MESSAGE`, `SERVICE_ERROR_MESSAGE`, `RETRIEVAL_ERROR_MESSAGE` | `research/standard_rag.py`, `research/pipeline.py` | skip fixed messages |
| `SYSTEM_PROMPT` | `research/prompts.py` | find the Agentic RAG synthesis call |
| `ChunkCorpus`, `load_chunks`, `build_hybrid_retriever`, `build_reranking_retriever`, `RerankConfig`, `HybridConfig` | `retrieval/` | corpus and the agreed retrieval |
| `run_standard_rag`, `run_agentic_rag`, `SECTools`, `OfflineAgentLLM` | `research/` | capture and offline runs |

Not reused, and why:
- `rlm.verify.published_units` skips lines without citations and the host table, so it cannot find uncited
  claims.
- `apply_verdicts` rewrites the answer.
- `VERDICTS` and `VERIFY_SYSTEM` have three labels and no `insufficient_evidence`.
- `_ids`, `_NUMBER`, `_is_year`, `_render` and `sentences._BULLET` are private.

The judge reuses `rlm.provider.parse_json_object` and `estimate_input_tokens`, `research.claude_client.ClaudeClient`,
`research.budget.BudgetExceededError`, and `capture.CostCappedLLMClient` and `call_cost`. It does not reuse
`best_window`, because the judge sees the full chunk text, as the labelers did. It does not reuse
`parse_verdicts`, because that has only three labels, or `JsonClient`, because `ClaudeClient` already serves the
capture runs.

**#25 code (`origin/feat/strategy-evaluation`, reviewed at `1309094`, not merged into `main`).** That branch has
`evaluation/judge.py` and rule-based abstention in `evaluation/strategy_adapters.py`. Nothing from it was reused
here. The verifier does not import it, and it was reviewed after the verifier was frozen. They differ as follows:

| | #25 (`evaluation/judge.py`, `strategy_adapters.py`) | This verifier |
|---|---|---|
| Unit judged | The whole answer, plus one cited chunk at a time | One extracted claim at a time |
| Answer judge | `ANSWER_PROMPT`: correctness against the benchmark `expected_answer` (`correct` / `partially_correct` / `incorrect`), an `abstained` flag, and companies claimed | No reference answer. It judges support from evidence only, with 4 labels, and the judge never sees gold data |
| Citation check | `CITATION_PROMPT`: does this chunk support at least one claim in the answer (yes/no). Validity means the chunk exists in the corpus | Per claim, against that claim's own cited chunks. Provenance also checks metadata, text hash and generation context, separately from support |
| Uncited claims | Not identified separately; the answer judge grades the whole answer against the reference | Identified, and judged against the generation evidence, or `insufficient_evidence` when that is unknown |
| Abstention | `detect_abstention`: refusal phrases, fixed messages and status, overridden by the judge's `abstained` flag | Not detected. The extractor only skips fixed abstention and service messages, using the constants imported from `research/` |
| Failures | Unparsable output raises an error | Provider error, malformed output or budget stop gives `not_checked` with a reason |

The two are complementary. #25 scores answer correctness and abstention, while this verifier scores claim-level
support and citation provenance. #25 can call `verify_answer` on its records (section 8) without changing
either module.

## 4. Claim dataset workflow

Files in `data/verification/`:
- `claims_template.csv`: the columns of the claim dataset.
- `question_groups.csv`: groups variant questions so related claims stay in one split.
- `extraction_check_template.csv`: the columns for the extraction check.
- `answers/`: saved answer records. These hold chunk IDs and SHA-256 text hashes only, not chunk text. Only
  the records whose claims are selected for the dataset are kept here. Import or capture into a scratch
  directory first, then copy the selected records.

Commands (from the repository root):

```bash
export PYTHONPATH=Code/src
# saved RLM runs -> answer records (live Bedrock runs only; replays are test data)
python Code/scripts/verification_data.py import-rlm .rlm-runs/q058/report.json --out-dir data/verification/answers
# new answers with the agreed retrieval (hybrid candidate_k=50 per retriever, then bge reranker candidate_k=20). --llm claude makes paid calls.
CLAUDE_PROVIDER=bedrock python Code/scripts/verification_data.py capture --strategy rag --llm claude --question-ids q003 --out-dir ~/er-verification-runs/answers --cost-cap-usd 1.50
# answer records -> unlabeled candidate claim rows; a person curates them into claims.csv and labels them
python Code/scripts/verification_data.py candidates --answers data/verification/answers --out data/verification/candidates.csv
python Code/scripts/verification_data.py validate data/verification/claims.csv --chunks data/processed/full-v1/chunks.parquet
# curated 120-claim set, blind labeling sheet, and labels back into claims.csv
python Code/scripts/build_verification_claims.py --answers ~/er-verification-runs/answers
python Code/scripts/verification_data.py labeling-sheet --out-dir ~/er-verification-runs/labeling
python Code/scripts/verification_data.py merge-labels ~/er-verification-runs/labeling/labels.csv --key ~/er-verification-runs/labeling/labeling-key.csv
# extraction check: 20 hand-annotated answers
python Code/scripts/verification_data.py extraction-template --answers data/verification/extraction_answers --out data/verification/extraction_check.csv
python Code/scripts/verification_data.py validate-extraction data/verification/extraction_check.csv --answers data/verification/extraction_answers
```

- **Answer records.** Each one stores the question, strategy, model, retrieval settings, the final answer,
  the raw LLM output, `answer_replaced`, the cited chunk metadata with text hashes, the generation evidence
  (IDs and text hashes), the corpus fingerprint, usage and `test_data`. Standard RAG replaces an answer that
  has invalid citations with the abstention message. In that case `candidates` also extracts claims from the
  raw LLM output and records `answer_text_source = raw_llm_output`.
- **Paid capture safeguards.**
  - `--llm claude` requires `CLAUDE_PROVIDER=bedrock` and the agreed retrieval.
  - The dense index at `--index-path` (default `data/indexes/full-v1`) must already match the corpus. It is
    never built or rebuilt.
  - Every model call is logged to `OUT_DIR/capture-costs.jsonl` at the project's Bedrock prices ($3.3/M input,
    $16.5/M output). A call is refused unless the logged total plus that call's worst case (conservative
    input estimate plus `--max-output-tokens`) stays within `--cost-cap-usd`. A failed call is logged at its
    worst case.
  - Any client error (credentials, config, cost cap, output-limit stop) or error answer stops the run, and
    nothing is saved for that question.
  - A question that already has a live record in `OUT_DIR` for that strategy is skipped, so commands can be
    re-run safely.
- **Test data.** Any run with a mock or offline LLM, a hashing embedder, retrieval other than hybrid + rerank
  with `candidate_k=20`, or a replayed RLM transport has `test_data=true`. `candidates` refuses those records.
- **Splits.** A benchmark question keeps its `eval_split`, and any group containing a benchmark question
  takes that split. Other questions use the split in `question_groups.csv` (currently all ad hoc RLM
  questions are `dev`), and failing that a deterministic hash of the group (about 2:1 dev to held-out).
  Constructed claims must name `derived_from_claim_id` and stay in their parent's split; the validator
  checks this.
- **Origins.** `generated`, `constructed_perturbation` (an edited copy of a real claim) or
  `constructed_manual`.
- **Human fields.** `gold_label`, `gold_reason`, `label_explanation`, `reviewer`, `reviewer_notes`,
  `second_label` and `second_reviewer` are filled in only by people, and labels are assigned before the
  verifier has been run on those claims.
- **Validator checks.** Unique IDs, required fields, the allowed values, no question group in both splits,
  benchmark splits, perturbation parents, and cited IDs against the corpus. It reports counts by split, label
  and origin, and warns while held-out has fewer than 8 claims of any label.
- **Building `claims.csv`.** `Code/scripts/build_verification_claims.py --answers ~/er-verification-runs/answers`
  builds the 120-claim set deterministically (seed 30) and refuses to overwrite `claims.csv` without `--force`,
  because that would drop any labels in it. Selection filters:
  - Dropped: process notes about the run or the evidence packet, lead-ins ending in ":", fragments under 4
    words, prose sentences without end punctuation, claims that open with a back-reference ("This…",
    "It…"), and near-duplicates within a question group.
  - Dev: RLM claims, cited ones preferred, at most 2 uncited, and only from records with generation
    evidence. Held-out: the held-out captures.
  - Picks are taken round-robin across question groups.
  - Constructed claims are rule-based edits of selected claims: number, year, company, direction, an added
    cause, an added corpus-wide scope, or a swapped citation. A few hand-written claims are added too. Each
    stays in its parent's split.
  - The intended edit is written to `perturbations.csv` (`claim_id`, `derived_from_claim_id`,
    `perturbation_type`, `detail`). That intent is never a label: labelers do not see it, and the gold label
    is whatever the evidence shows.
  - The script copies the answer records that the selected claims use into `answers/`.
- **Labeling round trip.**
  1. `verification_data.py labeling-sheet --out-dir ~/er-verification-runs/labeling` writes three files:
     - `labeling-sheet.md`: claims in shuffled order under opaque IDs (`L001`…), each with its full evidence
       text. Cited claims show their cited chunks; uncited claims show the full generation evidence, or say
       that it is not available.
     - `labels.csv`: the file to fill in.
     - `labeling-key.csv`: maps sheet IDs to claim IDs. Keep it closed while labeling.

     Claim IDs, origins and perturbation types are never shown.
  2. Fill in `gold_label`, plus `gold_reason`, `label_explanation`, `reviewer` and `reviewer_notes`, in
     `labels.csv`. Rows left without a label are skipped.
  3. `verification_data.py merge-labels ~/er-verification-runs/labeling/labels.csv --key
     ~/er-verification-runs/labeling/labeling-key.csv` copies the labels into `claims.csv`:
     - It checks every value.
     - It refuses to replace a different existing label unless `--force`.
     - It writes nothing if any row has an error.
     - A second reviewer labels a fresh copy of `labels.csv` and merges with `--second`, which fills
       `second_label` and `second_reviewer`.
  4. Run `validate`.
- **Extra held-out claims (added after the first labeling round).**
  - **Why.** Two reviewers labeled the first 120 claims (kappa 0.943), but held-out had only 1
    `insufficient_evidence` claim against the target of 8.
  - **What was added.** `Code/scripts/add_heldout_claims.py` appended 14 constructed held-out claims,
    with labels left blank:
    - 5 real held-out claims re-cited to an off-topic chunk of the same filing (its cybersecurity section or
      exhibit index), as `constructed_perturbation` with the original as parent;
    - 3 cited claims about a metric the cited chunk does not report;
    - 2 uncited claims about things absent from the answer's generation evidence;
    - 4 claims of other kinds, mixed in so the labeler cannot assume what the new claims are: 2 faithful
      restatements, 1 changed figure and 1 added unbacked detail.
  - **Intent is not a label.** Each claim's intended type is recorded only in `perturbations.csv`. The gold
    label is what the reviewers decide from the evidence, so some of these may not end up
    `insufficient_evidence`.
  - **How to recognise them.** Their IDs end in `-e1` (perturbations) or contain `-e1m` (hand-written).
  - **Append-only.** The script only appends rows to `claims.csv` and `perturbations.csv`. It checks that the
    existing rows are byte-for-byte unchanged, and refuses to run again once the IDs exist.
  - **Labeling.** They are labeled from a separate sheet that leaves out the first round's claims and uses
    new sheet IDs (`E001`…), then merged with the same `merge-labels` command:

    ```bash
    python Code/scripts/verification_data.py labeling-sheet --out-dir ~/er-verification-runs/labeling-extra \
      --exclude-key ~/er-verification-runs/labeling/labeling-key.csv --id-prefix E --seed 31
    python Code/scripts/verification_data.py merge-labels ~/er-verification-runs/labeling-extra/labels.csv \
      --key ~/er-verification-runs/labeling-extra/labeling-key.csv            # add --second for reviewer 2
    ```

  - **Caveat for reporting.** These claims were designed after the first labels were seen, to fill one
    label. Held-out results should be reported both with and without them.
- **Extraction check.** Precision and recall of `extract_claims` against `is_factual_claim = yes` rows
  (matched by normalized span text), plus citation-association accuracy (`expected_chunk_ids`, with `none`
  for uncited). These are computed only for answers whose rows are all annotated.

## 5. Verifier evaluation

`Code/scripts/evaluate_verification.py` scores the judge against the human labels.
- **Two stages.** `evaluation.predict` builds each judge input only from the fields in `JUDGE_INPUT_FIELDS`
  (question, claim text and kind, the table header from the excerpt, cited chunk IDs, and the answer record's
  generation-evidence IDs). `evaluation.score` reads gold labels only after every prediction exists.
- **Tuning.** Prompt and config decisions use dev only.
- **Freeze.** `freeze` writes `freeze.json`:
  - Contents: the verifier version, prompt version, model, config, and hashes of the prompt, `judge.py`,
    `verifier.py` and the input-building code in `evaluation.py`.
  - It needs a complete paid dev run made with exactly that verifier.
  - Once held-out results exist, re-freezing needs `--reason`. The reason and the old freeze are kept in the
    file's `history`.
  - A held-out run, including `--cache-only` rescoring, refuses to start unless `freeze.json` matches the current
    code.
- **Metrics** (`metrics_{split}.json`):
  - accuracy, macro-F1 over the four labels, and per-class precision, recall and F1;
  - the confusion matrix: gold × predicted, including `not_checked`;
  - coverage;
  - unsupported detection (binary `unsupported`) and not-supported detection (anything but `supported`);
  - judge-vs-gold kappa;
  - reviewer 1 vs reviewer 2 Cohen's kappa;
  - latency, tokens and cost: for fresh calls, and as recorded at the first call for cached ones;
  - prompts that were over the limit.

  How `not_checked` is counted: as wrong in accuracy and macro-F1, excluded under `judged_only`, and as not
  flagged in the detection metrics.
- **Breakdowns.** Every view is also split by cited vs uncited and by generated vs constructed claims. Held-out
  is reported for all 54 claims and for the original 40, without the 14 later claims. `agreement.json` gives
  reviewer kappa for all claims, dev, held-out, held-out original and held-out extra.

```bash
export PYTHONPATH=Code/src CLAUDE_PROVIDER=bedrock
python Code/scripts/evaluate_verification.py estimate --split dev               # no call: uncached prompts, cost
python Code/scripts/evaluate_verification.py run --split dev --cost-cap-usd 5     # paid; repeat after prompt changes
python Code/scripts/evaluate_verification.py freeze
python Code/scripts/evaluate_verification.py run --split heldout --cost-cap-usd 5 # paid, once
python Code/scripts/evaluate_verification.py run --split heldout --cache-only     # free rescoring
python Code/scripts/evaluate_verification.py agreement                            # reviewer kappa, no call
python Code/scripts/evaluate_verification.py run --split dev --provider mock --out-dir /tmp/er-mock  # offline dry run
```

- **Where things go.** The cache is in `~/er-verification-runs/judge/cache` and the ledger in
  `~/er-verification-runs/judge/judge-costs.jsonl`. `--cost-cap-usd` caps the ledger total over all runs.
  Results go to `Code/results/verification/`.
- **Mock runs.** Mock results are test data. They are refused for the results directory and for the paid-run
  cache, and they can never satisfy `freeze`.
- **Cost estimate.** About $1.2 per dev pass (80 calls; conservative bytes/3 token estimate, upper bound $1.8),
  and about $0.7 for held-out (54 calls).

## 6. Results

Every number below comes from `Code/results/verification/` (`metrics_dev.json`, `metrics_heldout.json`,
`agreement.json`, `freeze.json`), except the extraction check, which is the output of `validate-extraction`. The
`j1` dev numbers are from `metrics_dev.json` as committed in `2761cf6`, before the `j2` dev run replaced it.

**Setup.**
- Judge: Claude Sonnet 4.5 on Bedrock, temperature 0, one call per claim, verifier `0.2.0`, prompt `j2`.
- Frozen at fingerprint `2e627ec2e2a8…`.
- Held-out was run once, after the freeze.
- In accuracy and macro-F1, `not_checked` counts as wrong.

### Dev: `j1` vs `j2` (80 claims)

| Metric | `j1` | `j2` |
|---|---|---|
| Accuracy | 0.762 | 0.912 |
| Macro-F1 | 0.575 | 0.786 |
| Coverage | 1.000 | 0.988 |
| Judged-only accuracy | 0.762 | 0.924 |
| Kappa vs gold | 0.621 | 0.854 |
| F1: supported / partially / unsupported / insufficient | 0.897 / 0.421 / 0.829 / 0.154 | 0.945 / 0.917 / 0.947 / 0.333 |
| Unsupported detection P / R | 0.773 / 0.895 | 0.947 / 0.947 |

`j2` was tuned on these same dev errors, so its dev numbers are optimistic. They are not an estimate of
held-out performance.

### Held-out (frozen `j2`)

"Original 40" leaves out the 14 claims added after the first labeling round.

| Metric | All 54 | Original 40 |
|---|---|---|
| Accuracy | 0.759 | 0.800 |
| Macro-F1 | 0.728 | 0.713 |
| Coverage | 0.981 | 0.975 |
| Judged-only accuracy / macro-F1 | 0.774 / 0.739 | 0.821 / 0.725 |
| Kappa vs gold | 0.668 | 0.696 |
| Unsupported detection P / R / F1 | 0.750 / 0.562 / 0.643 | 0.727 / 0.800 / 0.762 |
| Not-supported detection P / R / F1 | 0.909 / 0.968 / 0.937 | 0.857 / 0.947 / 0.900 |

Per class (precision / recall / F1, with gold count n):

| Label | All 54 | n | Original 40 | n |
|---|---|---|---|---|
| supported | 1.000 / 0.870 / 0.930 | 23 | 1.000 / 0.857 / 0.923 | 21 |
| partially_supported | 0.750 / 0.667 / 0.706 | 9 | 0.714 / 0.625 / 0.667 | 8 |
| unsupported | 0.750 / 0.562 / 0.643 | 16 | 0.727 / 0.800 / 0.762 | 10 |
| insufficient_evidence | 0.462 / 1.000 / 0.632 | 6 | 0.333 / 1.000 / 0.500 | 1 |

Confusion matrix, held-out, all 54 (rows are gold labels, columns are predictions):

| Gold | supported | partially | unsupported | insufficient | not_checked |
|---|---|---|---|---|---|
| supported | 20 | 2 | 1 | 0 | 0 |
| partially_supported | 0 | 6 | 2 | 0 | 1 |
| unsupported | 0 | 0 | 9 | 7 | 0 |
| insufficient_evidence | 0 | 0 | 0 | 6 | 0 |

### Breakdowns: cited vs uncited, generated vs constructed

Values are accuracy / kappa vs gold, with n. Macro-F1 is also in the metrics files, but within a subgroup it
averages all four labels. A label that is absent from the subgroup then counts as 0: generated claims are
almost all `supported`, for example. Accuracy and kappa are the better guide here.

| Subgroup | Dev `j1` | Dev `j2` | Held-out 54 | Held-out 40 |
|---|---|---|---|---|
| Cited | 0.759 / 0.614 (79) | 0.911 / 0.851 (79) | 0.857 / 0.797 (35) | 0.913 / 0.853 (23) |
| Uncited | 1.000 / — (1) | 1.000 / — (1) | 0.579 / 0.420 (19) | 0.647 / 0.500 (17) |
| Generated | 0.800 / 0.182 (50) | 0.900 / 0.413 (50) | 0.833 / 0.484 (24) | 0.833 / 0.484 (24) |
| Constructed | 0.700 / 0.396 (30) | 0.933 / 0.866 (30) | 0.700 / 0.563 (30) | 0.750 / 0.536 (16) |

### Agreement: reviewers vs judge (Cohen's kappa)

| Set | Reviewer 1 vs 2 (raw agreement) | Judge vs gold |
|---|---|---|
| All 134 | 0.941 (0.963) | — |
| Dev 80 | 0.956 (0.975) | `j1` 0.621, `j2` 0.854 |
| Held-out 54 | 0.920 (0.944) | 0.668 |
| Held-out original 40 | 0.919 (0.950) | 0.696 |
| Held-out extra 14 | 0.893 (0.929) | — |

On held-out the judge agrees with the gold labels much less than the two reviewers agree with each other.

### Coverage, latency and cost

| Run | Calls | Input / output tokens | Cost | Latency mean / median / p95 per call | Wall time | Not checked |
|---|---|---|---|---|---|---|
| Dev `j1` | 80 | 209,456 / 8,537 | $0.832 | 2.17 / 2.08 / 3.08 s | 174 s | 0 |
| Dev `j2` | 80 | 260,096 / 8,031 | $0.991 | 2.24 / 2.04 / 3.12 s | 179 s | 1 (`malformed_output`) |
| Held-out `j2` | 54 | 169,936 / 6,150 | $0.662 | 2.35 / 2.18 / 3.64 s | 127 s | 1 (`malformed_output`) |

- Total spend was $2.485, about $0.012 per judged claim.
- There were no provider errors, cost-cap stops or prompts over the input limit.
- Re-scoring from the cache costs nothing.

### Claim extraction check

Twenty hand-annotated answers (`data/verification/extraction_check.csv`, records in
`data/verification/extraction_answers`):

| Measure | Value |
|---|---|
| Precision | 0.800 (88 true positives, 22 false positives) |
| Recall | 1.000 (0 false negatives) |
| Citation-association accuracy | 1.000 |

The extractor finds every annotated claim. About one span in five that it extracts is not a factual claim.

### Representative held-out failures

- **`unsupported` predicted as `insufficient_evidence`: 7 of 16 claims.**
  - All 7 are constructed claims. 6 are hand-written, and 5 of those are among the 14 later claims. Each one
    states a figure for a metric that the cited or generation evidence never reports. Examples: "AMD paid TSMC
    approximately $5 billion for wafers in 2023"; "Deere employed approximately 12,000 people in its
    Construction & Forestry segment in fiscal 2024".
  - The reviewers labeled these `unsupported` (`beyond_evidence`), because the evidence covers the topic. The
    judge applied the other rule in section 1: "a number for a metric the evidence does not report is
    `insufficient_evidence`".
  - The two rules overlap for such claims. Most of this class's errors come from that ambiguity rather than from
    misreading the evidence. No label was changed.
- **Uncited claims about the evidence itself.**
  - Example 1: "this passage does not explicitly name TSMC as the foundry Intel uses" (gold `supported`) was
    judged against all the generation evidence and called `contradicted`.
  - Example 2: a "no company other than AMD and NVIDIA" claim (gold `partially_supported`) was also called
    `contradicted`.
- **Attribution in uncited claims.** A claim that put a product's appearance in FY2022 instead of FY2023 was
  called `unsupported` (`wrong_attribution`). The reviewers gave `partially_supported`.
- **Malformed output.** One dev claim and one held-out claim got no parsable verdict. Both are comparisons
  across two lists or companies. They are `not_checked` and count as wrong.

## 7. Known limitations

**Data**
- **Held-out composition.** Held-out has 6 `insufficient_evidence` claims against the target of 8, and the
  original 40 contain only 1. 14 held-out claims were added after the first labeling round to fill that label.
  They were designed after the first labels had been seen. Results are reported with and without them, and no
  further claims were added.
- **Dev and held-out come from different strategies.** Dev is all RLM answers (80). Held-out is Standard RAG
  (14) and Agentic RAG (40). Held-out therefore also measures a shift in answer style, citation density and the
  use of generation evidence.
- **Many constructed claims.** 60 of 134 claims are constructed (dev 30, held-out 30), mostly rule-based
  perturbations. Generated claims are almost all `supported` (dev 47 of 50, held-out 21 of 24), so performance
  on real errors in generated answers is barely measured.
- **Labeling bias from pairs.** A perturbed claim and its parent both appear in the labeling sheet, shuffled
  apart. Seeing a near-identical claim may hint that one of the two was edited.
- **Small samples.** Held-out has 54 claims, with per-class counts of 23 / 9 / 16 / 6. One claim moves held-out
  accuracy by 1.9 points. Per-class and subgroup figures (uncited n = 19; original-40 `insufficient_evidence`
  n = 1) carry wide uncertainty. No confidence intervals are reported.

**Tuning**
- **Tuned on dev after labeling.**
  - `j1` was written from the guidelines alone. On dev it scored 0.762 accuracy and 0.575 macro-F1.
  - `j2` and the section 1 "clarifications added after labeling" were both written from `j1`'s dev errors,
    after both reviewers had labeled. No label was changed.
  - The dev `j2` numbers (0.912 accuracy) are therefore in-sample. Only held-out measures the frozen judge.
    Held-out was not read while tuning.
  - Dev has 1 `insufficient_evidence` claim, so that class was not tuned at all.

**Judge behaviour**
- **`unsupported` often predicted as `insufficient_evidence`.** Held-out `unsupported` recall is 0.562: 7 of 16
  were predicted `insufficient_evidence`. Most are claims about a metric the evidence never reports, where two
  section 1 rules overlap (see section 6).
- **Uncited claims are weak.**
  - On held-out, uncited claims reach 0.579 accuracy and 0.420 kappa (n = 19). Cited claims reach 0.857 and
    0.797.
  - Dev has 1 uncited claim, so this path was effectively not tuned. Dev answers are mostly older-format RLM
    reports without generation evidence, which left dev almost all cited.
  - 2 of the 19 held-out uncited claims come from the extra round.
- **Large prompts for uncited claims.** An uncited claim's prompt carries the whole generation evidence. The
  one dev uncited claim used 68,305 input tokens (the conservative estimate was 94,183, against the
  100,000-token limit). A prompt over the limit is `not_checked` and is listed in the metrics. None was over the
  limit in these runs.

**Extraction and context**
- **Extraction precision is 0.800** (recall 1.000) on 20 answers: 8 RLM, 6 Standard RAG, 6 Agentic RAG.
  - 16 of the 22 false positives are notes about the research process in RLM answers, such as "Research is
    incomplete for the requested scope.".
  - The other 6 are lead-ins with a figure ("Based on AMD's 2023 annual report, …:") and bold filing labels with
    a year. These are kept because units with a digit are never skipped.
- **Generation context.** Only Standard RAG and Agentic RAG captures, and RLM reports in the current format
  (`inspected_evidence_ids`), carry their generation evidence. Older RLM answers have context `not_checked`.
  For RLM, the generation evidence is the set of chunks inspected during investigation. Synthesis works from
  findings that cite those chunks.

## 8. Running the verifier on saved strategy records (note for #25)

The verifier needs no strategy code. Pass the answer, the cited chunks and, where known, the generation
evidence.

```python
from pathlib import Path
from evidenceroute.retrieval import load_chunks
from evidenceroute.verification import verify_answer, to_response_status
from evidenceroute.verification.dataset import AnswerRecord
from evidenceroute.verification.judge import build_claude_judge

corpus = load_chunks("data/processed/full-v1/chunks.parquet")
judge = build_claude_judge(ledger="runs/judge-costs.jsonl", cost_cap_usd=2.0, cache_dir="runs/judge-cache")

record = AnswerRecord.model_validate_json(Path("path/to/record.json").read_text(encoding="utf-8"))
evidence = (None if record.generation_evidence is None
            else [corpus.get(ref.chunk_id) for ref in record.generation_evidence if ref.chunk_id in corpus])
report = verify_answer(record.question, record.answer, record.cited_chunks, corpus=corpus,
                       generation_evidence=evidence, judge=judge)
status = to_response_status(report)   # feeds ResearchResponse.verification_status
```

- **Input records.**
  - `AnswerRecord` files come from `verification_data.py capture` or `import-rlm`. Their `cited_chunks` are
    metadata dicts with text hashes, and provenance compares those hashes with the corpus.
  - For a live `ResearchResponse`, pass `response.citations` and the generation evidence listed in section 2.
- **Paid runs.** Set `CLAUDE_PROVIDER=bedrock`. Use one ledger and one cache per evaluation, so repeated runs
  are free and capped.
- **Offline checks.** Pass `judge=None` to get provenance and context checks only, with every support verdict
  `not_checked`. For tests, use `LLMClaimJudge(MockJudgeLLM(), JudgeConfig(model_name="mock-judge"))`.
- **Reading the report.** Use `report.counts`, `unsupported_rate`, `coverage` and `usage` (calls, tokens,
  latency, cost). `not_checked` claims are never counted as supported. Compare strategies only on reports with
  the same `verifier_version`. The figures in section 6 apply to prompt `j2` and verifier `0.2.0`.
- **Expected cost.** About $0.012 per claim at the project's Bedrock prices, more for uncited claims, which
  carry the whole generation evidence.
