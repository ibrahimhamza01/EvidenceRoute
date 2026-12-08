# Evaluation utilities, benchmark and strategy evaluation (Issues #10, #18 and #25)

[Quick start](../README.md) · [Documentation index](../../README.md#documentation)

The evaluation package supports retrieval metrics, answer/citation evaluation inputs and question-routing labels. The reviewed full-corpus benchmark is in `data/benchmark/` (Issue #18, described below). Corpus integrity and citation-provenance tests validate software behavior; they do not establish benchmark answer correctness.

## Full-corpus benchmark (Issue #18)

| File | Contents |
| --- | --- |
| `data/benchmark/questions.csv` | 65 questions with scope, answerability, expected answer, companies, fiscal years, document IDs, source URLs, splits, evidence status and review fields |
| `data/benchmark/gold_evidence.csv` | 142 evidence passages with document, section and chunk IDs, character offsets, quote and relevance |

| | simple | multi_source | corpus_wide | Total |
| --- | --- | --- | --- | --- |
| Questions | 25 | 23 | 17 | 65 |
| dev / heldout | 16 / 9 | 16 / 7 | 12 / 5 | 44 / 21 |
| Unanswerable | 3 | 1 | 2 | 6 |

All 25 companies and fiscal years 2022 to 2024 appear in the gold evidence. Question types include single-filing facts, multi-company comparisons, multi-year comparisons, two-section questions within one filing, and corpus-wide investigations.

**Construction.** Questions were drafted with LLM assistance and checked against the processed corpus. Twenty-two were reused from the earlier pilot set after revalidation against full-v1 (`source = reused:<old id>`); pilot answers that changed with 25 companies were rewritten or dropped. Every quote was located by exact normalized match in the processed sections, and the build fails if any quote is not found or no chunk fully contains it. Retrieval model outputs were not used to create gold evidence.

**Labeling guidelines.**

- `simple`: one filing (one company, one fiscal year) answers the question. A prior-year comparison stated inside that filing stays `simple`.
- `multi_source`: the question names two or more filings or sections, for example two companies, two fiscal years reported in separate filings, or two sections of one filing.
- `corpus_wide`: the set of relevant filers is left open ("who", "which filers", "does anyone"), even when limited to a sector. Some corpus-wide questions deliberately avoid "companies" and "collection" to test lexical shortcuts.
- Label the wording, not the size of the corpus, and keep scope separate from answerability.
- Fiscal years: the manifest `fiscal_year` is the calendar year in which the fiscal period ends. Company naming can differ (Home Depot calls the year ended January 28, 2024 "fiscal 2023"), so questions state the company's own wording or the period-end date.
- Mentions are not relationships: a filer that names a company only as a competitor, investor or auditor location does not count as a supplier or headquarters answer. Such passages are recorded with `relevance = related`.
- Unanswerable questions cover years outside the corpus, companies outside the corpus, and related-only cases where the filing reports a nearby figure but not the one asked for.

**Additional fields.** Besides the fields required below, `questions.csv` stores `question`, `question_type`, `tickers`, `fiscal_years`, `source_urls`, `split` (router split, `train`/`eval`), `evidence_groups`, `review_status`, `reviewer_notes`, `source` and `notes`. `gold_evidence.csv` also stores `ticker` and `fiscal_year`. One evidence group corresponds to one required piece of evidence; corpus-wide questions use one group per qualifying company. `tickers` and `fiscal_years` list the filings that contain gold evidence. For `corpus_wide` questions these are the answer companies, so they must not be used as retrieval filters for those questions.

**Splits.** `Code/scripts/make_splits.py --eval-fraction 0.3 --seed 42` assigns whole template groups within each scope. Router `eval` questions are `heldout` and router `train` questions are `dev`, so routers are never scored on training questions and no `template_id` appears in both splits.

**Review.** All 65 questions and their evidence were checked against the original SEC filings (`quote_verified = true`, `review_status = approved`). A second review pass found problems in an earlier draft, mostly corpus-wide answers whose keyword searches missed differently worded passages (for example Intel naming TSMC as a manufacturer in its risk factors, and ExxonMobil reporting headcount "in thousands"). These were corrected before approval.

```bash
PYTHONPATH=Code/src python Code/scripts/validate_benchmark.py --benchmark data/benchmark/questions.csv --gold data/benchmark/gold_evidence.csv --processed-dir data/processed/full-v1
```

Validation passes with 44/44 dev and 21/21 heldout questions verified.

## Components and data requirements

| File | Purpose |
| --- | --- |
| `Code/src/evidenceroute/evaluation/benchmark.py` | CSV loading, label and split validation, evidence grouping and human-review coverage |
| `Code/src/evidenceroute/evaluation/gold.py` | Quote normalization, location with original section offsets, and fully containing chunk lookup |
| `Code/src/evidenceroute/evaluation/metrics.py` | Evidence-group recall, supporting-chunk precision, reciprocal rank and full coverage at K |
| `Code/scripts/validate_benchmark.py` | Validates explicitly supplied annotation files against the canonical manifest; optionally checks chunk-ID membership in processed data |
| `Code/scripts/remap_gold_evidence.py` | Recomputes locations and chunk IDs from supplied quotes against processed sections and chunks |
| `Code/tests/test_benchmark.py` | Offline tests of metrics, quote matching, containment, label validation, template leakage and evidence-group rules |

Prepare question and evidence CSVs from reviewed original SEC filings, using the canonical manifest's document IDs and URLs. These files are annotations of `data/processed/full-v1/`, not a second dataset mode. The utilities expect these fields:

| Input | Fields |
| --- | --- |
| Questions | `question_id`, `scope`, `answerable`, `eval_split`, `router_split`, `template_id`, `document_ids`, `expected_answer`, `gold_evidence_status`, `quote_verified`; retain the question text for evaluation |
| Evidence | `question_id`, `evidence_group`, `document_id`, `section_id`, `chunk_ids`, `source_url`, `quote`, `relevance`, `mapping_status`, `char_start`, `char_end`, `quote_verified` |

`scope` is `simple`, `multi_source` or `corpus_wide`; `answerable` is `true`, `false` or `pending`. Use `eval_split=dev` for development and tuning and `heldout` for final reporting. Router `eval` questions must be held out. Separate multiple document IDs or chunk IDs with semicolons. `relevance` distinguishes `supporting` evidence from `related` passages that do not answer the question. One evidence group represents one required piece of evidence; overlapping chunks containing the same quote are alternative IDs in that group.

Question evidence statuses are `complete`, `incomplete_section_not_processed`, `none`, `related_only` and `pending_annotation`. `complete` requires mapped supporting evidence and answerability; `multi_source` additionally requires at least two supporting groups. `none` and `related_only` require an unanswerable label, and related-only questions must not have supporting groups. Item 1C is extracted where present; missing evidence should be investigated against the actual filing and processed sections rather than assumed unavailable.

## Validation and remapping

```bash
# Check labels, splits, evidence consistency, manifest provenance and chunk IDs.
PYTHONPATH=Code/src python Code/scripts/validate_benchmark.py --benchmark /path/to/questions.csv --gold /path/to/evidence.csv --processed-dir data/processed/full-v1

# Recompute evidence locations after processing; this rewrites the supplied CSV.
PYTHONPATH=Code/src python Code/scripts/remap_gold_evidence.py --gold /path/to/evidence.csv --processed-dir data/processed/full-v1

# Offline utility tests; these do not require an annotated benchmark or an LLM.
PYTHONPATH=Code/src python -m pytest Code/tests/test_benchmark.py -q
```

The validator checks duplicate question IDs, allowed labels, nonempty expected answers, manifest document membership, matching source URLs for mapped evidence, template leakage across dev/heldout, and consistency between evidence status and supporting groups. With `--processed-dir`, every mapped gold chunk ID must exist in the canonical chunks. It also reports `quote_verified` coverage by split, excluding questions whose answerability is still pending.

Quotes are the remapper's source of truth. For rows marked `mapped` or `section_not_processed`, it searches the recorded section first, then other sections of the same filing. Matching normalizes whitespace, curly quotes and table separators while retaining offsets into the original section text. It records every chunk in that section that fully contains the quote. Missing previously mapped quotes are reported with a nonzero exit, but the supplied CSV is still rewritten, so review its diff and rerun validation. Check for unmapped quotes and empty chunk-ID lists; do not infer verification merely from a successful remap.

## Retrieval metrics and interpretation

`gold_groups` includes supporting chunk IDs only. For each question with complete supporting evidence, score ranked chunk IDs at K (for example K=5 and K=10), then report overall and per-scope aggregates:

- **Recall@K (group level)**: fraction of required evidence groups with at least one chunk in the top K. Overlapping chunks from one quote cannot inflate the number of groups found. Recall without any gold groups raises `ValueError`.
- **Precision@K**: number of relevant supporting chunks in the top K divided by K; returning fewer results does not reduce the denominator.
- **Reciprocal rank@K**: `1 / rank` of the first relevant chunk within the top K, or zero if none is found. Average per-question reciprocal ranks to obtain MRR@K.
- **Full coverage@K**: whether every required group is found. Average these booleans to report the share of questions with complete retrieved evidence.

Answer evaluation also needs factual correctness, completeness, evidence support and citation validity. Track correct abstentions on unanswerable questions, false answers on unanswerable questions, and incorrect abstentions on answerable questions separately. Routing reports should include accuracy, macro F1, per-class precision/recall and confusion matrices; a correct scope label does not establish the best strategy for cost or answer quality.

## End-to-end strategy evaluation (Issue #25)

Status: Standard RAG and Agentic RAG (#21) and RLM (#28) are on `main`, and the adapters match their merged output formats. The routed system (#24) is not on `main` yet. No live results exist yet; the tables below this section are still to be produced.

### Pipeline

```
strategy run -> adapter -> StrategyRecord (records.jsonl) -> judge (judgments.jsonl) -> score_strategies.py -> summary.{json,md}
```

| File | Purpose |
| --- | --- |
| `evaluation/strategy_records.py` | `StrategyRecord`: one system's output for one question, stored as JSON Lines |
| `evaluation/strategy_adapters.py` | Converts Standard RAG, Agentic RAG and RLM output into records; rule-based abstention flag |
| `evaluation/judge.py` | Fixed judge prompts, cached judgments, Cohen's kappa against human grades, offline `MockJudge` |
| `evaluation/strategy_scoring.py` | Per-question scores, summaries by split, system and scope, routing gap, coverage checks |
| `evaluation/companies.py` | Company aliases for the 25 filers |
| `evaluation/resources/corpus_wide_answer_sets.csv` | Qualifying and distractor companies per answerable corpus-wide question (reviewed 2026-12-07; for q063 the pending Chevron deal counts, because the question asks about pending deals) |
| `scripts/run_strategy_eval.py` | Runs one strategy over benchmark questions and appends records; resumable. RLM runs go through `scripts/rlm.py` and are converted from `report.json` |
| `scripts/make_mock_strategy_outputs.py` | Synthetic records for testing only; never report them as results |
| `scripts/judge_strategies.py` | Judges records not yet in the cache (`--judge mock` offline; `--judge claude` uses the shared `ClaudeClient`) |
| `scripts/score_strategies.py` | Scores cached records and judgments; makes no API calls |

Records store no question labels. The scorer joins split, scope, answerability and gold evidence from `data/benchmark/`, so a record cannot carry a stale label. Records are unique per `(run_id, system, question_id)`.

### Systems

`rag`, `agentic` and `rlm` are forced strategies. `routed_predicted` uses the router's scope; `routed_oracle` uses the true scope with the same strategy mapping. Routed records carry the router label, confidence, chosen strategy and fallback reason. The scorer reports whether every system answered the same questions with a single retrieval configuration.

### Metrics

| Group | Metric | Definition |
| --- | --- | --- |
| Evidence | `cited_recall`, `cited_full_coverage` | Recall and full coverage over the chunks the answer cites (order ignored); comparable across strategies |
| Evidence | `retrieved_recall_at_{5,10}`, `mrr_at_10` | Only for strategies with one ranked list (Standard RAG); reported as n/a for multi-step strategies rather than imposing a ranking |
| Evidence | `retrieved_recall_all`, `retrieved_full_coverage_all` | Over every chunk a strategy retrieved or assessed |
| Citations | `citation_validity` | Share of cited chunk IDs that exist in `chunks.parquet` |
| Citations | `citation_gold_rate` | Share of cited chunks that are gold supporting chunks (a lower bound on support) |
| Citations | `citation_support` | Share of valid cited chunks the judge says support a claim in the answer |
| Answer | `correctness_score` | Judge label against `expected_answer`: correct 1, partially correct 0.5, incorrect 0 |
| Answer | `completeness` | Corpus-wide answerable questions: share of qualifying companies the answer claims; `distractors_claimed` counts listed non-qualifying companies |
| Abstention | `unanswerable_handled`, `correct_abstention`, `false_abstention` | Unanswerable questions handled well (declined, or judged correct for saying with evidence that the figure is not disclosed); strict abstention rate on unanswerable questions; abstention rate on answerable questions |
| Cost | latency, LLM calls, tokens | Mean and median per question; `usage_complete_rate` shows how often a strategy reported full token usage |

All evidence metrics call `evaluation/metrics.py`. Gold evidence uses rows with `mapping_status=mapped` and `quote_verified=true` for answerable questions whose `gold_evidence_status` is `complete` (59 questions). Unanswerable questions count only for abstention and correctness.

Completeness uses the judge's `companies_claimed`. Without judge output it falls back to companies named in the answer, which is an upper bound because an answer can name a company to exclude it. The `tickers` column is not used as the qualifying set: for several corpus-wide questions it also lists contrast companies (for example Pfizer in q055, Visa in q059, Goldman Sachs in q061).

### Validity rules

- Runners record any metadata filters they pass to a strategy in `runner_filters`. A corpus-wide record with ticker or fiscal-year filters is reported as a validity violation.
- Tune on `dev` only; report `heldout` separately (the scorer always splits by `eval_split`).
- Raw strategy traces stay out of Git; records, judgments and summaries are small enough to commit.

### Judge

The judge is Claude Sonnet 4.5 on Bedrock (`us.anthropic.claude-sonnet-4-5-20250929-v1:0`). Prompts are `ANSWER_PROMPT` (version `v2`: `abstained` means a full refusal, not a partial answer) and `CITATION_PROMPT` (version `v1`) in `evaluation/judge.py`; answers judged under an older prompt version are re-judged; every judgment stores the prompt version and the SHA-256 of the exact prompt text. Agreement with a human-graded sample is read from a CSV with columns `run_id, system, question_id, correctness` and reported as exact agreement and Cohen's kappa.

### Commands (offline dry run)

```bash
export PYTHONPATH=Code/src
python Code/scripts/make_mock_strategy_outputs.py --output /tmp/er_mock/records.jsonl
python Code/scripts/judge_strategies.py --judge mock --records /tmp/er_mock/records.jsonl --cache /tmp/er_mock/judgments.jsonl
python Code/scripts/score_strategies.py --records /tmp/er_mock/records.jsonl --judgments /tmp/er_mock/judgments.jsonl --output-dir /tmp/er_mock/out
python -m pytest Code/tests/test_strategy_evaluation.py
```

### Running live

`scripts/run_strategy_eval.py --provider claude` always calls Claude through Bedrock (it never falls back to the Anthropic API), with a 4,096-token output cap (the setting #21's live Agentic validation needed) and a 150 s request timeout. Run one strategy at a time: the embedded Qdrant index allows one process. RLM gets `--index-path` pointing at the same per-model dense index that Standard and Agentic RAG use, because `rlm.py` otherwise looks for an index directly under `data/indexes/full-v1/`. RLM's preset follows the question scope (`standard` for simple and multi-source, `corpus` for corpus-wide).

Comparison caveats to report with the results: RLM runs its own claim check (`rlm/verify.py`) and removes unsupported text before publishing, which Standard and Agentic RAG do not; and the strategies see different evidence budgets (Standard RAG top 5, Agentic top 5 per task, RLM 9 passages per call).

### Known limitations of the strategy outputs (as merged on `main`, 2026-12-03)

- Standard RAG and Agentic RAG replace an answer with the abstention message when a citation ID is invalid (`unsupported`). Those cases count as abstentions with status `unsupported`, so false abstention partly reflects citation failures; report both.
- Standard RAG keeps only citations that were retrieved, so its `citation_validity` is 1 by construction.
- RLM records are built from the run's `report.json` (`from_rlm_report`), so saved runs can be converted without rerunning. Its retrieved IDs are the chunks the recursive analysis read (`inspected_evidence_ids`), not a ranked list, so ranked retrieval metrics do not apply to RLM. A run stopped by a budget keeps its partial answer and gets status `incomplete_<reason>`.
- Shared retrieval configuration for the comparison: hybrid retrieval plus `bge-reranker-base` over 20 candidates for every strategy (Standard and Agentic RAG: `--retrieval hybrid-rerank --rerank-candidates 20`; RLM: its default). The reranker gain in [retrieval](retrieval.md) was measured at 50 candidates. Each record stores `retrieval_config`, so a no-rerank ablation can be added later.

### Results (2026-12-07)

Every figure below is read from `Code/results/strategy_eval/<run>/scores/summary.md`, `verification.summary.json` and `verification.jsonl`. Correctness score counts correct as 1, partially correct as 0.5 and incorrect as 0. All systems use `hybrid-rerank@20` and answered the same questions; no validity violations were reported.

Runs:

- `main-v2` (dev, 44 questions). Standard and Agentic RAG records are reused from `main-v1` (their `run_id` is `main-v1`); RLM was rerun after the #37 fixes. `routed_oracle` is built from these records.
- `heldout-v1` (heldout, 21 questions). Run once, after every dev decision (retrieval config, judge prompt v2, RLM fixes) was fixed. `routed_predicted` uses the LogReg router trained on the 44 dev questions, so it is reported on heldout only.
- `main-v1` (dev) keeps the RLM run from before #37 for reference. `ablation-rag50` (dev) reruns Standard RAG with 50 rerank candidates.

#### Answer quality

| System | Dev correctness (n=44) | Heldout correctness (n=21) | Heldout fully correct |
|---|---|---|---|
| Standard RAG | 0.602 | 0.762 | 0.619 |
| Agentic RAG | 0.852 | 0.810 | 0.714 |
| RLM | 0.943 | 0.905 | 0.857 |
| Routed (oracle scope) | 0.886 | 0.857 | 0.810 |
| Routed (predicted scope) | n/a | 0.857 | 0.810 |

By scope on heldout, Standard RAG and Agentic RAG both score 0.889 on simple questions, Agentic RAG and RLM both score 0.857 on multi-source questions, and RLM leads on simple (1.000) and corpus-wide (0.800, tied with Standard RAG) questions. On dev, Standard RAG falls to 0.531 on multi-source and 0.375 on corpus-wide questions. RLM's dev score before #37 was 0.784.

Every system handled every unanswerable question (`unanswerable_handled` 1.0 on both splits). Strict `correct_abstention` is lower for some systems because an evidence-backed "not disclosed" answer is not a refusal.

#### Paired differences in correctness

Mean per-question difference, 95% bootstrap interval (10,000 resamples of questions, seed 0) and a two-sided sign test on questions where the two systems differ.

| Comparison | Dev | Heldout |
|---|---|---|
| RLM minus Agentic | +0.091 [+0.011, +0.182], 8 wins / 2 losses, p = 0.11 | +0.095 [-0.048, +0.262], 4 / 2, p = 0.69 |
| RLM minus Standard RAG | +0.341 [+0.227, +0.455], 22 / 0, p < 0.001 | +0.143 [-0.024, +0.310], 6 / 2, p = 0.29 |
| Agentic minus Standard RAG | +0.250 [+0.159, +0.352], 18 / 0, p < 0.001 | +0.048 [-0.119, +0.214], 4 / 2, p = 0.69 |

On dev, both iterative strategies clearly beat Standard RAG. On heldout the ordering is the same, but no pairwise difference is significant at n = 21.

#### Routing

The LogReg router labels 18 of 21 heldout questions correctly (0.857; misrouted: q008, q041, q050). Predicted routing matches oracle routing on correctness (0.857 vs 0.857; paired difference 0.000 [-0.071, +0.071]) and uses 24% fewer tokens (38,178 vs 50,280 per question) and 26% less mean latency (62 s vs 84 s), The misroutes cancel out on correctness: q041 (multi-source, sent to Standard RAG) gained half a point and q050 (corpus-wide, sent to Agentic RAG instead of RLM) lost half a point, while q008 (simple, sent to Agentic RAG) scored the same. Almost all of the saving comes from q050, whose RLM run used about 255,000 tokens. Routing does not beat always using RLM on correctness (heldout 0.857 vs 0.905; difference -0.048 [-0.190, +0.071]; dev oracle minus RLM -0.057 [-0.114, -0.011]), but it costs about a third fewer tokens than RLM (38,178 vs 58,467) and its median latency is 5.5 s against RLM's 32.3 s.

#### Cost and latency (heldout, per question)

| System | LLM calls | Tokens | Mean latency (s) | Median latency (s) |
|---|---|---|---|---|
| Standard RAG | 1.0 | 2,826 | 4.9 | 4.9 |
| Agentic RAG | 1.9 | 4,303 | 9.1 | 8.5 |
| RLM | 13.1 | 58,467 | 101.1 | 32.3 |
| Routed (predicted) | 8.2 | 38,178 | 62.4 | 5.5 |

RLM corpus-wide questions average 326 s on heldout. Bedrock spend for RLM generation was $11.19 on dev (`main-v2`) and $5.58 on heldout.

#### Claim verification (#30)

Per-citation support judging was skipped in these runs (`judge_strategies.py --no-citations`, except Standard RAG on dev), so citation validity is reported from the records and support comes from the claim verifier. `scripts/verify_strategies.py` runs the claim verifier (`VERIFIER_VERSION` 0.2.0) on each answer, checking every claim against its cited chunks and the strategy's own retrieved evidence. Rates below are over cited claims the verifier checked.

| System | Heldout cited claims | Supported | Unsupported | Dev cited claims | Supported | Unsupported |
|---|---|---|---|---|---|---|
| Standard RAG | 37 | 0.92 | 0.03 | 107 | 0.84 | 0.07 |
| Agentic RAG | 73 | 0.92 | 0.01 | 194 | 0.90 | 0.02 |
| RLM | 160 | 0.74 | 0.06 | 493 | 0.80 | 0.03 |

RLM writes far more claims per answer (heldout: 316 claims over 21 answers, against 73 for Standard RAG), and about 47% of them carry no citation. Its lower supported rate mostly comes from partially supported and insufficient-evidence claims, not from unsupported ones. Verifier spend: $18.63 (`main-v1`), $13.09 (`main-v2` RLM only; Standard and Agentic RAG reports are reused from `main-v1`), $7.61 (`heldout-v1`).

#### Rerank candidate ablation (dev, Standard RAG)

| Rerank candidates | Correctness | Cited recall | Recall@10 | MRR@10 |
|---|---|---|---|---|
| 20 (used) | 0.602 | 0.498 | 0.498 | 0.470 |
| 50 | 0.648 | 0.547 | 0.547 | 0.511 |

Fifty candidates help modestly. The comparison keeps 20 for every strategy, because RLM issues many retrieval calls per question and the setting was fixed before the heldout run.

#### Judge agreement with human grades

One team member graded a stratified sample of 30 answers (24 heldout and 6 dev, 10 per strategy) against the reference answers. The sample is listed in `human_review/sample_key.json`, and grades are in each run's `human_grades.csv`.

| Sample | n | Exact agreement | Cohen's kappa |
|---|---|---|---|
| All | 30 | 0.900 | 0.80 |
| Heldout | 24 | 0.917 | 0.81 |
| Dev | 6 | 0.833 | 0.71 |

The three disagreements are one step apart in two cases (human correct vs judge partially correct; human partially correct vs judge incorrect) and one unanswerable question where the human marked an RLM answer incorrect for giving no clear top-line answer while the judge accepted it.

#### Error examples

Taken from the judge's rationales for answers it did not mark correct. Question IDs point to `data/benchmark/questions.csv`.

- **Retrieval covers one company of two (Standard RAG, multi-source).** With top-5 passages, Standard RAG often retrieves evidence for only one of the companies and reports the other as not in the evidence: Meta's segments (q040) and AMD's segments (q030) on heldout, and Meta's headcount (q036) and Chevron's headcount (q048) on dev. Its full evidence coverage on dev multi-source questions is 0.067. Agentic RAG, which plans one search per company, fixes most of these.
- **Enumeration over the whole corpus stops early (Standard and Agentic RAG, corpus-wide).** Answers list a subset and present it as complete. Agentic RAG named 2 of 6 companies above 300,000 employees (q057, dev) and called JPMorganChase the largest employer, missing Walmart and Amazon (q058, dev). Standard RAG named Bank of America for the same question.
- **A fact stated in one filing year only.** Intel names TSMC as a manufacturer only in its FY2024 risk factors (q049) and describes its UMC collaboration only in FY2024 (q050). Agentic RAG missed Intel on q049 (Standard RAG found Intel but missed NVIDIA), and both missed Intel on q050. RLM read the Intel filings and still concluded that Intel does not use TSMC, so q049 is RLM's only incorrect heldout answer.
- **RLM synthesis errors with good evidence.** The answer opens with "Four companies" and then lists three (q059, dev). It drops Intel from a range question (q060, dev). It keeps unrequested segments and companies: Caterpillar's Financial Products and All Other (q041), and Pfizer for the NIST framework (q055, dev). A run stopped by the operation limit mentioned NVIDIA's employees in Israel but never gave the count the question asks for (q062, dev).
- **Question read differently from the reference.** For "where do most Costco employees work", Standard RAG and RLM answered "in the United States" while the reference expects "in warehouses and distribution centers" (q010, dev).

#### Reading these results

- Dev was used to make decisions, including the #37 RLM fixes, which were driven by dev failures (q010, q034, q059, q062, q063). Dev RLM numbers are therefore optimistic; heldout is the fair comparison.
- With 21 heldout questions the confidence intervals are wide. The heldout ordering (RLM, then Agentic, then Standard RAG) is consistent with dev but is not significant on its own.
- The judge, the claim verifier and all three generators use Claude Sonnet 4.5, so judge errors may correlate with generator errors. The human sample is the check on this, and it covers 30 answers graded by one person.
- RLM runs its own claim check before publishing and sees more evidence per call (see "Running live"), so the comparison is between full systems, not between retrieval methods alone.

#### Reproducing a run

```bash
export PYTHONPATH=Code/src
R=heldout-v1; S=heldout; D=Code/results/strategy_eval/$R
for s in rag agentic rlm; do
  python Code/scripts/run_strategy_eval.py --strategy $s --run-id $R --split $S --provider claude
done
python Code/scripts/judge_strategies.py --judge claude --no-citations --records $D/{rag,agentic,rlm}.records.jsonl --cache $D/judgments.jsonl
python Code/scripts/make_routed_records.py --run-dir $D --split $S --systems oracle predicted --judgments $D/judgments.jsonl
python Code/scripts/verify_strategies.py --records $D/{rag,agentic,rlm}.records.jsonl --output $D/verification.jsonl --cost-cap-usd 10
python Code/scripts/score_strategies.py --records $D/{rag,agentic,rlm,routed_oracle,routed_predicted}.records.jsonl \
  --judgments $D/judgments.jsonl --human $D/human_grades.csv \
  --chunks data/processed/full-v1/chunks.parquet --split $S --output-dir $D/scores
```

Live runs need AWS credentials for Bedrock in the shell (`export` them yourself; never commit them). Use a new `--run-id` for any new run so existing records and `.rlm-runs/` folders are not overwritten. On dev, drop `predicted` from `--systems`: the LogReg router was trained on dev, and the script refuses in-sample routed records unless `--allow-in-sample` is passed.

## Current limitations

Benchmark-specific limits: corpus-wide absence claims were checked by keyword and phrase search over all 75 filings plus human review, which can still miss unusual wording; 65 questions give wide confidence intervals; Item 1C cross-references (JPMorganChase, Bank of America, Goldman Sachs FY2023) are counted as present; and question wording comes from a limited set of patterns, so it is less varied than real user questions.


The validator checks structure, references and chunk-ID existence; it does not verify quote text at the recorded offsets, prove that a chunk supports an answer, establish completeness across 75 filings, or perform factual answer grading. Review quotes against original HTML, confirm their offsets and containing chunks, and assess negative facts against the entire corpus before marking annotations verified. Remapping preserves human verification flags and never establishes them automatically.

The metrics are callable utilities, not a complete live evaluation runner or an automated factual judge. Standard RAG checks citation provenance and reports factual verification as `not_checked`. The RAG demo uses a mock LLM and actual canonical chunks; it is an integration demonstration, not an evaluation result. Review data quality, template leakage and human agreement before interpreting any future full-corpus benchmark scores.
