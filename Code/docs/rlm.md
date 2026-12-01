# RLM-inspired SEC research

EvidenceRoute's third strategy is **RLM-inspired recursive long-context processing**. Python exposes a read-only corpus through bounded operations and schedules model calls. Claude Sonnet 4.5 interprets the question, answers smaller research questions over original SEC passages, and synthesizes the resulting local answers. The model receives a filing catalog and scoped evidence windows. It runs no arbitrary code or open-ended tool loop. [GitHub issue #16](https://github.com/ibrahimhamza01/EvidenceRoute/issues/16)

## Execution

1. **Plan and assign.** A planning call sees company names, fiscal years, SEC Items, and exact filing IDs. The host resolves the question and plan against the canonical manifest. Explicit company, year, and Item restrictions bind research. The host groups consecutive years for each company and visits each assignment before optional follow-ups. A low partition limit packs companies into fewer groups and may require multiple batches.
2. **Read and answer locally.** Broad runs start with one planned search per eligible filing. Focused runs can use additional planned queries. Search uses the existing BM25 or hybrid retriever, with the existing optional cross-encoder. Passage selection interleaves filings and admits exact row and heading matches, adjacent table context, and ranked passages. Each assignment returns a few cited paragraphs in an ordered JSON `findings` array. Its objective names the assigned issuers and directs the model to apply the original question and criteria within those filings. The root compares across assignments. `unresolved` records material gaps, and `follow_ups` can request scoped searches or nearby chunks.
3. **Reinvestigate.** The host traverses requested follow-ups breadth first. Each call gets the latest local answer with its source aliases, the current gaps, and new passages. A child adds new findings or supersedes a prior finding with a complete correction that cites its original evidence. Narrow continuations preserve earlier findings. A child that adds no supported conclusion can continue with a new filing, a different section path, or an uninspected neighboring chunk. Otherwise it returns the open gap to the root. Earlier replies remain available in the task history. Repeated requests are deduplicated, and repeated searches use cached rankings. Broad runs admit one prioritized follow-up per investigator. A child can request a further call within the depth and resource limits.
4. **Consolidate and synthesize.** Local answers go straight to the root when their labeled claims and gaps fit the synthesis packet. Larger packets are consolidated in bounded company batches. Each claim carries its canonical issuer, fiscal year and SEC Item next to the citation aliases. Uncertainty-flagged draft claims stay in the research report. Synthesis receives their limitations and source references, with the relevant excerpts prioritized for checking. Each batch returns compact cited Markdown bullets. Usable summaries replace earlier working conclusions for the filings they cover when this reduces the material headed to synthesis. The report retains the originals. Each synthesis packet can include original chunks for checking selected claims. The root compares periods and companies in one cited view with evidence limitations alongside the conclusions.
5. **Publish and record.** The host resolves short aliases to canonical IDs and rejects substantive units with unavailable citations. Complete cited units can survive a truncated reply and are labeled partial. If synthesis or recovery yields no usable unit, the fallback gives up to four local conclusions within 2,200 characters, plus coverage. Full findings and model history remain in the report and trace.

An investigation finding contains a `claim`, `evidence_ids`, optional `uncertainty`, and optional `calculation`. The host checks supplied operands against cited passages and checks arithmetic. Claude handles reporting scope, interpretation, conflicts, and the distinction between management explanations and inference. Each retained reference resolves to an original chunk with company, fiscal year, filing, SEC Item, offsets, and SEC URL.

## Coverage and limits

The corpus view reads the 75 canonical filings, 416 sections, and 24,766 chunks from the manifest and Parquet artifacts. It exposes filing metadata, section and chunk lookup, scoped search, and adjacent-chunk access. Reports distinguish assigned, searched, retrieved, analyzed, and cited filings. They include inspected section IDs, distinct analyzed chunks, the eligible chunk denominator, current local gaps, skipped tasks, and synthesis disposition. A search miss or change in excerpt wording cannot establish historical absence or novelty. The workflow reports those cases as insufficient evidence and describes its coverage as sampled.

`ResourceLimits` controls depth, partitions, attempts, searches, tokens, elapsed time, retries, output, and evidence window size. Planning holds room for finalization. As the research scope resolves, the scheduler protects final synthesis, recovery when affordable, and room for intermediate consolidation. The primary pass takes precedence over optional investigations. Stage output allowances and synthesis prompt caps bound context inside the configured limits. Provider calls use a pre-call token estimate and a deadline-aware timeout. Local retrieval is synchronous and checks the deadline between operations, so an in-progress lookup can finish after the deadline. The report counts per-call input estimate and output ceiling mismatches separately from a global token overrun. An input estimate mismatch alone does not make research partial. Transport failures and missing usage are recorded separately, and their input estimate plus output allowance is charged against future admission. The report's token counts and price estimate use provider-reported usage.

A truncated or malformed JSON reply cannot advance an investigation. The provider can retry with a smaller requested response within the available budget. A truncated consolidation can contribute complete cited lines without another provider call. If final Markdown truncates, the reserved retry requests one cited lead and a single compact comparison table. The client retains the captured draft for partial publication if recovery fails. Publication filters incomplete and uncited units. Removed publication text is recorded separately from unresolved research questions. The trace keeps sanitized prompts and original provider text. The report and trace are written separately, including for incomplete research. `verification_status` describes provenance and incompleteness. `not_checked` leaves factual support unverified, and this strategy never reports `supported`. Assessing factual entailment still requires reading the actual passages.

## Reproduce offline

Run from the repository root with the dependencies and canonical artifacts in the [Code quick start](../README.md). Extract the private run archive under `.rlm-runs/corpus-q1/` if needed.

```bash
PYTHONPATH=Code/src HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 \
  python -m pytest Code/tests -q -rs -k 'not test_sentence_transformer_search_preserves_canonical_provenance'
python Code/examples/replay_rlm_synthesis.py .rlm-runs/corpus-q1 \
  --output /tmp/evidenceroute-corpus-q1-recovered
```

The second command recovers the exact archived provider text. It checks delivered passages against the canonical snapshot and the alias map from the final request. It reports zero new provider attempts, tokens, and searches. Choose a fresh output directory. The source report and trace stay intact.

## Owner-operated Sonnet 4.5 gates

Set `BEDROCK_MODEL_ID` to the authorized Claude Sonnet 4.5 model or inference profile, set `BEDROCK_REGION` or `AWS_REGION`, and configure the normal AWS credential chain. Run each paid gate after approving its limits. The research commands use the existing local full-v1 hybrid index and cross-encoder. `--bm25-only` is available for an explicitly lexical run. Gate 1 needs only canonical Parquet and the source archive.

**Gate 1 — fresh synthesis from the saved research**

```bash
AWS_REGION=us-east-1 AWS_DEFAULT_REGION=us-east-1 BEDROCK_REGION=us-east-1 \
BEDROCK_MODEL_ID=us.anthropic.claude-sonnet-4-5-20250929-v1:0 \
python Code/examples/replay_rlm_synthesis.py .rlm-runs/corpus-q1 \
  --output .rlm-runs/repaired-synthesis-q1 --live \
  --max-provider-attempts 6 --max-tokens 65000 --deadline-seconds 360 \
  --request-timeout-seconds 60 --max-retries 1 --max-output-tokens 4000 \
  --input-usd-per-million 3.30 --output-usd-per-million 16.50
```

Four consolidation batches, one final answer, and one recovery attempt fit the attempt envelope. For eight-company batches, consolidation targets roughly 56 prose words per company within 1,800 output tokens. Smaller batches have room for more detail when consolidation is needed. The 4,000-token final call targets up to 1,100 prose words and the reserved table retry targets up to 800. The replay checks report references against the canonical corpus and documented passage delivery. It performs zero new retrieval. Inspect the cross-company answer, verify sample claims against original passages, and compare usage in the new report.

**Gate 2 — frozen end-to-end workflow**

| Run | Question | Attempts / tokens / corpus operations / deadline | Estimated maximum |
| --- | --- | --- | --- |
| `gate2-nii` | How did Bank of America and Goldman Sachs describe the change in net interest income between 2023 and 2024, and what causes did each company give? | 8 / 40,000 / 24 / 240 s | $0.40 |
| `gate2-exclusivity` | How do Pfizer and Johnson & Johnson describe patent expirations or loss of exclusivity in their fiscal 2024 annual reports? | 8 / 40,000 / 24 / 240 s | $0.40 |
| `gate2-repurchase` | Compare Intel and Apple share repurchases in FY2024. Distinguish authorizations from actual repurchases, and explain the funding or capital allocation decisions each disclosed. | 10 / 50,000 / 28 / 300 s | $0.50 |

All three use the existing full-v1 index with hybrid retrieval and 20 rerank candidates, two partitions, up to three queries, one retry, a 60-second request timeout ceiling, and a 2,500-token output ceiling. Use depth two and six passages for the first two runs to match `dev-q1-r2` and `dev-q2`. Use depth three and eight passages for the repurchase comparison, which spans authorization, spending, liquidity and management rationale. Its Intel result can be compared with the Intel portion of `dev-q3-r2`. The estimates use the archived rates of $3.30 per million input tokens and $16.50 per million output tokens and bound the output share by the attempt and per-call output ceilings.

- **Net interest income.** Verify Bank of America's consolidated $56,931 million in 2023 and $56,060 million in 2024. The $871 million decline chiefly reflected higher deposit costs, partly offset by higher asset yields and Global Markets net interest income. Verify Goldman Sachs' consolidated $6,351 million in 2023 and $8,056 million in 2024. Management reported a 27% increase as higher interest income, including from trading assets and investments, outweighed higher interest expense. The consolidated statements and MD&A are in `69d796598e3970f47eecc2fb`, `6a42e5f51c79a08e0f9403a5`, `69e8b0aef315d3688268c48a`, and `11d9de56b22670609c5f649c`.
- **Patent expirations and exclusivity.** Compare Pfizer's market-specific basic patent dates and caveats with Johnson & Johnson's account of actual and anticipated biosimilar competition. Pfizer's Ibrance row gives 2027 in the US and 2028 in major Europe and Japan. Treat dates as disclosed patent dates with any footnotes or extensions, and distinguish them from actual entry. Johnson & Johnson attributed FY2024 Stelara share loss primarily to European biosimilar entrants and expected continued European and US launches in 2025. Check `76be665bbc5cb657f05d8d9f`, the adjacent Pfizer table notes in `8a854899a0f2d7b55c0e94fb`, and `7ce3af6276213571fd1cfdb0`, `55e40390844fdf2551f01be8`, and `4a5bd43d33c7031a780ec7b4`.
- **Repurchase and recursive reinvestigation.** Intel had no FY2024 program purchases, last repurchased under the program in Q1 2021, and had $7.2 billion remaining under a $110 billion authorization. Employee tax withholding is separate. Intel prioritized investment and expected to hold off on buybacks until cash flows improved. Apple authorized a new program up to $110 billion and repurchased approximately $95 billion. Apple described cash and marketable securities, operating cash and debt-market access as general capital-return liquidity. Check `291a825c3be7c7c3b35376ef`, `f2d2493ef3bd7054c60c3580`, `190385f0b2c806d7178230c0`, `b95569d54b178b23b23e0c53`, and `13975fe4e3d0df77053be690`. To pass the recursion check, a depth-two-or-deeper call must address a real gap or conflict, deliver or meaningfully re-examine relevant filing evidence, and contribute to the revised local conclusion and answer. A complete first-pass answer passes content review with recursion unexercised.

Review all three live traces and answers against the filings before Gate 3.

**Gates 3 and 4 — corpus-wide questions**

```bash
run_corpus() {
  python Code/examples/run_rlm_research.py --question-id "$1" --question "$2" \
    --report ".rlm-runs/repaired-$1/report.json" --trace ".rlm-runs/repaired-$1/trace.jsonl" \
    --max-depth 3 --max-partitions 25 --max-provider-attempts 60 \
    --max-corpus-operations 350 --max-tokens 350000 --deadline-seconds 1200 \
    --max-retries 1 --passages 9 --max-queries 3 --aggregate-threshold 8 \
    --max-output-tokens 8000 --request-timeout-seconds 150
}
run_corpus corpus-q1 'Across all companies in the corpus, how did disclosures about supply chain disruptions and mitigation strategies change across fiscal 2022, 2023 and 2024? Identify company-specific examples of worsening, easing or persistent risks, compare the major themes across industries, and distinguish reported changes from insufficient evidence.'
run_corpus cyber-history 'Across all companies in the corpus, which FY2024 Form 10-Ks described cyber risk from third-party service providers? Compare with FY2023 disclosures and distinguish documented changes from insufficient historical evidence.'
```

Gate 3 uses the failed run's ceilings except for the output and timeout settings above (the first run hit the 4,000-token cap and fell back to a table). Request time is reserved for the final calls (`request_timeout_seconds` per reserved call), so a 150 s timeout calls for a deadline of about 1,500 s. The script's own defaults stay at 2,500 tokens and 60 s for the small Gate 2 runs. Gate 4 uses the same ceilings and a different reasoning task. Check company and year coverage, grounded comparisons, final completion, and uncertainty. The archived run used `--input-usd-per-million 3.3 --output-usd-per-million 16.5`. Supply the rates applicable to the approved AWS profile to estimate cost on a new run.

## Observed results and limitations

The archived run at `1cc978f4` assigned and cited 75 filings, analyzed 372 distinct chunks, and recorded 307 findings. Its 25 initial investigations used 225 searches. It completed 20 follow-ups and skipped 99 tasks for budget. Two of seven planned consolidation batches ran. The final input reached 116,270 characters and 28,098 provider-reported input tokens. The first synthesis timed out, and the next reached 4,000 output tokens. The old provider rejected the entire draft, so publication returned 14,227 words. The run recorded 50 provider attempts, 350 corpus operations, 291,401 accounted tokens, 855 seconds, and an estimated $1.78. Usage for the timed-out request was unavailable. Replaying the saved rankings and provider replies at the failed revision reproduced its task records, findings, and published answer exactly.

Offline recovery of the same saved reply retained 40 cited units, 116 canonical chunk IDs, and all 25 companies in about 1,850 words. This is a partial draft. Spot checks confirmed Pfizer's description of broadly normal manufacturing and supplier mitigation, with a reported tornado exception. Amazon's cited FY2023 and FY2024 excerpts show a semiconductor supplier risk in both filings. Those two excerpts leave the first year unresolved. The recovered UnitedHealth claim called shortage language new in FY2024, but a neighboring canonical FY2023 chunk already contains the same warning.

The old branch's 588-test milestone followed failures spanning requirement compilation, scoped passage delivery, tool truncation, and checkpoint counters. Its documented full-corpus novelty experiment recorded about 1.12 million tokens across research and review while leaving all 25 novelty conclusions unresolved. The original engineering record remains available in that branch's Git history.

The offline suite recorded 231 passed, including 42 RLM tests. Seventeen original-filing tests skipped for missing raw HTML, and two reranker tests skipped for missing MiniLM weights. The command excludes one existing full-corpus SentenceTransformer embedding rebuild test. A CLI smoke run exercised the cached BGE dense model, the cached BGE reranker, a copy of the existing index, and a scripted provider response with a canonical citation. The RLM suite covers all 75 filings, recursive revision, synthesis, and archived truncation recovery. The first live Gate 1 replay used 42,853 recorded tokens in six attempts and zero searches, at an estimated $0.323469. All four aggregation replies were Markdown and failed the former JSON contract. Both final attempts truncated. The targeted consolidation and final-format changes have been checked offline with the recorded replies. Fresh live acceptance and generalization remain open. Bounded retrieval may miss important evidence, reservations use estimates, and incomplete input can produce incomplete conclusions even with valid citations.

Gate 1 round two (`gate1-r2-20261201T004649Z-TdR2OE`) was an **operational pass with qualified research-quality acceptance**. All four consolidation calls completed and were accepted. The first final request timed out and the alternative-format retry completed normally at 2,540 output tokens. Publication filtered an uncited opening. The roughly 1,417-word answer represented all 25 companies with 114 canonical citations. The run recorded 27,510 tokens, a 15,786-token reservation for unknown timeout usage, an estimated $0.171435 excluding that usage, 140.68 seconds, and zero new corpus operations. Deere's FY2024 stabilization and mitigation findings were outside the final context, and the incomplete source research and sampled excerpts limit historical comparisons. Gate 2 tests fresh research through the frozen workflow.

Gate 2 round one was operationally successful with research-quality acceptance still open. All 14 calls reached normal completion. NII used 20,743 tokens, five attempts, 15 corpus operations, and $0.111497. Exclusivity used 10,705 tokens, four attempts, six operations, and $0.061793. Repurchases used 17,165 tokens, five attempts, six operations, and $0.092549. Recorded-response replay reproduced each published answer. Gate 2 corrections scope investigator objectives, retain established conclusions across narrow follow-ups, label issuer and period beside each synthesis claim, and bypass aggregation when the packet fits. The same rerun ceilings apply. Fresh outputs require review before Gate 3.

Gate 2 round two completed all 19 provider requests and all three final syntheses. No provider errors, timeouts, truncations, malformed responses, global token overruns, unknown usage, or publication removals occurred. NII used six attempts, 22,055 tokens, 19 corpus operations, 48.99 seconds, and $0.110824. Exclusivity used seven attempts, 28,999 tokens, 15 operations, 71.74 seconds, and $0.180480. Repurchases used six attempts, 28,304 tokens, 12 operations, 51.61 seconds, and $0.143326. The combined reported cost was $0.434630.

**Exclusivity passed its agreed core content criteria.** The investigation delivered Pfizer's patent table and qualifying passages, and Johnson & Johnson's Stelara discussion. The answer correctly reported Ibrance's regional dates and distinguished the FY2024 European share loss from the FY2025 launch outlook. The trace demonstrates useful scoped reinvestigation. Coverage was sampled, and secondary questions such as quantified revenue impact and mitigation remain limited. The next paid checks are NII and repurchases under their original ceilings. Inspect those two fresh outputs before Gate 3.

## Section preferences and widening

The planner's `section_ids` are preferences. Only Items named in the question are binding (`scope.explicit_section_ids`). The Gate 2 repurchase run (`gate2-repurchase-r3-20261201T020113Z-EYJDtv`) searched only Items 7 and 8 for Apple and Intel. The answer therefore missed Item 5 repurchase and authorization disclosure. The prior fallback fired only on empty evidence, so partial evidence from the wrong sections was never widened.

When no section is named, a depth-1 investigation now also runs its first query on each assigned filing without a section filter. It interleaves those passages with the preferred-section passages in the same `passages_per_call` window. Widening needs spare corpus operations after reserving one search for every filing not yet searched. A section named in the question stays a hard limit, and follow-ups are unchanged.

Cost: widening adds one search per filing. On a 75-filing run under the Gate 3 ceiling of 350 operations, that is 75 more (75 to 150 in `test_widening_is_limited_by_run_size_and_spare_budget`), which takes 21% of the budget from follow-ups. To avoid that, a run with more than six filings in scope (`_WIDEN_MAX_FILINGS`) widens only when the preferred sections return nothing. Small comparisons such as Intel vs Apple always widen, at a cost of two operations.

The synthesis prompt also says to attribute a funding source or cause only when a cited passage states it. Otherwise the answer should say that the filing gives general liquidity disclosure only.

## Remaining limitations

- Coverage is sampled. The repurchase run's evidence was 34 of 480 eligible chunks, and the Coverage line reports this on every answer.
- A search miss is not evidence of absence or novelty. Historical comparisons need excerpts from each period.
- Apple's funding attribution in the r3 answer (commercial paper and securities sales funding repurchases) went beyond what the cited passages state. The new prompt sentence targets this and has not yet been checked live.
- Widening is validated only offline. Re-run Gate 2 repurchase live and review it against the filings before Gate 3.

## Gate 3 results (`.rlm-runs/repaired-corpus-q1`)

Gate 3 ran the corpus-wide supply-chain question under the original ceilings (350 operations, 350,000 tokens, 60 s request timeout). It recorded `verification_status=partial`, 54 provider attempts, 299,397 tokens, 238 corpus operations, 725 seconds and an estimated $1.65. All 75 filings were reviewed and cited. The published table has 24 of 25 companies.

**Final synthesis did not time out.** Four aggregation calls took 3.7–9.5 s and were accepted. The first final call (9,563 input tokens) stopped at `max_tokens` after 4,000 output tokens in 48.8 s. The reserved retry then produced the compact table in 40.9 s (3,414 output tokens, `end_turn`). The report lists no errors and no unknown usage. Output ran at about 82 tokens per second in both calls. A 4,000-token final therefore needs about 49 s, close to the 60 s limit. Use `--request-timeout-seconds 90` for 4,000-token final calls and keep 60 s for investigation calls.

**JPMorgan was omitted by the model, not by a cap.** JPM's chunks (`E55`–`E58`) and one conclusion reached the final packet and consolidation batch `agg-1-1`. The truncated prose draft covered JPM. The compact-table retry returned 24 rows without JPM, and publication kept those 24 rows. The packet's only JPM conclusion was a non-disclosure claim. Its two positive findings (FY2023 climate-related supply chain wording and FY2024 third-party risk) were among the 16 of 42 conclusions the packet builder omitted. This is a size trade-off and a weakness of the one-row-per-source recovery format. No code was changed.

## Gate 3 limitations

- Coverage is sampled: 383 of 24,766 eligible chunks. The Coverage line says so, but company and year claims still rest on those excerpts.
- Deere FY2024 and UnitedHealth FY2023 are thin. The Deere row reports FY2022 and FY2023 only, and the UnitedHealth row skips FY2023.
- The answer states absences from sampled excerpts, for example that Visa's FY2023 filing "contained no disclosures" and that JPMorgan's filings "do not contain explicit disclosures". Excerpts that did not show a disclosure do not prove the filing lacks it. Both the investigation and synthesis prompts now say: never state that a filing lacks a disclosure; say the reviewed excerpts did not show it. This has been tested offline only.
- The compact-table recovery format can drop a source, as it did for JPMorgan. Publication also removed the uncited lead paragraph, so the published answer starts with the table.
- A re-run of Gate 3 is needed to confirm the prompt change and the section widening.

## Reliability, scope and reporting changes

- **Timed-out investigations.** A retryable `aws_timeout` retries with half the output request (floor 512 tokens). A depth-1 investigation that still fails with a retryable error and leaves its filings unanalyzed is re-queued once as `<id>.r1`, ahead of optional follow-ups. In `repaired-corpus-q1-r2` the Exxon calls failed after 1.6–8.7 s, not at the 150 s limit, so the trace cannot show whether a smaller request would have helped. The re-queue is what would have recovered Exxon.
- **Absence wording.** Publication rewrites filing-level absence phrasing ("does not contain", "did not disclose", "contained/provided no", "no disclosure", "not present in", "not mentioned in", "absent from") to "did not show, in the reviewed excerpts,". It leaves sentences that already mention excerpts, and sentences whose cited passage states the absence itself (for example Item 1C "Not applicable").
- **Out-of-corpus questions.** The planner lists the fiscal years whose reported data the question needs. A year that is only mentioned (a 2025 outlook inside FY2024 filings) does not abstain. If every requested year or company is outside the corpus the answer is "Insufficient evidence" after the one planning call. If part is outside, the answer starts with an "Outside the corpus" line and covers the rest. A question that names only an out-of-corpus year and gets no fiscal years from the planner still abstains.
- **`coverage_status`.** The report and the coverage note carry `coverage_status` (`complete` or `partial`) with reasons. `complete` means no stop, no skipped or failed investigation, every assigned filing analyzed, nothing outside the corpus, and a complete synthesis. `verification_status` is unchanged and still does not mean the facts were verified.
- **Progress.** `run_rlm_research.py` prints one line per plan, investigation, aggregation and answer call to stderr: stage, task, companies and fiscal years, call seconds, elapsed seconds, running tokens. The coverage note names companies and fiscal years instead of document IDs.

## First-pass sizing

Before the first pass, `_size_first_pass` estimates one investigation call as prompt overhead, plus passages at the mean chunk size of the assigned filings, plus the investigation output cap. All first-pass calls must fit in the tokens left after one final answer is reserved. If they do not, passages per first-pass call shrink one at a time, down to a floor of three. The aggregation reserve and the optional second final slot use the same per-call cost, so they take only what the first pass leaves. Follow-ups keep the configured passage count and run on the remainder. `report["first_pass"]` records the task count, requested and chosen passages, estimated input per call, `fits` and `reduced`.

This replaced a fixed 2,300-token floor per task. In the first q058 run the floor let the run reserve about 62k tokens for four aggregation slots and two final slots. Those aggregation slots never ran. The first-pass calls cost about 5,500 actual input tokens each, so the last two companies (Walmart and Exxon) were refused at 0.0 s with `synthesis_reserved`.

Ranking, superlative and threshold questions now ask the final answer to begin with a table of reported values sorted by value, each row ending with its evidence marker. Publication removes uncited table rows, and the q058 run showed this: the model's table had no markers, so every row and the lead-in were dropped. Publication also collapses the blank lines that removed lines leave behind.

## Live results after the repairs

Model Claude Sonnet 4.5 on Bedrock, hybrid retrieval with cross-encoder. Cost uses $3.30 and $16.50 per million input and output tokens. `partial` is the coverage status, which is separate from `verification_status` (still `not_checked` or `unsupported`; facts are not verified).

| Run | Attempts | Tokens | Est. cost | Time | Result | Note |
| --- | ---: | ---: | ---: | ---: | --- | --- |
| Gate 1 replay r2 (`gate1-r2`) | 6 | 27,510 | $0.17 | 141 s | completed | Fresh synthesis from saved research, zero searches. |
| Gate 2 net interest income (`gate2-nii-r3`) | 7 | 28,891 | $0.15 | 56 s | completed | Bank of America and Goldman Sachs, 23 corpus operations. |
| Gate 2 exclusivity (`gate2-exclusivity-r2`) | 7 | 28,999 | $0.18 | 72 s | completed | Stopped with `synthesis_reserved` after the analysis. |
| Gate 2 repurchase (`gate2-repurchase-r4`) | 8 | 39,210 | $0.21 | 74 s | completed | Intel and Apple; stopped with `synthesis_reserved`. |
| Gate 3 `corpus-q1` (original ceilings) | 54 | 299,397 | $1.65 | 725 s | completed, 24 of 25 companies | JPMorgan dropped by the compact-table retry. |
| Gate 3 r2 (`corpus-q1-r2`) | 43 | 214,795 | $1.25 | 568 s | Exxon dropped | Two investigations timed out after 1.6–8.7 s; no requeue; follow-ups stopped early. |
| Gate 3 r3 (`corpus-q1-r3`) | 56 | 296,150 | $1.61 | 677 s | **pass** | 75 of 75 filings analyzed, Exxon included; absence rewrite worked. Coverage `partial`: six optional follow-ups skipped, `synthesis_reserved`. |
| Gate 4 cyber history (`cyber-history`) | 32 | 152,829 | $0.83 | 278 s | completed | 50 of 50 filings analyzed. |
| q064 fiscal 2025 revenue (`bench-q064`) | 1 | 2,368 | $0.01 | 4 s | **pass** | One planning call, zero corpus operations; answer is "Insufficient evidence" (gold: not answerable). |
| q058 workforce, first run (`bench-q058`) | 25 | 142,625 | $0.57 | 106 s | **fail** | Answered Amazon (gold: Walmart, about 2.1 million). Walmart and Exxon first-pass tasks refused by the budget. |
| q058 r2 (`bench-q058-r2`) | 30 | 129,661 | $0.55 | 122 s | **pass** | Walmart about 2.1 million; all 25 first-pass tasks ran; `first_pass` reduced from 9 to 6 passages. Sorted table removed in publication (uncited rows); fixed after this run. |

The q058 r2 run is the evidence that the first-pass guarantee works under the same 200,000-token limit as the failed run. Its answer was published without the sorted ranking table, so the prompt change and the row rule above have been checked offline against the recorded reply only. The recorded reply still publishes without the table because its rows carry no markers. A live run is needed to see the cited table. The Gate 3 r3 and q058 r2 coverage statuses are `partial` because follow-ups were skipped or a synthesis claim was filtered, not because a filing was missed.

## Known limitations after these runs

- Coverage is sampled: q058 r2 analyzed 173 of 8,336 eligible chunks, and corpus-q1-r3 a few hundred of 24,766.
- Citations show where a statement came from. They do not verify that the model read it correctly.
- Ranking and superlative answers are produced by the model from the reviewed excerpts. The sorted table makes the comparison inspectable, but host code does not check the order. Companies with a headcount from a different period (Home Depot's fiscal 2023 figure) can still be ranked inconsistently.
- Provider timeouts can still occur. A failed first-pass investigation is retried once with a smaller output request and requeued once ahead of follow-ups. A second failure leaves the filing unanalyzed and the coverage status `partial`.
- The reserve for final calls scales with `request_timeout_seconds`. A 150 s timeout with five reserved calls holds back 750 s of the deadline. Use a deadline near 1,500 s with those settings.
