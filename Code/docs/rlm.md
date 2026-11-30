# Recursive language model research

## Live response contract repair

The four development runs in `.rlm-runs/consolidated-live-20261130-105826` used the version-6 consolidation below. The work continued on `feat/recursive-corpus-research` at `3f8fa6c2fc1ebe653a6668601de2c958e64b8e5a`. The archive preserved the upstream provider's structured finding and synthesis responses. Three runs saved reports and checkpoints. The fourth produced an insufficient-evidence answer in the trace and failed during checkpoint validation, leaving standard output empty.

### Recorded responses and host corrections

| Case | Recorded response and diagnosis | Result through the repaired host |
| --- | --- | --- |
| Amazon FY2024 extraction | Both root replies bundled several topics, with inline `(1)` through `(4)` markers and `Form 10-K`. The old count parser extracted the markers and the form number. The suffix on `Item 1A` already kept its numeral out of the old bare-number pattern. The recorded conclusions had no accepted requirement assessments. | The parser recognizes the list and filing identifiers as metadata. The whole multi-reference bundle still needs individual observation bindings. The recorded replay preserves the assessed semiconductor sourcing excerpt and leaves the unsupported remainder open. A separate correction with the responsive observation produced `answered`. |
| Alphabet period comparison | The shared reliance on contract manufacturers was valid. A separate draft called third-party reliance a different mechanism because of FY2024 language about financial difficulties and pricing. The earlier analyzed span `570:762` of `234b965e04d9f25a813973dc` ends mid-sentence. The continuation `801:964` is in the **same chunk**, after a page marker and header, and already contains the same financial difficulties and pricing language. FY2024 `486:842` of `da7f9155144134c6852dc5e8` contains the full sentence. | The recorded comparison that relied on incomplete earlier context is rejected. The accepted relationship names contract manufacturer reliance and renders attributed original excerpts. The evidence scheduler now delivers the actual earlier continuation in the same bounded span read when it fits. A continuation in the next canonical chunk uses a separate charged read. |
| Amazon–Alphabet synthesis | Both companies contributed under eight operations. The first reply's one-sided relationships did not prove what the other filing disclosed. The second targeted source-local criteria with relationship records and attached additional observations lacking validated support for the comparative dependency. Some of those observations did support a separate local criterion. | The schema exposes only relationship aliases for relationship records. An identical local observation can serve multiple compiled consumers without a second assessment. Inapplicable refs are reported at their exact record and reference index. The uncorrected replay stays `partial`. In the corrective control, a responsive subset supports the contrast between semiconductor sourcing and contract manufacturing. Separate cited observations retain limited-source components and data-center upgrade consequences. The whole run uses eight operations. |
| Amazon novelty and checkpoint | Both independent filings carried identical supplier language. The first reply accurately described it in its rationales, labeled both windows nonresponsive, and returned no findings with `sufficient` and `repeated_evidence`. No original claim could be recovered from a rationale alone. Synthesis then legitimately abstained with empty refs. | The extraction assignment concerns source-local observations. An open local criterion plus a repeated-evidence abstention triggers one reanalysis of the acknowledged window with no additional read. The replay with the original uncorrected replies abstains and reloads successfully. A separate corrective control cites both canonical observations and publishes prior disclosure for the supported mechanism. |

`findings.quantities` separates labels from amounts when checking counts as well as currency and rates. The old parser returned the count set `{1, 2, 3, 4, 10}` for both recorded extraction statements. The repaired parser finds no factual counts in either. `coordination._generic` identifies invalid assessment aliases, repeated assessments, mismatched text or scope, unsupported quantities and mixed observation bindings. A recoverable reply can amend just the rejected record. Accepted peer records stay in the ledger. When a qualitative bundle cannot be validated, publication may retain original assessed excerpts as a partial result. A producer's topical `supports` label still requires judgment about responsiveness. The scoped prompts ask the model to connect each fact to the requested criterion and omit neighboring topics. [Exact quantity replay](../../.rlm-runs/live-response-replay.TUjJUo/quantity-replay.log)

`comparison.validate_company_relationship` checks positive evidence for every required dependency. Dates are derived from the compiled filing scope. Same-year cross-company comparisons can use shared or different mechanisms without a second fiscal year. The schema distinguishes expanded description, different qualifications, different underlying mechanisms and unresolved differences. The renderer uses the accepted outcome, a bounded mechanism label and attributed canonical evidence. Labels that assert novelty or absence fall back to the criterion heading. Unfinished fragments do not appear as standalone observations. Independent relationship review continues to bind the exact outcome and sources. A run without independent verification retains `not_checked`.

`investigator._packet` separates extraction criteria from semantic review aliases. `run_investigator` sends a local extraction task and reserves the next available capture opportunity for contradictory empty output before reading more material. The retry uses the original acknowledged spans, charges the new analysis and submission against the saved limits, and never promotes a rationale to a finding. Equivalent criteria retain stable checkpoint identities. The host reuses a valid assessment only when the source, eligible locations, criterion, period, and measurement contract agree.

An empty-reference abstention stores a canonical insufficient-evidence record. `checkpoint_validation._validate_coordinated` permits it only without a calculation or requirement binding. Every substantive conclusion and relationship still needs packet provenance. The CLI prints the research report and a checkpoint failure field and returns a nonzero status when the checkpoint cannot be saved.

### Replay and generalization

The replay CLI reconstructs the recorded filing windows and sends the original structured responses through native Converse decoding, the production research path and checkpoint validation. It translates short aliases only when their evidence or criterion identity agrees. The replay reports preserve both the recorded and submitted responses. For a new same-evidence retry with no recorded model answer, the uncorrected control resubmits the original answer. The separate corrective control identifies its injected reply explicitly and uses only evidence present in that request.

```bash
source /home/ubuntu/dl-venv/bin/activate
export PYTHONPATH=Code/src:Code/examples
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 AWS_EC2_METADATA_DISABLED=true
archive=.rlm-runs/consolidated-live-20261130-105826
output=$(mktemp -d .rlm-runs/recorded-converse.XXXXXX)
python Code/examples/rlm_history/live_response_replay.py "$archive" "$output/cases" > "$output/results.jsonl"
```

The baseline reproduced two failed assessments for extraction, the retained and misclassified mechanisms for the period comparison, the cross-company schema and binding failures, and the abstention checkpoint error. The repaired replays reload all four results, including the incomplete novelty result. The three original saved checkpoints also reload. A separate delivery replay confirms that both earlier Alphabet spans reach the same serialized analysis packet. The corrective controls are separate offline demonstrations of how valid model replies reach publication. They used eight corpus operations for extraction, eight for the cross-company comparison, and seven for novelty. Each saved an answered checkpoint and reloaded it with the same answer. [Baseline replay](../../.rlm-runs/live-response-replay.TUjJUo/before.jsonl) · [Recorded replies on repaired host](../../.rlm-runs/live-response-replay.TUjJUo/release.jsonl) · [Continuation delivery](../../.rlm-runs/live-response-replay.TUjJUo/continuation-delivery.log) · [Corrective controls](../../.rlm-runs/live-response-replay.TUjJUo/release-corrective.jsonl)

Portable native-Converse fixtures cover laboratory sample storage with valid and fabricated counts, referral routing with a paragraph split by a page header, three companies with different backup-water dependencies, identical cold-storage repair rules in separate filings, an empty-evidence checkpoint and a failed checkpoint write. Existing quantitative output-truncation, 25-company aggregation and independent-verification fixtures remain in the offline suite. The canonical AMD control also returned the reported 58% change and both filings' stated explanations after the first analysis reply truncated. Its checkpoint reloaded with the same answer. Evaluation holdouts were left untouched. [AMD control](../../.rlm-runs/live-response-replay.TUjJUo/amd-control.log)

### Final offline validation

The final suites ran after the publication changes. Only `Code/docs/rlm.md` was saved while the repository suite was already running, and the tests do not import it. No production module changed after those processes started. A separate repository suite that had started at 10:00, before the publication changes, was still running and was stopped so it would not share the local Qdrant index with the final suite. Its buffered log never became a result for this code.

| Suite | Passed | Failed | Skipped | Warnings |
| --- | ---: | ---: | ---: | ---: |
| Focused response, compilation and verification | 61 | 0 | 0 | 1 |
| Complete RLM suite | 611 | 0 | 0 | 3 |
| Complete repository suite | 791 | 0 | 0 | 7 |

`git diff --check` produced no findings. The warnings are the pytest `CallSpec2` rename notice and Qdrant local-mode notices for the existing full-v1 collection. No paid provider request was made. [Focused test log](../../.rlm-runs/live-response-replay.TUjJUo/pytest-final-focused.log) · [RLM test log](../../.rlm-runs/live-response-replay.TUjJUo/pytest-rlm-final.log) · [Repository test log](../../.rlm-runs/live-response-replay.TUjJUo/pytest-repository-final.log)

### Recorded replies and corrective controls

`release.jsonl` replays the archived provider responses without changing them. An invalid archived reply can remain partial or insufficient. `release-corrective.jsonl` is a separate control. Its script injects a later valid reply built only from evidence already in the request, and it intentionally skips the Alphabet case because the recorded reply already retained the contract-manufacturer relationship. That file has three completed lines, one report and one checkpoint for each of cases 01, 03 and 04. It was not interrupted mid-record.

| Case | Unchanged archived reply | Corrective control |
| --- | --- | --- |
| Amazon extraction | `partial`. Reloaded. Eight corpus operations. The numbered qualitative excerpt is preserved. The bundled assessment still needs one observation binding per fact. The repaired count parser finds no factual quantity in either archived statement; the old parser had returned `{1, 2, 3, 4, 10}`. | `answered`. Reloaded. Eight corpus operations. The first bundled assessment is rejected and the later single observation is accepted. |
| Alphabet period comparison | `answered`. Reloaded. Eight corpus operations. Contract-manufacturer reliance is retained and attributed to both filings. Drafts that depended on the unfinished earlier sentence, or that attached nonresponsive observations, stay rejected. | Not run. The continuation delivery already placed spans `570:762` and `801:964` of `234b965e04d9f25a813973dc` in the same analysis packet. |
| Amazon–Alphabet synthesis | `partial`. Reloaded. Eight corpus operations. Source-local observations submitted as relationship records are rejected. The archived replies do not establish the cross-company contrast. | `answered`. Reloaded. Eight corpus operations. Semiconductor sourcing and contract manufacturing bind through the equivalent source-local dependencies. The issue list still records the rejected first submission. |
| Amazon novelty | `insufficient_evidence`. Reloaded. Eight corpus operations. The contradictory empty submission does not become findings. The empty-reference abstention saves and reloads. | `answered`. Reloaded. Seven corpus operations and no remaining synthesis issues. Both filings remain distinct sources, and the published mechanism is prior disclosure rather than novelty. |

The AMD truncation control, using the same host and a fake transport, answered with the reported 58% change and both Item 7 explanations, then reloaded the same answer. It used five research attempts, 7,602 reported fake tokens and seven corpus operations. [Quantity replay](../../.rlm-runs/live-response-replay.TUjJUo/quantity-replay.log) · [Unchanged replies](../../.rlm-runs/live-response-replay.TUjJUo/release.jsonl) · [Corrective controls](../../.rlm-runs/live-response-replay.TUjJUo/release-corrective.jsonl) · [AMD control](../../.rlm-runs/live-response-replay.TUjJUo/amd-control.log)

These controls show that the host can reject the recorded failure and accept a valid later reply. They do not show that the live model will produce that reply.

### Takeover

No production code, test, or limit changed after the interrupted session. The portable fixtures in `Code/tests/test_rlm_live_response_contract.py` use laboratory storage counts, referral routing split by a page header, backup-water dependencies, and identical refrigeration rules. They do not assert a company-specific SEC answer. The takeover added this completion record, the acceptance assessment below, and the unused live questions. `git diff --check` was run again after that documentation edit.

### Owner-operated validation for the recorded cases

The [owner-operated commands](#owner-operated-validation-commands) below define `run_case` and retain the retrieval settings and output caps. These four staged invocations use the exact saved questions and limits for the latest live response archive. Compare raw replies, validation issues, accepted mechanisms and checkpoint status before invoking the next line. Live selection of the corrected response remains unverified. General semantic classification still depends on the producer or optional independent review.

```bash
archive=.rlm-runs/consolidated-live-20261130-105826
run_case 01-amazon-extraction "$(cat "$archive/01-amazon-extraction/question.txt")" "$archive/01-amazon-extraction/limits.json"
run_case 02-alphabet-qualitative "$(cat "$archive/02-alphabet-qualitative/question.txt")" "$archive/02-alphabet-qualitative/limits.json"
run_case 03-amazon-alphabet-synthesis "$(cat "$archive/03-amazon-alphabet-synthesis/question.txt")" "$archive/03-amazon-alphabet-synthesis/limits.json"
run_case 04-amazon-novelty "$(cat "$archive/04-amazon-novelty/question.txt")" "$archive/04-amazon-novelty/limits.json"
```

### Issue #16 acceptance

This assessment covers the RLM strategy in issue 16. It does not add Agentic RAG, frontend, or router work. The older review further down in this file describes an earlier checkpoint and is not the current status.

| Criterion | Status | Evidence |
| --- | --- | --- |
| Document the architecture and operational definition | Implemented and verified offline | This file describes the compiled plan, external corpus, recursive analysis, aggregation, provenance, termination and limits, and names the strategy as RLM-inspired. |
| Read-only access to the 75-filing corpus | Implemented and verified offline | `CorpusEnvironment` reads `data/processed/full-v1`. The repository suite reopened the saved full-v1 index. Metadata confirms 25 companies, 75 filings, 416 sections and 24,766 chunks. |
| Recursive analysis of selected subsets | Implemented and verified offline | The host partitions and delivers evidence. Claude is used for interpretation, extraction and synthesis. Fresh analyst sessions and bounded depth are covered by the offline suite. Live behavior is awaiting owner validation. |
| Structured findings with original SEC provenance | Implemented and verified offline | Findings retain company, year, document, section, chunk, span and source URL. Checkpoints reload the cited text. Summaries do not replace filing citations. |
| Aggregate evidence across companies and years | Implemented and verified offline | Hierarchical reduction is tested, including the 25-company fixture. A live corpus-wide result is awaiting owner validation. |
| Inspectable coverage | Implemented and verified offline | Scan cursors, section delivery and research coverage are stored. Lexical or retrieval coverage is not semantic coverage. |
| Reinvestigate uncertainty and conflict | Implemented and verified offline | Rejected claims, contradictory empty submissions and unresolved dependencies can queue a bounded retry over acknowledged evidence. The live model still has to use that opportunity. |
| Track depth, calls, tokens and latency | Implemented and verified offline | Usage records attempts, reported tokens, estimated tokens, missing-usage counts, corpus operations, partitions and elapsed seconds. |
| Approximate monetary cost | Explicit documented limitation | No price table or invoice is available from the provider response, so the report does not compute dollars. Token and latency totals are the recorded resource measure. Adding a pricing subsystem was not necessary. |
| Configurable limits prevent uncontrolled execution | Implemented and verified offline | Batch, attempt, token, delegation, partition, corpus-operation, scan and deadline ceilings stop execution. The owner commands below do not raise them. |
| Final claims trace to original passages | Implemented and verified offline | Publication cites canonical chunk and span identity. Unsupported novelty is dropped from public mechanism labels. Semantic entailment remains a model judgment. |
| Incomplete coverage is not presented as exhaustive | Implemented and verified offline | Unresolved requirements and incomplete review stay visible. Unread spans do not prove historical absence. |
| Automated tests without paid calls | Implemented and verified offline | The final focused, RLM and repository suites passed with offline transports and cached weights: 61, 611 and 791. |
| Reproducible Claude Sonnet 4.5 demonstration | Implemented, awaiting live validation | The commands below and the earlier recorded-case commands are the demonstration. No live request was made in this completion pass. |
| Existing ingestion, retrieval and RAG tests | Implemented and verified offline | The 791-test repository suite includes those suites. |

### Remaining limitations

- A scripted or corrective reply does not establish live reliability. The producer can still treat topical text as responsive. Independent verification is a separate invocation and is not included in the commands below, so those runs leave producer judgments unchecked.
- Exhaustive historical absence is not available. A novelty claim needs direct history or a complete semantic review of the eligible earlier spans. The full Item 1A inventory is larger than the saved read allowance.
- Research coverage is bounded by the configured scans, queries, partitions and corpus operations. A finished assignment can still leave relevant passages unread.
- Dollar cost is not estimated. Use the recorded token and latency totals, and the provider invoice, for cost.
- Automatic routing and an Agentic RAG executor remain outside this issue.

### Diverse owner-operated live validation

Do not run these commands in an offline or unattended session. They call Amazon Bedrock. Amazon, Alphabet and AMD remain offline regressions and are not part of this set. Run one case, inspect the report, and continue only if the ceilings and citations hold. The shell `timeout` values add startup room around the unchanged research deadlines. They are not changes to the JSON ceilings.

Metadata checks against `sections.parquet`, `chunks.parquet` and `filings_manifest.csv` confirmed every requested filing and section. They also confirmed that FY2024 Item 1A exists for all 25 companies and that each of those sections contains cybersecurity, cyber-attack, data-breach, or unauthorized-access wording. That scan is not a gold answer.

The retrieval settings stay BM25, `BAAI/bge-small-en-v1.5`, the Qdrant full-v1 cosine index, reciprocal rank fusion, the existing BGE cross-encoder, CUDA reranking and Claude Sonnet 4.5. Investigator output stays at 1,024 tokens. No ceiling below is higher than an existing saved profile.

```bash
cd /home/ubuntu/EvidenceRoute
source /home/ubuntu/dl-venv/bin/activate
export PYTHONPATH=Code/src:Code/examples
export AWS_REGION=us-east-1
export BEDROCK_REGION=us-east-1
export BEDROCK_MODEL_ID=us.anthropic.claude-sonnet-4-5-20250929-v1:0
export CLAUDE_MAX_OUTPUT_TOKENS=1024 CLAUDE_MAX_RETRIES=0 CLAUDE_TIMEOUT_SECONDS=20
export EVIDENCEROUTE_RETRIEVAL_MODE=hybrid EVIDENCEROUTE_RERANK=1 EVIDENCEROUTE_CANDIDATE_K=50
export EVIDENCEROUTE_RERANKER_DEVICE=cuda
export EVIDENCEROUTE_INDEX_PATH="$PWD/data/indexes/full-v1"
export EVIDENCEROUTE_RLM_TRACE=1
output=$(mktemp -d .rlm-runs/diverse-live.XXXXXX)

# Same ceilings as the saved one-company extraction and period-comparison limits.
cat > "$output/one-company-limits.json" <<'EOF'
{
  "max_batches": 1,
  "max_provider_attempts": 10,
  "max_reported_tokens": 50000,
  "max_corpus_attempts": 8,
  "max_delegations": 1,
  "max_partitions": 2,
  "deadline_seconds": 120,
  "max_scan_chunks": 240,
  "max_scan_pages": 30,
  "max_semantic_queries": 8,
  "scan_deadline_seconds": 30
}
EOF

# Same ceilings as the saved two-company synthesis limits.
cat > "$output/two-company-limits.json" <<'EOF'
{
  "max_batches": 1,
  "max_provider_attempts": 14,
  "max_reported_tokens": 50000,
  "max_corpus_attempts": 8,
  "max_delegations": 2,
  "max_partitions": 4,
  "deadline_seconds": 180,
  "max_scan_chunks": 240,
  "max_scan_pages": 30,
  "max_semantic_queries": 8,
  "scan_deadline_seconds": 30
}
EOF

run_case() {
  local case_id=$1 question=$2 allowance=$3 guard=$4
  mkdir -p "$output/$case_id/diagnostics"
  cp "$allowance" "$output/$case_id/limits.json"
  printf '%s\n' "$question" > "$output/$case_id/question.txt"
  EVIDENCEROUTE_RLM_TRACE_DIR="$output/$case_id/diagnostics" \
    timeout "$guard" python Code/examples/demo_rlm_question.py --live --trace \
    --profile full-corpus-quality --limits-file "$allowance" \
    --save-checkpoint "$output/$case_id/checkpoint.json" "$question" \
    > "$output/$case_id/report.json" 2> "$output/$case_id/terminal.log"
  printf '%s exit %s\n' "$case_id" "$?" | tee -a "$output/status.log"
}
```

Maximum configured consumption for each one-company case is 10 provider attempts, 50,000 reported tokens, 8 corpus operations, 1 delegation, 2 partitions and 120 seconds. The two-company case allows 14 attempts, the same 50,000 tokens and 8 operations, 2 delegations, 4 partitions and 180 seconds. The corpus case uses the saved file unchanged: 13 batches, 286 attempts, 2,080,000 tokens, 234 corpus operations, 25 delegations, 50 partitions, 3,038 scan chunks, 328 scan pages and 2,340 seconds. With no explicit semantic-query field, discovery derives 109 queries from those pages. A checkpoint failure still leaves `report.json` in place when the CLI can print the result. Exit 1 can mean an unfinished run or a checkpoint error, so read the report either way.

1. Compound quantity and stated cause. Expected sources: Caterpillar FY2023 Item 7 and FY2024 Item 7. Accept an answered result only when the citations support the sales each report states for its own year, the FY2024 report's stated change from FY2023, and the FY2024 report's stated reason. The FY2024 Item 7 text states $64.809 billion, a decrease of $2.251 billion, or 3 percent, from $67.060 billion, reflecting lower sales volume partly offset by favorable price realization. The FY2023 Item 7 text states $67.060 billion and attributes that year's increase to price realization and sales volume. Reject a change or reason that the cited sentences do not state.

```bash
run_case 01-caterpillar-quantity \
  "Using Caterpillar's FY2023 and FY2024 Form 10-K Item 7, what consolidated sales and revenues does each report state for its own fiscal year, what change does the FY2024 report state relative to FY2023, and what reason does the FY2024 report give for that change?" \
  "$output/one-company-limits.json" 200
```

2. Qualitative comparison across periods. Expected sources: Home Depot FY2023 Item 1A and FY2024 Item 1A. Both sections discuss supply-chain and interconnected-retail investment in the customer shopping experience. Accept citations from both filings and a relationship that matches the cited wording, or an explicit unresolved comparison. A small wording difference is not a new mechanism unless the quoted text says so. Reject a novelty or absence claim.

```bash
run_case 02-homedepot-periods \
  "How did Home Depot describe its supply-chain and interconnected retail investments in FY2024 Item 1A compared with FY2023 Item 1A?" \
  "$output/one-company-limits.json" 200
```

3. Same-year cross-company synthesis. Expected sources: Exxon Mobil FY2024 Item 1A and Chevron FY2024 Item 1A. Accept a source-local observation or an explicit gap for each company, then a comparison only when both observations support it. Same-year evidence does not need a second fiscal year. Reject an unsupported historical claim.

```bash
run_case 03-exxon-chevron-climate \
  "Compare how Exxon Mobil and Chevron describe climate change and the energy transition in their FY2024 Form 10-K Item 1A disclosures." \
  "$output/two-company-limits.json" 260
```

4. Multi-section integration. Expected sources: Johnson & Johnson FY2024 Item 1 and FY2024 Item 7. Item 1 names Innovative Medicine and MedTech. Item 7 reports Innovative Medicine sales of $57.0 billion, an increase of 4.0%, and MedTech sales of $31.9 billion, an increase of 4.8%. Accept an answer only when both sections are cited for the roles those sections actually perform. Reject an answer that uses one section for both the segment description and the sales figures.

```bash
run_case 04-jnj-sections \
  "Using Johnson & Johnson's FY2024 Form 10-K, what two business segments does Item 1 describe, and what sales results does Item 7 report for those segments?" \
  "$output/one-company-limits.json" 200
```

5. Historical change and counterevidence. Expected sources: UnitedHealth FY2023 Item 1A and FY2024 Item 1A. Both sections state that failure to estimate, price and manage medical costs can reduce the profitability of risk-based products. Accept prior disclosure or an unresolved comparison with both filings cited. Reject a novelty claim, including one that cites only FY2024. Incomplete earlier review must remain unresolved rather than become absence.

```bash
run_case 05-unitedhealth-counterevidence \
  "Did UnitedHealth's FY2024 Item 1A introduce a new disclosure that failure to estimate, price, and manage medical costs could reduce the profitability of its risk-based products, or does the FY2023 Item 1A already state that mechanism?" \
  "$output/one-company-limits.json" 200
```

6. Corpus-wide positive evidence. Expected scope: all 25 companies, each FY2024 Item 1A, inside the saved 50-partition allowance. This question asks for cited positive disclosures. It does not ask the model to prove that any company lacks the disclosure. Accept a cited FY2024 Item 1A passage for each company the run actually resolves. Every company without a citation must appear as unresolved. Do not accept a statement that an unreviewed company has no such disclosure. Usage must remain inside `.rlm-runs/complete-validation-20261130-091215/06-full-corpus/limits.json`.

```bash
run_case 06-corpus-cyber \
  "For every company in the corpus, review FY2024 Form 10-K Item 1A. Cite an original passage describing how a cybersecurity incident, cyber-attack, data breach, or unauthorized access could affect the business. Group the cited descriptions by company. Report every company without a cited passage as unresolved, and do not describe an unreviewed filing as evidence that the disclosure is absent." \
  ".rlm-runs/complete-validation-20261130-091215/06-full-corpus/limits.json" 2520
```

After the last case, archive the reports, checkpoints, limits and traces:

```bash
tar -C .rlm-runs -czf ".rlm-runs/diverse-live-$(date -u +%Y%m%d-%H%M%S).tar.gz" "$(basename "$output")"
printf '%s\n' "$output"
```

## Multi-corpus execution repair

This section records the earlier consolidation started at `3f8fa6c2fc1ebe653a6668601de2c958e64b8e5a` on `feat/recursive-corpus-research`. The two untracked proposal texts were present before the repair and were used as requirements. The sections below this record describe earlier revisions and experiments.

EvidenceRoute implements **RLM-inspired recursive long-context processing**. The host resolves and partitions a read-only corpus, sends bounded evidence to fresh analyst sessions, validates their records and reduces the results. Standard RAG serves focused retrieval. Targeted multi-step research belongs with Agentic RAG when an implementation is available. Broad scope, exhaustive coverage or a substantial proof burden can justify RLM. Issuer count alone is a poor routing feature.

### Execution and invariants

1. `natural_language.research_question` admits the request, shares its allowance with `BedrockIntentInterpreter` and resolves the accepted scope. Missing criteria trigger bounded correction when a narrow topic or a supported quantitative fallback cannot identify the requested work. An unrecovered interpretation yields an explicit unresolved response.
2. `planning.resolve_research_plan` resolves issuers, filing years, sections, alternatives and unavailable sources. `compile_obligations` and `compile_information` instantiate the ledger used by discovery, collection, synthesis and checkpoint validation. A compact criterion can produce independent source-local observations, company-local relationships, derived quantities and an aggregate parent. Slot IDs bind criterion semantics, instantiation, source and parent identity. Authorized alternative locations can change without renaming the requirement. Provider packet schema limits apply to packets.
3. `discovery._attach_semantic_candidates` assigns queries to eligible source-local slots. Identical query text can serve independent eligible slots at the same location. The first round covers filings before repeated searches. BM25 and dense Qdrant search use the existing cosine index and reciprocal rank fusion. Discovery spends the ranking stage on short canonical windows using its BGE cross-encoder and the shared sentence embedder. It records the attempted queries, unsearched locations and incomplete ranking. Lexical scanning, first-stage search and passage ranking have time boundaries inside the existing discovery deadline.
4. `collect` assigns sequential company investigations a share weighted by required locations plus a submission. Unused capacity moves to later companies. Corpus operations include reads and finding submissions. Packet capacity and the next provider attempt are checked before initiating reads. The configured 1,024-token investigator limit determines the initial window batch width. A truncated response reduces the window count or schema. An overfull packet defers reusable reads if they can fit a subsequent request.
5. `RecursiveSession` validates source-local findings against the actual source and spans supplied. Acknowledged transport, decoded output, requirement assessment and accepted finding are distinct events. The analysis model may assess a local observation. Root conclusions own relationships across multiple sources.
6. `validate_company_relationship` requires responsive local dependency references for a positive qualitative comparison. A complete nonresponsive review is checked against the canonical span inventory. A new qualitative historical claim can reach publication only through the relationship contract. The renderer uses the accepted outcome and attributed original filing text, including when the generic root draft contains a different historical claim.
7. Company-level results feed deterministic enumeration or `aggregate_relationships` over at most four results at a time. A reduction carries immutable references to its members. The host checks all inputs before accepting a reduction. The root status is derived from all required members, with access to original filing citations through the leaves. A missing company outcome leaves the corresponding aggregate open.
8. Targeted recovery chooses unresolved requirements using the current conclusions, prioritizes already acknowledged context and logs recovery-local usage. A stored recovery criterion authorizes a focused continuation within the original assignment, including a one-section assignment. Checkpoint validation replays scope, evidence, relationship, aggregation and accounting constraints.

### Archived outcomes and reproduction

The six-run suite used 39 attempts, 150,587 reported tokens and 57 research corpus operations in 309.84 seconds. The replay inspected the structured reports and the packets recorded in `complete-validation-20261130-091215`. The older truncation, comprehensive, breadth and full-corpus directories provide the progression of AMD and corpus-wide measurements. The committed interpretation code reproduces the full-corpus capacity rejection. The archived packets confirm the missing FY2024 Alphabet and Amazon windows, and the archived query inventory confirms the unsearched NVIDIA filing. [Starting-revision replay](../../.rlm-runs/offline-contract-replay.jIX6Ub/baseline-archive.log)

| Case | Archived result and evidence | Offline repair evidence |
| --- | --- | --- |
| Amazon extraction | Answered with FY2024 Item 1A evidence despite an empty interpreted criteria list. | Narrow fallback compiles the descriptive criterion. The CPU reranker scheduled the semiconductor dependence and the adjacent availability consequence from `4d1474550060251037c5f981`. |
| Alphabet qualitative | The interpreter supplied no criteria. The compiler later created three slots. A **possible change** relationship was accepted, while generic prose compared FY2023 contract manufacturing with FY2024 smartphone competition. The FY2024 candidate `62bad042e2e9d8334c2e6267` did not enter any saved analysis packet. | Answered. The actual analysis packets contain the AI deployment dependency from FY2023 and the original FY2024 candidate. The final answer cites both periods and preserves the FY2024 details about network capacity, energy and equipment costs. |
| Amazon and Alphabet | Amazon spent six of eight operations. Alphabet spent two and retained no observations. | Answered under eight operations. The initial shares were four and four. Actual collection used three for Amazon and five for Alphabet after unused capacity moved to the second company. The final answer contrasts limited semiconductor sourcing with reliance on contract manufacturers for servers and networking equipment. |
| Amazon novelty | The intent was `review` with relation `novelty`. The FY2023 chunk `b79aa2561327a953e141e2aa` entered a packet. The FY2024 counterpart `4d1474550060251037c5f981` was retrieved and omitted. | Answered for the supplied mechanism. Both passages reached actual analysis packets with the identical limited-semiconductor-supplier sentence and the adjacent availability consequence. The final answer cites both years and says the earlier filing already reported the dependency. |
| Three companies | Five filings received four queries each. NVIDIA FY2024 received zero. Zero relationship records authorized the published AMD novelty claim. | Partial. All six filings had an initial semantic query and appeared in the Converse packets. Final query allocation in report order was 4, 3, 3, 4, 3 and 3. An injected generic novelty claim and qualification did not appear in the answer. The fixture established an AMD relationship for selected evidence and left remaining comparisons open. |
| All companies | The latest natural-language run stopped at the eight-operand check. An older separately planned run reached all 50 sections but returned partial with four accepted findings, 171 attempts, 798,827 reported tokens and 220 corpus operations. | Partial on the actual 25-company/50-section corpus, where all 50 sections received semantic searches and the sampled evidence authorized one historical relationship. The unrelated synthetic corpus produces 25 accepted company outcomes and 50 citations through the same entrypoint. Its enumeration and semantic-reduction runs reload with the same answers. |

The exact Amazon spans in both years are `16:200` and `201:369` in `b79aa2561327a953e141e2aa` and `4d1474550060251037c5f981`. Both were present in analysis requests and linked to the final relationship. For Alphabet, the controlling span in FY2023 was `608:820` of `15787429383b3e9839f69716`. Its FY2024 counterpart was `634:926` of `62bad042e2e9d8334c2e6267`. Each analysis window included adjacent context. The FY2024 passage enumerates network capacity, energy and equipment costs within the same dependency. Amazon–Alphabet synthesis cites the Amazon spans and the Alphabet contract-manufacturing sentence at `200:397` of `da7f9155144134c6852dc5e8`.

The first six semantic searches in the three-company replay went to AAPL FY2023, AMD FY2024, NVIDIA FY2023, AAPL FY2024, AMD FY2023 and NVIDIA FY2024. Each was scoped to Item 1A, and the next search began only after every filing had received one. All six scopes also appeared in analysis requests. The answer included the scripted, sourced AMD prior-disclosure result and explicitly left Apple and NVIDIA unresolved. In the Alphabet case, the final answer said “The same mechanism appears in the cited sources,” then quoted and cited the two period-specific passages. In the two-company case, it said “The cited filings describe different mechanisms,” followed by the two attributed sourcing disclosures. In the Amazon novelty control, it said “The earlier disclosure establishes that this mechanism was already reported,” with the supplier and availability passages from each filing.

The measurements below use the persisted full-v1 index in a separate local directory so repository tests and replay could run without sharing Qdrant's file lock. Each report holds the complete public answer, ordered scoped queries and passage scoring telemetry. Each `converse.json` contains the exact serialized provider input. All six checkpoints reloaded with identical answers. The full-corpus report shows 76 compiled slots, 13 batches, 50 searched and delivered filing scopes, one accepted relationship and four cited chunks. Its other company comparisons remain unresolved. [Offline replay summary](../../.rlm-runs/offline-contract-replay.jIX6Ub/summary.jsonl)

| Canonical replay | Provider attempts | Reported fake tokens | Corpus operations | Semantic queries | Passage pairs scored | Research seconds |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Amazon extraction | 5 | 5,500 | 8 | 4 | 31 | 27.63 |
| Alphabet qualitative | 5 | 5,500 | 8 | 8 | 31 | 30.20 |
| Amazon–Alphabet | 5 | 5,500 | 8 | 8 | 35 | 24.41 |
| Amazon novelty | 5 | 5,500 | 8 | 8 | 41 | 26.87 |
| Three-company comparison | 12 | 13,200 | 27 | 20 | 70 | 65.83 |
| Full-corpus novelty | 102 | 112,200 | 227 | 109 | 104 | 122.28 |

The two period-comparison cases were also run with the same comparative profile switches as the owner CLI. Alphabet retained both exact windows and an answered disposition at eight operations. The three-company run retained the same six-source first search round, 27 operations and partial disposition. Cross-encoder work varies with the deadline and CPU availability. [Comparative profile replay](../../.rlm-runs/offline-contract-replay.jIX6Ub/profile-parity.jsonl)

The replay command uses the natural-language production path, the existing local index, both retrieval modalities and the cross-encoder. Its fake Converse endpoint approves only observations it receives in the serialized packets. It records those packets, structured replies, execution reports, retrieval operations, scoring telemetry and checkpoints. It sends zero Bedrock requests. The original full-corpus provider draft was unavailable, so that case uses a compact interpretation of the original question with the saved limits.

```bash
source /home/ubuntu/dl-venv/bin/activate
export PYTHONPATH=Code/src:Code/examples
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 AWS_EC2_METADATA_DISABLED=true
export EVIDENCEROUTE_RETRIEVAL_MODE=hybrid EVIDENCEROUTE_RERANK=1 EVIDENCEROUTE_CANDIDATE_K=50
export EVIDENCEROUTE_RERANKER_DEVICE=cpu OMP_NUM_THREADS=4 MKL_NUM_THREADS=4
python Code/examples/rlm_history/multi_corpus_replay.py \
  .rlm-runs/complete-validation-20261130-091215 \
  --output-dir /tmp/evidenceroute-canonical-replay > /tmp/evidenceroute-canonical-replay.jsonl
```

The first CPU replay showed why source-round scheduling alone was insufficient. Scoring up to 50 long chunks per query used most of the original 30-second scan allowance, and multiple cases had no completed semantic query. The repaired discovery uses a full first-stage candidate pool and scores bounded passage windows after the coverage round. The configured model, index, cosine metric and candidate depth remain in use. A slow scorer cannot interrupt an in-flight scoring batch, so the stage may overrun by the time of one batch. For qualitative cross-period comparisons, the host can schedule a pair of responsive canonical sentences with shared wording and meaningful textual differences. The comparison uses that signal for delivery only. A separate semantic assessment authorizes the relationship.

### Module audit inventory

| Module | Responsibility and invariant | Defect, decision and regression coverage |
| --- | --- | --- |
| `__init__.py` | Minimal corpus environment export. | Product callers use the natural-language response entrypoint. Imports exercised throughout the suite. |
| `natural_language.py` | Original question, shared interpretation allowance and `ResearchResponse`. | Criteria failure is explicit and shares the run trace namespace. Native interpretation tests and 50-source fixtures cover admission. |
| `interpretation.py` | Structured scope, immutable validated selectors and bounded correction. | Removed eight-source rejection. Correction may fill an omitted eligible operand with existing scope preserved. Tests cover malformed input and correction. |
| `planning.py` | Canonical scope and compact criterion models. | Removed host truncation of normalized criteria. Scope and instantiation carry different meanings. Requirement and planning tests cover sources and sections. |
| `obligations.py` | Compiles logical dependency graph and tracks progress. | Information revision 6 binds the instantiation and parent in stable IDs and honors modern scope. Earlier revisions retain their compilation rules for checkpoint validation. |
| `adaptive_scope.py` | Optional bounded probes of plausible inferred sections. | Probes stay within the selected filing scope and are separately accounted. Canonical location changes are compiled before main discovery. Scope tests cover retention of requested sources. |
| `corpus_research.py` | Batch admission, end-to-end allowance and result projection. | Compiles before discovery and reserves calls for all planned reductions. Milestone and checkpoint tests cover scheduled, unsuccessful and completed work. |
| `planned_research.py` | Historical delegation path and shared group summaries. | Legacy callers and historical examples remain supported. Natural-language coordinated runs use the host collection path. |
| `profiles.py` | Shared and local settings, including protected finalization. | Existing profile ceilings and 2,048-token finalization are in use. Profile and corpus tests exercise admission limits. |
| `budget.py` | Shared attempt, deadline, token and corpus counters. | Weighted company allocations protect substantive collection after the first company. Submission costs count once. Truncation and synthetic tests reconcile totals. |
| `environment.py` | Read-only canonical inventory, scoped retrieval and rank telemetry. | Discovery can request the fused first stage separately from passage reranking. Regular tools still support full-chunk reranking. Hybrid tests use the existing index. |
| `coverage.py` | Canonical section and pagination delivery. | Access coverage has no semantic entailment meaning. Tool and controller tests exercise partial deliveries. |
| `research_coverage.py` | Research-tree inventory, invocation accounting and merged coverage. | Continuation records preserve lineage and section authority. Milestone and complete/incomplete checkpoint tests cover merges. |
| `discovery.py` | Source-level query schedule and candidate window ranking. | Compiled applicability replaces query-first rotation. The scheduler records unsearched sources. The new replay includes the six-filing allowance. |
| `retrieval_runtime.py` | Existing index identity, ranks, embedding/reranking reuse and context window construction. | Passage scoring considers semantic centers. Rank comparisons stay within each requirement query in delivery. Hybrid and passage context tests cover caching and paraphrases. |
| `scoped.py` | Read-only partition adapter across tool calls. | Scope filters intersect authorization. Controller and corpus tests exercise cross-scope requests. |
| `spans.py` | Canonical character intervals used in evidence references. | The investigator and checkpoint validation reconstruct the same intervals. Evidence-first tests assert exact sentences. |
| `tools.py` | Typed corpus operation dispatch and bounded observations. | Pending and packed evidence does not enter delivery coverage. Tool tests exercise rejected and oversized observations. |
| `investigator.py` | Window order, packet lifecycle, source-local analysis and truncation handling. | Uses compiled dependencies, preserves additional spans in overlapping windows and does not prefetch windows beyond initial output capacity. Native truncation and exact-span tests cover recovery. |
| `evidence_recovery.py` | Rank recovery candidates and find unread context. | Coordinated recovery scores already retrieved candidates by dependency, then uses charged tool reads and advances the cursor when it needs new pages. Requirements tests cover cursor advancement. |
| `recursive.py` | Scoped invocation, finding acceptance and collection state. | Focused recovery carries a slot ID. The child is judged on source-local requirements. Recursive tests cover claim repair, validation and scope. |
| `controller.py` | Execution, tool attempts and acknowledgement. | Native response receipt remains separate from semantic review. Controller and Bedrock tests cover failed and acknowledged delivery. |
| `findings.py` | Canonical finding schema, measurements and defensive assertion checks. | Scope and numeric checks are supporting checks. Qualitative entailment is still model-assessed. Tests cover periods, amounts and causal qualifiers. |
| `comparison.py` | Legacy comparisons and current typed relationship validation. | Historical findings need a typed relationship, responsive dependencies and evidence matching the proof. Complete semantic review is checked span by span. |
| `coordination.py` | Company collection, bounded synthesis, focused recovery and aggregation. | Replaced the final packet that recombined original scopes. Adds validated subset results and propagation of member IDs. Structured errors and unused arithmetic stay in diagnostics. |
| `synthesis.py` | Source operands, bindings and typed arithmetic. | Unit and period checks apply to derived differences. A filing's reported change can be retained directly. Quantitative acceptance tests assert public answer and citations. |
| `publication.py` | Grounded result rendering and disposition. | Historical rendering reads typed relationship outcomes. Ordinary quantitative publication still uses validated bindings and assessments. Adversarial prose fixture checks the final response. |
| `diagnostics.py` | Bounded opt-in local artifact. | Provider decoding, per-record validation and publication are separate events. File-size truncation writes an explicit marker. |
| `checkpoint.py` | Serialization and continuation with historical read support. | Preserves validated aggregates and explicit focused recovery. Canonical AMD revision 4/5 and synthetic current checkpoint round trips are covered. |
| `checkpoint_validation.py` | Cross-check original scope, exact evidence, usage, proof and pending work. | Rejects incomplete aggregation membership and impossible accounting. Old files still require their recorded evidence to reconcile. |
| `verification.py` | Separately budgeted semantic review of supported verification case types. | Independent review includes coordinated relationships with evidence references and binds each review to the exact outcome and original spans. A checkpoint can retain a model-reported outcome while withholding it in publication when a completed review fails to support it. |
| `verification_records.py` | Independent review records and evidence pointers. | Existing scope and subject digest checks remain in force. Semantic-verification suite runs offline. |
| `claude.py` | Provider protocol, payload estimates, retries and stop reasons. | Output truncation is classified and never validated as a structured finding. Native provider tests cover budgets. |
| `bedrock.py` | Converse transport and configured client. | No provider configuration is required by the result contract. Tests use fake transports or SDK stubs. |

The underlying corpus uses ingestion processor metadata and canonical Parquet chunks. `retrieval.factory`, `bm25`, `dense`, `hybrid` and `rerank` retain their existing responsibilities. No indexing rebuild or model training was part of this repair.

Two diagnoses needed qualification. Alphabet's interpretation had no explicit requirements, but the starting code did create three slots later. The failure was a combination of late compilation, delivery and publication of an unrelated comparison. The eight-operand check blocked the latest natural-language request, while an earlier manually decomposed execution already covered all 50 sections. Reaching 50 scopes and proving a relationship in each scope are separate milestones. The older failed full-corpus checkpoint also reproduced on the starting revision, so accepting it would have weakened an existing integrity check.

### Verification and current limits

The exact worked qualitative fixture says “Vessel entry requires a licensed pilot” in one filing and “Port access is constrained by the need to hire a licensed pilot” in the other. The answer states that the earlier disclosure establishes that the mechanism was already reported and attributes and cites both observations. The 25-company version retains that outcome for every issuer. The semantic version reports a shared mechanism across 25 companies only after completing reductions over compact validated results. The adversarial fixture submits an unsupported novelty relationship, conclusion and qualification simultaneously. The public answer retains the observations and says the comparison is unresolved.

The canonical AMD control caught a case the portable fixture missed. First-stage retrieval delivered the FY2024 value and the reported 58% decline without the adjacent explanation when passage reranking ran out of time. The first-stage window selector now uses the compiled value, change and explanation criteria to preserve adjacent original sentences. The repaired run delivered `1062:1170` and `1171:1254` from FY2023 chunk `b1264f20bfdf71052fa53895` and `882:967` and `968:1051` from FY2024 chunk `57aa606c8bd45c12183c644d`. It answered with `$6.2 billion` in FY2023, `$2.6 billion` in FY2024, the filing's reported 58% decline and the stated reasons about lower semi-custom product revenue, with citations from both years. The native fake transport truncates its first analysis reply at 1,024 tokens. Smaller packets complete the open requirements. Five research attempts used 7,602 reported fake tokens and seven corpus operations, plus one separate interpretation attempt. The answer and usage survive checkpoint reload. [AMD packet and answer log](../../.rlm-runs/offline-contract-replay.jIX6Ub/amd.log)

The portable 25-company test exercised two full production executions through the natural-language entrypoint. Enumeration required 13 batches, 51 provider attempts, 25 finalization calls and 75 corpus operations. Semantic aggregation required 13 batches, 60 attempts, 34 finalization calls and the same 75 corpus operations. The difference is nine reduction calls across the four-member groups. Both returned `answered` with 25 company outcomes and original citations from each of the 50 filings. A fixture that removes required members from the proposed aggregation returns `partial`.

The AMD evidence-breadth checkpoint at information revision 4 and the successful truncation checkpoint at revision 5 load under the current code. The earlier full-corpus checkpoint from `full-corpus-repaired-20261130-051844` fails with “Checkpoint information progress disagrees with accepted evidence” on both the original checkout and current code. Its report is readable. The canonical validator still rejects that inconsistent checkpoint.

Independent review is separately budgeted. `demo_rlm_verification.py --kind relationships` selects the coordinated relationship cases. `--kind findings` and `--kind comparisons` retain their original case inventories. Recovery uses a separate explicit case selection, so unrelated relationship reviews cannot consume its allowance. Native transport tests cover supported and contradicted relationship reviews, missing source references, checkpoint persistence and the resulting public disposition.

### Offline test results

The offline runs use the project virtual environment, cached transformer weights and fake or stubbed provider transports. The real dense provenance test reopens and checks the persisted full-v1 index. The suite executed its search and canonical-chunk assertions here. The test skips in a workspace without the saved index.

| Test run | Passed | Failed | Skipped | Warnings |
| --- | ---: | ---: | ---: | ---: |
| Focused verification, checkpoint and recovery | 108 | 0 | 0 | 1 |
| Complete RLM suite | 600 | 0 | 0 | 3 |
| Complete repository suite | 780 | 0 | 0 | 7 |

`git diff --check` passed. No paid provider calls were made. [Focused verification log](../../.rlm-runs/offline-contract-replay.jIX6Ub/pytest-verification.log) · [Complete RLM log](../../.rlm-runs/offline-contract-replay.jIX6Ub/pytest-rlm.log) · [Repository test log](../../.rlm-runs/offline-contract-replay.jIX6Ub/pytest-repository.log)

### Remaining limits

- Distinct named mechanisms retain separate outcomes under a criterion. An existing mechanism does not resolve a different mechanism with only later evidence. The current cross-company reduction requires a single resolved mechanism per participating company criterion. Exhaustive negative novelty remains bounded by eligible review coverage.
- Direct-history novelty confirmation is conservatively withheld for current criteria until an independent semantic proof can be attached. Positive earlier evidence with the same mechanism is enough to support prior disclosure. Complete scoped review uses acknowledged span-level semantic assessments, with explicit gaps when coverage is missing.
- Independent verification can review a coordinated relationship against references from each required filing. Provenance checks, producer assessments and independent verdicts remain separate. A producer can still mistake topical evidence for responsive evidence. Deterministic scope, period and amount checks do not establish qualitative entailment. The independent verifier does not review corpus reductions as standalone claims. Runs without independent verification expose `not_checked`.
- Semantic reduction supports a bounded shared-versus-different mechanism question over accepted company outcomes. More open-ended cross-company comparisons can remain unresolved, especially when a model emits one nondecomposable criterion across too many sources.
- The full Item 1A scope contains 1,497 FY2023 chunks with 14,588 canonical spans, plus 1,541 FY2024 chunks with 15,003 spans. The saved 234-operation allowance must also pay for submissions. With 25 submissions and up to four spans per targeted read, 209 reads provide at most 836 span opportunities across both years on that investigation path. Even spending those reads entirely on FY2023 would leave at least 13,752 earlier spans without a review opportunity. Whole-chunk reads have a different payload cost and do not turn lexical coverage into semantic review.
- These offline controls validate host contracts and demonstrate that grounded model output can reach publication. Live-model reliability and automatic routing still require end-to-end validation.

### Owner-operated validation commands

These commands are recorded for a future authorized validation. Use the saved per-case ceilings, inspect each result, and wait to run a more expensive case until the preceding substantive gates pass. Use Amazon extraction first, then Alphabet and Amazon–Alphabet, then the two novelty gates. The full-corpus novelty experiment follows the positive-evidence corpus control. The profile keeps the 1,024-token investigator and 2,048-token finalization settings. Index initialization is reported separately by the CLI.

```bash
source /home/ubuntu/dl-venv/bin/activate
export PYTHONPATH=Code/src:Code/examples
export BEDROCK_REGION=us-east-1 BEDROCK_MODEL_ID=us.anthropic.claude-sonnet-4-5-20250929-v1:0
export CLAUDE_MAX_OUTPUT_TOKENS=1024 CLAUDE_MAX_RETRIES=0 CLAUDE_TIMEOUT_SECONDS=20
export EVIDENCEROUTE_RETRIEVAL_MODE=hybrid EVIDENCEROUTE_RERANK=1 EVIDENCEROUTE_CANDIDATE_K=50
export EVIDENCEROUTE_INDEX_PATH="$PWD/data/indexes/full-v1"
export EVIDENCEROUTE_RLM_TRACE=1
archive=.rlm-runs/complete-validation-20261130-091215
output=$(mktemp -d .rlm-runs/owner-validation.XXXXXX)

run_case() {
  local case_id=$1
  local question=$2
  local allowance=$3
  mkdir -p "$output/$case_id"
  cp "$allowance" "$output/$case_id/limits.json"
  printf '%s\n' "$question" > "$output/$case_id/question.txt"
  EVIDENCEROUTE_RLM_TRACE_DIR="$output/$case_id/diagnostics" \
    python Code/examples/demo_rlm_question.py --live --trace --profile full-corpus-quality \
    --limits-file "$allowance" --save-checkpoint "$output/$case_id/checkpoint.json" "$question" \
    > "$output/$case_id/report.json" 2> "$output/$case_id/terminal.log"
}
```

Run a single line at a time and inspect disposition, source-dependent evidence, relationship IDs, gaps and reconciled usage in the resulting artifacts.

```bash
run_case 01-amazon-extraction "$(cat "$archive/01-amazon-extraction/question.txt")" "$archive/01-amazon-extraction/limits.json"
run_case 02-alphabet-qualitative "$(cat "$archive/02-alphabet-qualitative/question.txt")" "$archive/02-alphabet-qualitative/limits.json"
run_case 03-amazon-alphabet-synthesis "$(cat "$archive/03-amazon-alphabet-synthesis/question.txt")" "$archive/03-amazon-alphabet-synthesis/limits.json"
run_case 04-amazon-novelty "$(cat "$archive/04-amazon-novelty/question.txt")" "$archive/04-amazon-novelty/limits.json"
run_case 05-three-company-comparison "$(cat "$archive/05-three-company-comparison/question.txt")" "$archive/05-three-company-comparison/limits.json"
run_case corpus-positive "For every company in the corpus, review FY2023 and FY2024 Item 1A. List cited descriptions of how disruptions at suppliers or service providers could interrupt operations, grouped by company and filing year. Report unresolved filings separately." "$archive/06-full-corpus/limits.json"
run_case 06-full-corpus "$(cat "$archive/06-full-corpus/question.txt")" "$archive/06-full-corpus/limits.json"
```

| Saved allocation | Batches | Attempts | Tokens | Research operations | Delegations / partitions | Scan queries / deadline | Overall deadline |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Amazon extraction and Alphabet | 1 | 10 | 50,000 | 8 | 1 / 2 | 8 / 30 s | 120 s |
| Amazon–Alphabet and Amazon novelty | 1 | 14 | 50,000 | 8 | 2 / 4 | 8 / 30 s | 180 s |
| Three-company | 2 | 24 | 170,000 | 27 | 3 / 6 | 20 / 65 s | 210 s |
| Corpus-positive and full-corpus novelty | 13 | 286 | 2,080,000 | 234 | 25 / 50 | 109 default / 120 s | 2,340 s |

The staged commands use the existing full-v1 BM25, BGE embeddings, Qdrant cosine, RRF and cross-encoder configuration. Before the first live gate, confirm that the smaller offline acceptance cases have the exact disclosures in model input and substantive comparisons in the public response.

### Adaptive integration

`research/rlm/natural_language.py::generate_rlm_answer` and `research/standard_rag.py::generate_rag_answer` return the common `ResearchResponse`. They accept dependencies outside user-facing request handling. `routing/baselines.py::BaselineRouter` predicts scope from a trained classifier. The repository currently lacks a production Agentic RAG executor that accepts the question and returns the common response, and lacks an artifact-backed automatic routing service wiring all three. The next isolated integration needs a targeted-query workflow under `research/agentic_rag.py`, then a dependency-injected service mapping the router's `simple`, `multi_source` and `corpus_wide` results to the three execute functions. An end-to-end routed demo depends on those entrypoints plus reviewed routed fixtures.


## Architecture and control flow

1. `RootController` sends the question, tool schemas, previous observation, and remaining time to a model client. The scripted client plays back predetermined decisions for offline tests.
2. A provider reply is one model decision. It can contain one tool call, an ordered batch of up to four tool calls, or an exclusive finish. The next request replays the original assistant message and sends one user message containing a result for each native tool-use ID. [Bedrock Converse tool use](https://docs.aws.amazon.com/bedrock/latest/userguide/tool-use-client-side.html) · [Anthropic tool result ordering](https://platform.claude.com/docs/en/agents-and-tools/tool-use/parallel-tool-use)
3. `CorpusToolDispatcher` validates the name and arguments against the same models that publish the schemas. It calls only allowlisted local operations and returns a bounded JSON success or error. Invalid arguments become feedback the model can correct.
4. The controller accepts a structured finish only when its cited chunk IDs were delivered to the model. It records requested decisions, validated arguments, observations, original evidence IDs, provider attempts, timing, and stop reason.

`CorpusEnvironment` provides validated, read-only access to the canonical SEC corpus of **25 companies, 75 filings, 416 sections, and 24,766 chunks**. It loads `data/filings_manifest.csv` and the section and chunk Parquet files under `data/processed/full-v1/`. The tools list companies, filings, and sections, fetch filing metadata or original chunks, page through section text, and search the retriever configured for that execution. The default is corpus-wide BM25. Hybrid mode reuses the shared dense index described in [Hybrid retrieval in RLM](#hybrid-retrieval-in-rlm). The corpus stays local. The provider receives the question and the observations accumulated during the run.

The caller can supply required filing and section IDs through `ResearchScope`. An unspecified requirement remains unknown.

### Research scope planning

The interpreter identifies companies, fiscal years, section IDs, the topic and objective, and whether the question requires comprehensive review. It marks inferred requirements and explains its assumptions. The host preserves the original question. Scripted callers can still pass an `IntentInterpreter` to `interpret_intent`. The natural-language entry point requests requirements and discovery phrases from Bedrock and charges interpretation to the overall research allowance. [Natural-language question interpretation](#natural-language-question-interpretation)

Python pages through the filing and section metadata without search. Company selectors match a ticker first, then an exact name recorded in the manifest, ignoring case and extra whitespace. Matched aliases collapse to their canonical ticker. Targets are unique and sorted by ticker, fiscal year, and section ID. Unknown companies, ambiguous matches, and unavailable filings or sections remain visible as unresolved company/year/section slots in the required count.

Each company group keeps its resolved fiscal years and the original question together. The [live semantic review](#reading-the-report) shows why that matters. Independently choosing excerpts for each year can make different topics look like a change in disclosure. A shared group lets the analyst check the same risk in each filing. Even matched excerpts need adequate coverage before making an absence claim.

The plan stays host-side. `execute_research_plan` validates provider reservations and admits whole groups in ticker order within the group, shared, and root limits. Unresolved groups and groups outside those limits retain a pending reason. Comprehensive plans default to delegation-first execution. Admission reserves enough root decisions for one assignment per group and enough shared delegation and partition slots for every admitted group. The required scope remains the reporting denominator. Provider, token, and time limits can still stop execution after admission.

For an inferred generic review, [adaptive scope](#reliability-phase-2--adaptive-scope-and-evidence-recovery) keeps a filing-level requirement and can authorize an additional evidence location. Bounded indexed probes guide that decision before the selected locations enter ordinary discovery.

### Bounded recursive execution

`RecursiveResearch` opts into recursive execution. Its factory creates a fresh budget-aware model client per invocation, and `RootController` handles each conversation. The model supplies a question, a goal, and a nonempty set of unique canonical document/section pairs to `delegate_research`. The root can assign all its authorized pairs to a fresh child to investigate a narrower question over the same evidence. With no explicit authorization, it can select any valid canonical pairs. Below the root, every successful delegation must remove at least one pair. The scope therefore shrinks along each branch, and a singleton cannot be subdivided under the current pair representation.

Each child starts with its own question, goal, authorized pairs, and an empty model history. A Python corpus view constrains metadata, reads, lookups, and search. Filtering exact pairs **before counting and slicing** makes totals, offsets, and coverage denominators refer to the authorized collection. For example, if ranked hits are `[outside, A, B]`, a one-hit first page returns `A` with total `2` and next offset `1`. Filtering after slicing could leave an empty page or retain the wrong total. BM25 scoring statistics still come from the corpus-wide index.

A bounded delegation observation carries the child's stop reason, analysis status, partition coverage, and validated findings. A failed child can return retained findings with its failed status. Only findings present in an acknowledged observation grant access to the delivered excerpts. The trace records retention, offers, attempted delivery, acknowledgement, and terminal selection. A declared finding must contribute evidence to the answer or a new finding.

| Signal | What it establishes |
| --- | --- |
| Evidence access and coverage | Direct chunk access supplies the whole original chunk. A delegated finding supplies only its delivered excerpt. A section window advances text coverage but supplies no chunk IDs. The per-invocation tracker still reports acknowledged pagination. Planned execution also rolls up original chunk IDs and section-window ranges across the tree against the full plan. |
| Analysis status | The model declares its assessment, uncertainty, and conflicts. The controller defaults the invocation to `incomplete` when no status or supporting references are supplied. A validated `finished` action can still have partial coverage or incomplete analysis. A search miss cannot establish that a disclosure was absent. |
| Citation and quotation validation | Citation IDs must refer to evidence the invocation received. The host resolves selected span IDs to exact canonical text and metadata. Legacy quotes must occur in the original chunk. Evidence drawn solely from a delivered finding stays within its delivered excerpts and requires selecting or declaring that finding. |
| Semantic support | Exact citations establish source and wording. An optional separate invocation assesses entailment. [Semantic verification](#independent-semantic-verification) |

This is **RLM-inspired recursive long-context processing**. The original paper uses a programmable REPL to inspect, partition, and recurse over external input. EvidenceRoute exposes typed corpus and delegation tools for this SEC workflow. [Recursive Language Models](https://arxiv.org/abs/2512.24601)

#### Shared budget and termination

Root and descendants draw from one `SharedBudget`. A model session is a fresh client, a decision is one invocation of that client, a provider attempt is one transport request including a retry, and a corpus attempt is a dispatcher call. Local controller iteration and tool-attempt limits still apply. A delegation consumes a local tool slot, and shared delegation and partition budgets are charged before the child starts. Repeated assignment of a partition consumes another assignment slot.

| Condition | Effect |
| --- | --- |
| Valid finish | Ends the invocation as `finished`. Invalid actions, citations, or findings return feedback for correction while decisions remain available. |
| Depth, scope, or shared delegation and partition limits | Reject the proposed child with feedback to the parent. Shared defaults allow depth 2 below the root, 8 admitted children, and 16 cumulative pair assignments. The assignment cap also bounds explicit root authorization. The delegation tool is omitted at the depth ceiling, and runtime validation still guards any attempted call. |
| Shared provider or corpus attempt limits | The defaults are 24 provider attempts and 32 corpus attempts. Provider exhaustion ends an invocation when the adapter needs another request or retry. Corpus exhaustion rejects that dispatch and can still leave room for the model to finish. |
| Local controller limits | Exhausting iterations ends with `iteration_limit`. With protected finalization, the local tool cap or last decision triggers finish-only mode. Without it, another single tool request after the local tool budget is spent ends with `tool_call_limit`. |
| Measured token threshold | At 60,000 reported tokens by default, further decisions, requests, and tool work are blocked. An already returned valid finish can still be accepted. Successful and failed attempts contribute available input, output, and cache counters. Missing input or output counters are tracked separately, and a response can cross the threshold before usage is known. |
| Cooperative deadline | The controller uses the earliest of the shared deadline (90 seconds by default), its local deadline, and the parent's deadline. Providers cap request timeouts by remaining time. Late decisions are discarded. Synchronous SDK calls can overrun the deadline. |
| Model or provider failure | Retryable provider errors can retry within configured attempt and time limits. Truncated investigation replies can transition to protected finalization when a finish attempt remains. Other unhandled failures end the invocation, normally as `model_error`. The parent receives the child's failed outcome and any retained findings that fit the observation. |

Batch operations execute sequentially in provider order. One batch spends one model decision, and each admitted operation spends its own local tool slot and applicable corpus or delegation budget. The controller checks those limits before each operation. An invalid operation can return an error while its peers continue. A request skipped at a local or shared limit gets its own error result when a follow-up is allowed. The local tool limit can skip the rest of a batch and still allow a later finish. Running out of provider attempts blocks further batch work that would require another provider turn.

Four operations is the execution limit. A well-formed native batch of five through sixteen is rejected in full and receives a `tool_batch_limit` result for every ID. The original assistant message stays in history for that follow-up. Sixteen is a protocol safety ceiling for sending complete rejection feedback. Batches above it and malformed or duplicate IDs stop the invocation. Rejection spends the current model decision and provider attempt but performs no corpus work or delegation. Any correction uses the remaining budget, including the existing finish-only rules once protected finalization begins.

The observation byte limit applies to each result and the combined batch envelope. The controller reserves space for all IDs and compact errors before execution. If the envelope cannot fit, it stops without executing the batch. Otherwise earlier results get first use of the remaining bytes. An oversized result is replaced by an error and leaves the original evidence and pagination intact. Coverage and citation eligibility require both a successful result and acknowledged delivery of that result. An acknowledgement of the batch's error block grants no evidence.

Protected investigators in compact comparative research and generic discovery schedule [progressive evidence capture](#reliability-phase-1--progressive-evidence-capture) when original spans are ready for delivery. Captured findings can reach the parent even when the investigator's finish fails. A [generic synthesis handoff](#reliability-phase-3--evidence-selection-and-efficiency) can carry accepted findings forward with just the latest native tool exchange.

#### Offline example

Run the scripted example with local canonical files. It delegates FY2023 and FY2024 evidence collection, and the FY2024 child asks a grandchild to inspect Item 1A. It prints the tree, findings, original citations, coverage, and shared counters. The scripts illustrate the control flow. Semantic comparison and provider inference are outside this example.

```bash
PYTHONPATH=Code/src python Code/examples/demo_rlm_recursive.py
```

## Reproducing the RLM experiments

Use [the experiment runner](../examples/run_rlm_experiment.py) with [the settings catalog](../examples/rlm_experiments.json). The catalog preserves the recorded question text, model, region, source revision, budgets and retry settings for all six saved question runs. It also preserves the full-corpus profile, intent, discovery phrases and per-pass limits. Commands in the engineering history below show their original filenames and context.

From a fresh checkout, install Python 3.10 or newer and the project requirements. Install the canonical `data/processed/full-v1/{sections,chunks}.parquet` files using the processed S3 download or acquisition and processing instructions. The filing manifest and company registry are tracked. The runner checks the corpus identity against the saved configuration before opening an AWS session. Offline use requires Git, Python dependencies and the local corpus. It uses no AWS credentials. [Corpus setup and expected hashes](../README.md#download-process-and-validate)

```bash
python -m pip install -r Code/requirements.txt
runner=Code/examples/run_rlm_experiment.py
artifacts=/absolute/path/to/saved-rlm-artifacts
out=.rlm-runs/acceptance

python "$runner" run q045-v2
python "$runner" run q029-v2
python "$runner" run q042
python "$runner" run q024
python "$runner" run corpus-initial
python "$runner" run corpus-continue --checkpoint "$artifacts/rlm-final-corpus-live-checkpoint.json"
python "$runner" run corpus-verify --checkpoint "$artifacts/rlm-final-corpus-continued-checkpoint.json"
```

These are offline preflights. They validate the selected limits and corpus, check any input checkpoint, and print the effective configuration with zero provider attempts. `q045` and `q029` select the earlier trials. The later recordings use `q045-v2` and `q029-v2`. Use `python "$runner" limits rlm-quality-verification-limits` to print a standalone JSON limits file for the existing demos.

### New execution at a selected revision

Provide an authorized AWS profile or role with Bedrock Converse access to `us.anthropic.claude-sonnet-4-5-20250929-v1:0` in `us-east-1`. The runner pins provider settings and inherits the SDK credential chain. Keep credentials outside the workspace. Each live command authorizes one pass and requires a new output directory. The default checkout is the runner's repository. Results from that checkout exercise its current implementation with the archived configuration.

```bash
python "$runner" run q045-v2 --live --output-dir "$out/q045-v2"
python "$runner" run q029-v2 --live --output-dir "$out/q029-v2"
python "$runner" run q042 --live --output-dir "$out/q042"
python "$runner" run q024 --live --output-dir "$out/q024"

python "$runner" run corpus-initial --live --output-dir "$out/initial"
python "$runner" run corpus-continue --live --checkpoint "$out/initial/checkpoint.json" --output-dir "$out/continued"
python "$runner" run corpus-verify --live --checkpoint "$out/continued/checkpoint.json" --output-dir "$out/review-1"
python "$runner" run corpus-verify --live --checkpoint "$out/review-1/checkpoint.json" --output-dir "$out/review-2"
python "$runner" run corpus-verify --live --checkpoint "$out/review-2/checkpoint.json" --output-dir "$out/review-3"
```

An incomplete research pass can exit 1 after saving a usable checkpoint. Inspect it before authorizing continuation. Each verification command reviews outstanding cases with a fresh recorded allowance. Review counts and the number of passes needed can vary. Question presets have no verification phase. Each pass writes `configuration.json`, `report.json`, and `run-summary.json`. It writes `checkpoint.json` when a checkpoint can be formed. The configuration records the actual Git HEAD, the recorded reference revision, tracked runtime changes, corpus identity, provider and SDK retry settings, budget limits and verification policy. The summary reports wall time, incremental usage and cumulative usage where available. Native reports retain per-attempt telemetry where the original demo records it. Use ignored `.rlm-runs/` or a directory outside the checkout. Existing output directories and input checkpoints are protected from overwrite.

For a rerun of the original code, use a separate checkout at the revision in the catalog. For example, this selects the audited full-corpus revision. Add `--source-root "$old"` to each authorized command to execute that revision.

```bash
old=/absolute/path/to/rlm-historical-worktree
git worktree add --detach "$old" 44d9eba50e4c6111aaed63cac908576b2d783133
mkdir -p "$old/data/processed"
ln -s "$PWD/data/processed/full-v1" "$old/data/processed/full-v1"
python "$runner" run corpus-initial --source-root "$old"
```

Use the same procedure with the question preset's `git_head` for a historical question rerun. The saved question configs record model, region and retries. The runner uses the documented 20-second timeout, 1,024-token normal cap and provider-default sampling for settings absent from those files. The full-corpus reference revision comes from the historical audit. Individual legacy verification reports lack a revision and deployed-model attestation. A live rerun generates a new result. Provider-side model changes, sampling, latency and historical dependency versions can prevent bit-for-bit reproduction.

### Recorded results and offline checkpoint replay

[The compact historical results and artifact checksums](../examples/rlm_history/results.json) identify the external inputs by original filename and SHA-256. Obtain those reports and checkpoints from whoever retained the historical runs and keep them outside tracked source. The files can be placed together in `$artifacts`. A fresh checkout contains the catalog and summaries. The full reports, checkpoints and SEC Parquet files are distributed separately. Raw provider traffic was outside the captured artifacts. Offline replay reconstructs output from the saved ledger with the selected local code and uses zero provider calls.

```bash
export PYTHONPATH=Code/src:Code/examples
history=Code/examples/rlm_history
set -o pipefail
python "$history/evaluate.py" "$artifacts/rlm-final-review-pass3-checkpoint.json" |
  diff -u "$artifacts/rlm-final-evaluation.json" -
python "$history/publication_replay.py" "$artifacts"
python "$history/positive_controls.py" "$artifacts/rlm-amzn-googl-quality-live.json"
python "$history/recovery_replay.py" "$artifacts"
python "$history/amd_delivery_replay.py" "$artifacts"
python "$history/milestone_measurements.py" "$artifacts/rlm-acceptance-corpus-live.json"
```

Use `python "$runner" replay "$artifacts/rlm-generalization-q045-v2-checkpoint.json"` to project a single saved question checkpoint. The replay records zero current attempts separately from the checkpoint's recorded usage. The original q029 trial failed interpretation and produced a report without a checkpoint.

The final evaluator reads the final reviewed checkpoint. Publication replay also reads the continued full-corpus checkpoint and report, the saved final review report and the two descriptive checkpoints named in the artifact catalog. Recovery replay uses the AMD and Amazon–Alphabet quality reports and checkpoints with a scripted verifier. The AMD delivery replay reconstructs missing search arguments to test request shape. For its original controller and schema sizes, use `PYTHONPATH="$earlier/Code/src:$earlier/Code/examples"` with a worktree at `71c6733` and the same corpus. Local timing in the measurement utility will vary. The original acceptance audit compares legacy answer text and therefore uses the historical renderer.

```bash
PYTHONPATH="$old/Code/src" python "$history/acceptance_audit.py" "$artifacts"
```

## Benchmark and router integration

Use `evidenceroute.research.rlm.natural_language.generate_rlm_answer` for the shared `ResearchResponse` defined in `schemas.py`. Use `research_question` when the caller also needs diagnostics. Reuse a `CorpusEnvironment` across questions. Configure a `RecursiveResearch` runner with a fresh client factory, such as `lambda _: BedrockRootClient.from_env(disable_retries=True)`, and explicit `CorpusLimits`. [Question demo](../examples/demo_rlm_question.py)

```python
from evidenceroute.research.rlm.natural_language import research_question

result = research_question(question, runner, limits=limits, max_groups=2)
response = result.response
research = result.research
```

Allow for interpretation and at least one full tree allocation in `limits`. Use `interpreter_factory` to substitute a scripted interpreter offline. The natural-language path handles descriptive SEC reviews and supported two-year AI-infrastructure comparisons. If `research` is absent, record `result.interpretation.outcome` and overall usage. Ambiguity, unsupported scope, failure and exhausted resources have different meanings from an evidence-based abstention.

For a fixed-scope experiment, resolve a caller-supplied `ResearchIntent` into a `ResearchPlan` and call `execute_corpus_research(plan, runner, limits=limits, discovery=spec)` with a `DiscoverySpec` for the scoped answer path. Record which entry point was used since fixing scope bypasses interpretation.

| Integration field | Source |
| --- | --- |
| Question and run identity | Keep the harness's `question_id` and the original question. Attach `research.run_id` when a research result exists. |
| Answer and original SEC citations | Use `response.answer` and `response.citations`. The response uses `strategy="rlm"` and resolves answer citations to canonical `Chunk` records. Generic conclusions cite their bound chunks. Exact excerpts, span IDs, and the wider citation inventory remain in `research`. |
| Verification status | The question API returns `not_checked`. Provenance checks confirm source identity and delivery. Independent semantic review runs under its own allowance and has its own report. |
| Scope, coverage and uncertainty | Keep `research.coverage.required_target_count`, per-target access, missing requirements and `research.groups` with pending reasons. Read `Finding.uncertainty`, `Finding.conflict`, analysis status and comparison outcomes. Retained findings and discovered chunks may extend beyond the answer's citations. |
| Completion and errors | Keep `execution_status`, `research_status`, `stop_reason` and errors. Execution is `finished` when at least one batch ran and no required group remains pending. Research may still be `incomplete`. `unverified` records that the pipeline found no tracked incompleteness and leaves semantic certainty unresolved. |
| Usage and latency | Use `result.usage` for interpretation plus research, or `research.usage` for research alone. Record reported tokens, estimates, missing-counter counts, provider attempts and `elapsed_seconds`. The overall timer starts after the corpus is loaded. |

Verification is optional. When a research result exists, call `create_checkpoint(corpus, result)`, then `verify_checkpoint(checkpoint, corpus, verifier, limits=verification_limits)` under a separate allowance. Attach the result with `record_verification` to obtain `verification_report` and combined usage. Preserve the original result separately if the interface needs its exact answer text. The checkpoint stores structured research state and coverage. Use explicit continuation for a chosen evidence gap.

Map the result inside the existing benchmark by its question ID. Compare original citation IDs with supporting evidence groups and score answer quality and abstention separately. Citation IDs are sorted for reporting and carry no retrieval rank for MRR or ranked top-K metrics. Keep the question inputs, budget and verification policy fixed across comparable trials. The router can treat `corpus_wide` as a candidate for RLM and use the existing strategy dispatch. Routing confidence describes predicted scope. Use held-out answer, evidence, latency and usage results to assess the strategy choice. [Benchmark guide](evaluation.md) · [Routing guide](routing.md)

## Course setup with Amazon Bedrock

Bedrock is AWS's managed model API. EvidenceRoute uses Boto3's `bedrock-runtime` client to sign and send Converse requests. AWS authentication and **Claude Sonnet 4.5** access were verified for the course account in `us-east-1`. The account's IAM permissions denied Sonnet 4.6. [AWS Converse API](https://docs.aws.amazon.com/bedrock/latest/userguide/conversation-inference.html)

| Setting | Behavior |
| --- | --- |
| `BEDROCK_MODEL_ID` | Required. The verified Sonnet 4.5 profile is `us.anthropic.claude-sonnet-4-5-20250929-v1:0`. |
| AWS region | `BEDROCK_REGION`, then `AWS_REGION`, then the Boto3 session region, which can come from `AWS_DEFAULT_REGION` or an AWS profile. |
| AWS credentials | Boto3's standard provider chain. For manually supplied temporary environment credentials, supply `AWS_ACCESS_KEY_ID`, `AWS_SECRET_ACCESS_KEY`, and `AWS_SESSION_TOKEN` together. Use `AWS_PROFILE` for an externally configured profile. Environment credentials can take precedence over a profile. |
| `CLAUDE_TIMEOUT_SECONDS` | 20 seconds by default. Each attempt caps its connect and read timeouts by remaining run time. |
| `CLAUDE_MAX_OUTPUT_TOKENS` | 1,024 generated tokens per response by default. |
| `CLAUDE_MAX_RETRIES` | One retry per decision by default, configurable from zero to two. |
| `CLAUDE_TEMPERATURE`, `CLAUDE_TOP_P` | Omitted by default. At most one can be set when supported by the selected model. |

Other accounts and profiles require their own region and `bedrock:InvokeModel` permissions. [Converse API permissions](https://docs.aws.amazon.com/bedrock/latest/APIReference/API_runtime_Converse.html)

Course credentials reportedly expire about every four hours. Manually supplied environment credentials do not refresh automatically. On expiry, obtain a fresh credential set from the course issuer, replace all three values in the shell environment or externally managed profile, and start a new process. Remove stale environment credentials if switching to a profile. The application delegates credential retrieval and any provider-supported refresh to Boto3. Keep credentials outside the repository and leave SDK wire debugging off when using real credentials. Expired or missing credentials, invalid authentication, access denial, and provider request configuration errors end the affected invocation without retries and appear as sanitized trace codes. [Boto3 credential provider chain](https://docs.aws.amazon.com/boto3/latest/guide/credentials.html)

The optional demo starts with one search hit for a NVIDIA FY2024 risk disclosure. It reports the configured limits, coverage, citations, request attempts, tokens, latency, and stop reason. The `--trace` flag adds requested actions, validated arguments, errors, evidence IDs, and observation delivery status. It omits raw tool-result text. The `--live` flag authorizes provider calls.

```bash
BEDROCK_REGION=us-east-1 BEDROCK_MODEL_ID=us.anthropic.claude-sonnet-4-5-20250929-v1:0 \
  PYTHONPATH=Code/src python Code/examples/demo_rlm_claude.py --provider bedrock --live --trace
```

Direct Anthropic Messages remains available through `--provider anthropic --live` for environments with a separate `ANTHROPIC_API_KEY`. It uses optional `ANTHROPIC_BASE_URL` and `CLAUDE_MODEL` (default `claude-sonnet-4-6`) and shares the `CLAUDE_*` request limits above.

## Design decisions and trade-offs

| Decision | Trade-off |
| --- | --- |
| RLM-01 · Validated local snapshot | Canonical schemas and defensive copies preserve text and offsets. Loading the snapshot uses more memory than streaming. |
| RLM-02 · Exact pages and BM25 | Results are reproducible with chunk-ID tie breaking and a lazy index. Lexical search can miss different wording. |
| RLM-03 · Typed, allowlisted tools | The same argument models define schemas and validate requests. Adding operations requires a registry change. |
| RLM-04 · Whole-result byte handling | Rejecting oversize results preserves offsets and provenance. A smaller page may require another turn. |
| RLM-05 · Separate access, scope and analysis | Acknowledged pagination measures access. An unspecified requirement stays unknown, and analysis is model-reported. |
| RLM-06 · Native tool batches | Preserve assistant messages and result IDs in order. A recovery response consumes a turn, and each admitted operation consumes its own tool slot. |
| RLM-07 · SDK credential and timeout handling | Boto3 resolves credentials and the application owns retries. Blocking calls can overrun the cooperative deadline. |
| RLM-08 · Per-attempt telemetry | Report available input, output, cache and latency counters. A lost provider response can leave usage and delivery unknown. |
| RLM-09 · One-chunk defaults | Small observations conserve context and can require more turns. Explicit chunk pages can request up to ten. |
| RLM-10 · Sequential delegation with shared ceilings | The budget spans siblings, and document/section pairs are indivisible below the root. |
| RLM-11 · Original excerpts and declared use | Children share validated excerpts. Parents can read more within their scope when the excerpt is insufficient. |
| RLM-12 · Reserved finish capacity | Fixed shares protect siblings and can leave capacity unused. Unused child slots return to root investigation. |
| RLM-13 · Protected finish and replay | Named tool choice is provider-dependent. Replaying valid history after truncation preserves context and ends investigation early. |
| RLM-14 · Metadata-defined scope | Scheduling can cover a bounded slice. Unresolved and pending targets stay in the denominator. |
| RLM-15 · Canonical coverage union | Union whole chunks by ID and character ranges by document/section. Parent excerpts carry narrower access. |

## Resource limits and verification

The default root budget is 20 model iterations, 12 tool attempts, 24,000 UTF-8 bytes per observation, and 30 seconds. Environment pages allow up to 25 metadata rows, 10 original chunks, or 4,000 characters of section text. Search queries allow up to 1,000 characters.

| Limit | What it controls |
| --- | --- |
| Model iterations and corpus tool calls | The demo defaults to 6 decisions and 4 local tool attempts. Change them with `--max-iterations` and `--max-tool-calls`. An oversized response spends a tool attempt. A valid finish can still be accepted after the tool budget is spent. |
| Observation bytes | The demo defaults to 6,000 UTF-8 bytes per serialized tool result. Change it with `--max-response-bytes`. The dispatcher rejects an oversized result as a whole. Retry with the suggested limit at the same offset and filters. Advance using `next_offset` from a successful page. |
| Tokens | `CLAUDE_MAX_OUTPUT_TOKENS` caps generated tokens per provider response. Input tokens include the question, tool schemas, and conversation history. Observation bytes affect how much text enters that history, and token counts are measured separately by the provider. |
| Provider quotas | Bedrock enforces service quotas independently of the demo. Raising a local limit does not change the account's throughput or access. |
| Deadline | `--deadline-seconds` defaults to 45 seconds. The loop passes the remaining time to provider attempts and discards late decisions. |

## Engineering case study · Resource-aware tool calling

### From a failed run to a testable hypothesis

The original live Sonnet 4.5 demo found ten chunks about NVIDIA FY2024 supply-chain risk, delivered zero chunks, and exhausted four corpus tool attempts without an answer. Its five API requests succeeded. The controller reported `tool_call_limit`, the application stop for a spent local tool budget. Bedrock accepted the requests, and the run recorded no provider quota rejection. That evidence identifies the observed termination as local even though Bedrock independently enforces request and token quotas.

The discrepancy between `search_discovered` and `visible_chunks` located the problem between retrieval and model delivery. The dispatcher can record evidence IDs from a search before it serializes the result. It checks the entire JSON observation in UTF-8 and returns a bounded error if it exceeds the cap. The original search default requested ten chunks, while the demo allowed 6,000 bytes. Discovery could therefore succeed while the model received an error observation with no evidence.

1. **Narrow the live request.** A diagnostic explicitly asked for `limit=1` on the existing implementation with the same budgets. It finished with two model decisions, one corpus tool call, zero step errors, and original chunk `d21883065d62ee6692558dfe` cited in an answer about NVIDIA supply-chain risks.
2. **Reproduce locally at the dispatcher.** The canonical NVIDIA FY2024 Item 1A search produced the following measurements. Serialization at a larger cap exposed the size of the full candidate observation, and repeating the dispatch at 6,000 bytes tested what would reach the model.

| Search page | Serialized success observation | Evidence returned under the 6,000-byte cap |
| --- | ---: | ---: |
| Ten hits | 20,285 bytes | 0 chunks |
| One hit | 2,219 bytes | 1 chunk |

The original live summary did not record individual tool errors. The offline reproduction establishes a mechanism consistent with the original symptoms. It cannot reconstruct the exact sequence of failures in that run.

### Solution and trade-offs

The model-facing `search_chunks` and `read_chunks` defaults now request one whole chunk. Explicit pages up to ten remain available. The tool descriptions expose the run's byte cap, and the demo question explicitly asks for a one-chunk search. If a page exceeds the cap, the dispatcher reports `response_too_large` with the measured size, cap, and a smaller suggested limit where possible. With a very small error budget, the dispatcher drops details as needed to keep even the error bounded.

The model can retry at the **same offset and with the same filters**. It advances only with `next_offset` from a successful page. Rejecting the whole result keeps original chunk text and provenance intact, avoids skipping results, and leaves rejected hits out of citation eligibility. If a single whole chunk cannot fit, a short section window can still help inspect the text.

Raising the tool-call budget would allow more attempts without addressing whether a page fits. Raising the observation cap could make larger pages fit and would allow more evidence to be replayed in subsequent requests. Starting small suits a question that needs one cited disclosure. Broad research may need more calls, or it can explicitly ask for larger pages when the budget permits. The demo retains configurable limits and adds `--trace` for per-step diagnostics. Regression tests verify the byte cap, whole-result rejection, same-offset recovery, original chunk contents, pagination, and the difference between discovered and delivered evidence.

### Measured live runs

The original demo and the updated committed demo at `a0ab13f` used Claude Sonnet 4.5 through Amazon Bedrock in `us-east-1` for the NVIDIA FY2024 supply-chain question. Both allowed **6 model iterations, 4 corpus tool attempts, 6,000 bytes per observation, a 45-second overall deadline, and 1,024 maximum output tokens per provider response**. The updated run kept these limits and used `--live --trace`.

| Metric | Original demo | Updated demo | Reduction |
| --- | ---: | ---: | ---: |
| API calls | 5 | 2 | 60.0% |
| Corpus tool calls | 4 | 1 | 75.0% |
| Input tokens | 13,843 | 6,116 | 55.8% |
| Output tokens | 685 | 491 | 28.3% |
| Total reported tokens | 14,528 | 6,607 | 54.5% |
| Execution time | 11.9599s | 9.0706s | 24.2% |
| Accepted original citations | 0 | 1 | N/A |
| Stop reason | `tool_call_limit` | `finished` | N/A |

The updated demo delivered and cited original SEC chunk `d21883065d62ee6692558dfe` with zero provider or tool errors. These are two individual live runs, with no controlled benchmark, repeated trials, or statistical significance. The updated question explicitly requested a one-chunk search, and several implementation changes shipped together. The percentages describe this pair of runs only. They establish neither the effect of any one change nor measured monetary savings. Cost would require applicable pricing and billing data. The accepted citation validates provenance and delivery. Independent semantic correctness of the answer's claims remains unverified.

### Token consumption and context growth

| Model request | Input tokens | Output tokens | Total tokens | Purpose |
| --- | ---: | ---: | ---: | --- |
| 1 | 2,720 | 156 | 2,876 | Tool selection |
| 2 | 3,396 | 335 | 3,731 | Evidence-based answer synthesis |
| Total | 6,116 | 491 | 6,607 | Complete run |

The first request already carries system instructions, tool names and schemas, the user question, and provider-specific framing before the model retrieves any SEC text. Subsequent requests resend that context and replay assistant messages, tool-use IDs, and observations. A larger evidence page adds text and metadata to later inputs. Even error-only observations grow the history. The original failed demo's input token counts progressed **2,410 → 2,599 → 2,772 → 2,946 → 3,116**. These totals illustrate growth without isolating the contribution of any one prompt component.

Character limits bound source-text windows. UTF-8 byte limits measure the full serialized observation, including JSON and metadata. Input tokens count the material the model receives after provider tokenization. Output tokens count what it generates. Multibyte characters, JSON framing, and tokenization prevent a fixed conversion between these units. Local tool and byte caps govern application work, the output-token limit applies to one provider response, and Bedrock quotas govern service throughput separately.

Both compared runs reported zero cache-read and cache-write tokens. Provider-managed **KV caching** stores attention key and value state during inference. **API prompt caching** exposes reuse of eligible prompt prefixes across requests. The adapters replay normal conversation history and omit explicit cache controls, so prompt caching remains outside the measured baseline. Repeated system instructions and tool schemas make stable prefixes candidates for a later experiment, subject to model support, cache lifetime, and billing rules. Neither run demonstrates a caching-related improvement. [Bedrock prompt caching](https://docs.aws.amazon.com/bedrock/latest/userguide/prompt-caching.html)

### Reproduce the size check offline

With the local canonical manifest and Parquet files available, run from the repository root. This calls the local dispatcher only. The live command in the course setup section is the opt-in path for the committed demo.

```bash
PYTHONPATH=Code/src python - <<'PY'
import json
from evidenceroute.research.rlm import CorpusEnvironment
from evidenceroute.research.rlm.tools import CorpusToolDispatcher

corpus = CorpusEnvironment()
filing = corpus.list_filings(ticker="NVDA", fiscal_year=2024).items[0]
for limit in (10, 1):
    arguments = {
        "query": "supply chain", "limit": limit,
        "filters": {"document_ids": [filing.document_id], "section_ids": ["item_1a"]},
    }
    full = CorpusToolDispatcher(corpus, max_response_bytes=100_000).dispatch("search_chunks", arguments)
    capped = CorpusToolDispatcher(corpus, max_response_bytes=6_000).dispatch("search_chunks", arguments)
    print(limit, len(full.content.encode("utf-8")), json.loads(capped.content)["ok"],
          [ref.chunk_id for ref in capped.evidence])
PY
```

## Recursive milestone verification

The canonical offline demonstration collected one NVIDIA Item 1A excerpt for each fiscal year. It ran this actual execution tree:

```text
root (depth 0) · collect FY2023 and FY2024 evidence
├── child-1 (depth 1) · FY2023 Item 1A, read original chunk 2453efcba37d6147f94551b6
└── child-2 (depth 1) · FY2024 Item 1A and Item 1 assigned, return grandchild excerpt
    └── child-3 (depth 2) · FY2024 Item 1A, read original chunk 0bbb6e2ac7257dd27e1b84f5
```

The run used **4 model sessions, 9 decisions, 3 delegations, 4 partition assignments, 2 corpus tool attempts, and 0 provider attempts**. Maximum observed depth was **2**. The root finished with the two original citations shown above and **partial coverage**. FY2024 Item 1 remained unread. Scripted decisions verified control flow, fresh conversations, scope checks, evidence transfer, and accounting without relying on model behavior. Effective recursive research with a real LLM still needs live validation against appropriate baselines.

| Verification | Recorded result |
| --- | --- |
| Focused RLM suite | 95 passed, 1 warning in 2.06s |
| BM25, corpus retrieval, RAG provenance, and canonical corpus integrity | 40 passed, 1 warning in 17.65s |
| Scripted canonical recursive demo | Exit 0, stop reason `finished` |
| Separate full-corpus SentenceTransformer integration run | 1 passed, 2 warnings in 119.77s, outside the focused and related runs |

The focused and related runs each reported the existing AnyIO pytest deprecation. No live or paid model calls were made during recursive implementation. From the repository root, reproduce the test suites with:

```bash
export PYTHONPATH=Code/src AWS_EC2_METADATA_DISABLED=true HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
python -m pytest -q Code/tests/test_rlm_{recursive,controller,environment,claude,bedrock}.py
python -m pytest -q Code/tests/test_retrieval_bm25.py Code/tests/test_retrieval_corpus.py \
  Code/tests/test_rag_corpus.py Code/tests/test_corpus_regression.py::test_exported_canonical_corpus_integrity
```

### Corpus-wide planning verification

```bash
PYTHONPATH=Code/src python Code/examples/demo_rlm_plan.py --max-depth 1 --max-delegations 8 --max-partitions 16
```

The [issue #16 question](https://github.com/ibrahimhamza01/EvidenceRoute/issues/16) asks which companies introduced an AI-related infrastructure risk in FY2024 that was absent in FY2023. The scripted interpretation keeps those years and infers all corpus companies, Item 1A, and comprehensive review. The local snapshot contains 25 companies and 75 filings. The planner resolved **50 of 50** required Item 1A targets in **25 groups**, with **zero missing requirements**. The example limits of 8 delegations and 16 pair assignments cannot admit the full plan in one run. The demo made zero provider attempts and assessed no evidence.

`python -m pytest -q Code/tests/test_rlm_*.py` passed with **159 passed, 1 warning in 3.39s**. The related retrieval, provenance, and canonical integrity regressions recorded **40 passed, 1 warning in 18.59s** using the commands above. Both warnings were the existing AnyIO pytest deprecation. The existing scripted recursive demo also exited successfully with two original citations and zero provider attempts.

### Bounded multi-company execution and coverage

```bash
PYTHONPATH=Code/src python Code/examples/demo_rlm_planned_research.py
```

The scripted run admitted AAPL and AMD and kept 23 groups pending. The two children ran the same targeted search once per fiscal year and delivered four findings that the root cited using original SEC chunk IDs. The report counted **4 partial and 46 untouched targets** out of **50**, **4 of 3,038** unique whole chunks, and **0 of 4,005,903** characters delivered through section windows. The runner recorded 3 sessions, 9 decisions, 2 delegations, 4 corpus attempts, 4 pair assignments, and zero provider attempts. The root stopped `finished` while the research answer remained `incomplete`. The scripts demonstrate candidate retrieval and synthesis plumbing. The excerpts leave the novelty question unanswered.

The ledger distinguishes search discovery, acknowledged whole chunks, acknowledged section windows, and delivered excerpts. It records findings generated, acknowledged, and used, alongside assignment and model-reported analysis outcomes. Access is `complete` when either the canonical chunk inventory or the full section character range was delivered, with separate completeness flags for both measures. An acknowledged read by a child that later fails still contributes to access telemetry. Root citations still depend on evidence delivered to the root and the runner's existing validation. Complete access establishes neither semantic correctness nor that a risk was absent.

Verification recorded **167 focused RLM tests passed, 1 warning in 7.26s** and **40 related regressions passed, 1 warning in 17.86s**. Both warnings were the existing AnyIO pytest deprecation. The original scripted NVIDIA demo still exited successfully with two citations and zero provider attempts.

#### Opt-in live two-company experiment

Scope interpretation remains scripted. The plan keeps all 25 companies and 50 Item 1A targets, while the runner initially admits AAPL and AMD for both years. Bedrock Claude chooses the retrieval queries and investigation steps. Each child receives guidance to compare the same risk across years, return short verbatim quotes with original IDs, disclose uncertainty and partial coverage, and avoid inferring absence from a search miss. The root is asked to limit its synthesis to the assigned evidence.

```bash
BEDROCK_REGION=us-east-1 \
  BEDROCK_MODEL_ID=us.anthropic.claude-sonnet-4-5-20250929-v1:0 \
  CLAUDE_MAX_OUTPUT_TOKENS=1024 PYTHONPATH=Code/src \
  python Code/examples/demo_rlm_planned_research.py --live --trace
```

Defaults allow depth 1, two delegations, four pair assignments, 12 shared corpus attempts, 18 provider attempts, a 100,000 reported-token threshold, and 180 seconds for both shared and local deadlines. The root and each child initially get six provider attempts. Each allocation now reserves two for protected finalization, leaving four for investigation. Local defaults are six decisions and six tool attempts per invocation. `--help` lists configurable limits. The experiment keeps the 6,000-byte observation cap and zero provider retries. Investigation defaults to 1,024 output tokens via `CLAUDE_MAX_OUTPUT_TOKENS`. Protected finalization defaults to 2,048 output tokens and requires named finish-tool choice. The existing reservation preflight rejects infeasible allocations before any provider client starts.

The JSON reports the full and admitted scopes, invocation outcomes, pending groups and per-target coverage, provider tokens and latency, and original citations. Findings and their acknowledged delivery are recorded separately from declared use. `--trace` adds per-step provider and tool details. Exit `0` requires both whole-company delegations, a finished child and acknowledged findings for both years per company, and a finished root synthesis citing original evidence from those findings and declaring the finding IDs used. An unsupported or missing year produces structural status `incomplete` and exit `1` even if the root finishes. Structural success still leaves the corpus-wide `answer_status` incomplete and `semantic_claims_verified` false.

##### First live run and quotation correction

Run `2a38409af02e4f4fbdbd54b21c3afba0` delegated both whole company groups and exercised research-wide access accounting. Of 25 companies, 23 remained pending. Four of 50 targets had partial access and 46 were untouched. The ledger recorded 13 unique acknowledged whole chunks out of 3,038 required, with 292 chunks in the admitted inventory. The run used 3 sessions, 16 decisions, 16 provider attempts and responses (13 investigation and 3 protected finish), 12 corpus attempts, and 4 pair assignments. It reported 77,835 input and 5,018 output tokens (82,853 total), 62.6930 seconds elapsed, and 58.409 seconds summed provider latency. No provider errors, retries, or truncation occurred.

Each child used five investigation attempts and its single protected finish. Both finishes failed exact quotation validation. The root then made two direct Apple searches, exhausted the shared corpus allowance, and also failed quote validation. All three protected requests selected `finish_research`. The run ended structurally `incomplete`, with zero validated findings or final citations and root stop `budget_exhausted` / `finalization_attempt_limit`.

| Submitted evidence | Canonical comparison |
| --- | --- |
| Apple `1b31d472397f437ab1975947` and `e4bf3d03444b5f8b4e1614e3` | The inserted `...` skipped the list from `antitrust` through `intellectual property ownership and infringement` before `digital platforms`. Neither quote was contiguous. |
| AMD `483314af3b949a29920abbbf` | The only difference was the straight apostrophe in `customers' ability`. The source uses `customers’ ability`. |
| AMD `e8e013b9b919159fb6168bca` and `fb3d8728e8dba18029424d7a` | Both submitted excerpts were exact contiguous matches. The rejected first quotation prevented accepting the finish. |
| Root `d79cf93171c2e9d56c5a2613`, `9872ded1fcb8eedd58fb2d78`, and `e4bf3d03444b5f8b4e1614e3` | The first quote matched. The other two used `Company's` where the source uses `Company’s`. |

The AMD FY2024 power-and-water disclosure is a candidate infrastructure risk. FY2023 search misses leave its novelty unestablished. The revised instructions distinguish an observed FY2024 risk, comparable FY2023 evidence, possible change needing verification, and insufficient evidence to assess novelty. General AI references alone do not establish an infrastructure risk.

Validation still requires an exact contiguous quote, preserving punctuation and whitespace. Feedback identifies the first failing finding and evidence item and names its chunk only when the invocation can cite it. It supplies no replacement text. The second protected attempt can correct or omit the finding, or return an explicitly incomplete result. It receives the validation error under the original Bedrock tool-use ID and cannot resume investigation. The shared attempt ceiling and output caps are unchanged.

Stubbed Bedrock tests verified correction and repeated rejection within the two finish slots, with original citations and partial coverage preserved. The focused RLM suite recorded **173 passed, 1 warning in 9.22s**. Related retrieval, provenance, and canonical integrity checks recorded **40 passed, 1 warning in 20.73s**. Both suites reported the existing AnyIO pytest deprecation. The scripted NVIDIA and planned demos still ran with zero provider attempts.

##### Second live run and comparative evidence

Run `3925e7f8bc014cb4a3a6cb22a89e6312` recorded 17 provider attempts and responses, 12 corpus attempts, 3 model sessions, and 2 delegations. It reported 84,910 input and 6,590 output tokens (91,500 total) over 70.2815 seconds. The ledger recorded 10 discovered chunks and 9 unique acknowledged whole chunks. One oversized search result was rejected and its undelivered evidence received no access credit. Coverage remained at four partial targets and 46 untouched targets.

The root acknowledged three validated Apple child findings. AMD failed quotation validation on both protected finishes. The root failed its finish on the same AMD quotation issue and reached its six-decision limit with provider capacity unused. The run ended structurally `incomplete` with zero final citations. Compared with the first run, the second delivered three findings instead of zero, acknowledged fewer whole chunks (9 vs. 13), and used more reported tokens (91,500 vs. 82,853) and time (70.2815 vs. 62.6930 seconds). Both runs used 12 corpus attempts and neither produced final citations. The two individual runs do not isolate the effect of the quotation guidance or reservation change.

- **AMD:** The canonical FY2023 Item 1A chunk `043757f52188a8c6fb2a2857` already states that data centers depend on clean water and reliable energy and that shortages could impair customer capacity expansion and use of AMD products and services. FY2024 chunk `483314af3b949a29920abbbf` repeats that risk and explicitly connects it to potential harm to AMD revenue. The FY2023 passage is candidate counterevidence to the claim that the underlying constraint was new in FY2024. These excerpts leave open whether the revenue language changed elsewhere in the filings.
- **Apple:** The child reported insufficient evidence to determine infrastructure-risk novelty. The root inferred novelty from safety and regulatory disclosures. The validated FY2023 quotation itself does not mention AI, and the retrieved evidence did not establish the proposed infrastructure-risk change.

The two-company demo optimization cycle ends here. The next milestone is systematic comparison of the same risk across years, including an explicit search for prior-year counterevidence before making a novelty claim.

At this checkpoint, durable finding storage, independent semantic verification, automated reinvestigation scheduling, live intent interpretation, and comprehensive corpus execution were still pending. This demo executes one bounded slice.

### Systematic comparative research

The original comparative demo scanned the resolved inventory for case-insensitive literal matches. Children receive up to three candidate IDs per authorized section with span hints and a cursor. `list_candidates` returns up to ten IDs for a scoped section. Comparative `search_chunks` returns ranked candidate IDs and span hints. Each call uses one local tool slot and one shared corpus attempt. Candidate IDs grant no evidence or access credit. `get_spans` supplies up to four exact passages from one scoped chunk. `get_chunk` supplies the full text when context is needed.

Comparative chunk observations include compact span IDs alongside the original text. An ID is a pair of character offsets within one canonical chunk. The model selects the pair and Python copies the exact source characters. Selection is limited to acknowledged span IDs or the identical span from a declared, acknowledged child finding. This preserves Unicode and prevents a parent from expanding a delegated excerpt. The existing observation byte cap applies and the legacy exact-quote interface remains available.

Children submit structured relevance and entailment assessments over selected spans. The root can reassess those spans within its existing budget. The model judges whether both years describe the same mechanism, including when the wording differs. Python requires relevant supporting spans from both years for `comparable_both_years` and checks references, issuer and year. Contradictory assessments can yield `conflicting`. Later-year support without an established earlier match yields `possible_new_needs_review`. This provisional outcome leaves novelty unresolved. Independent verification remains separate.

```bash
PYTHONPATH=Code/src python Code/examples/demo_rlm_comparative.py
```

With the original eight literal terms, the offline demo scanned **3,038 chunks in 50 Item 1A sections across 25 companies** using 328 local pages and 4,603,503 chunk characters, including overlap. It identified **87 candidate chunks and 118 matching spans**. FY2023/FY2024 candidate chunk counts were **1/1 for AAPL** and **4/6 for AMD**. The AMD script read the FY2024 water-and-power passage and then the canonical FY2023 counterpart. Two chunks were delivered and assessed, both original citations reached the root, and the scripted root classified the constraint as comparable across both years. The FY2024 excerpt explicitly adds a potential revenue impact. The selected passages concern data centers generally and leave the AI-specific link unestablished. This demonstration used 3 sessions, 7 decisions, 2 corpus attempts, and zero provider attempts. Corpus-wide research remained incomplete.

The baseline live runs below used scripted intent, a two-group cap, 18 provider attempts, 12 corpus attempts, protected finalization, and zero provider retries.

The first live run, `fdd6cd9d72d14c708bfdc36e2b3b05a1`, scanned all **3,038 chunks across 50 sections and 25 companies** in **0.0568015 seconds**, finding **87 candidate chunks and 118 matching spans**. The root used one model session, one decision, and one Bedrock request with one response. The request took **3.1933 seconds** and reported **5,190 input and 374 output tokens**. The run stopped with `model_error` before any delegation or corpus operation, with zero delivered chunks, findings, or citations and no budget exhaustion. The saved report contains neither the decoder error nor the provider tool requests, so the exact live failure remains unknown.

The adapter did reject Converse tool-use IDs containing periods or colons, even though AWS allows both in requests and results. A stubbed comparative run reproduces that rejection with a native delegation batch. The adapter and batch validator now preserve those IDs through execution and result delivery. The saved report does not establish that this defect caused the live failure. Comparative reports now include per-step error codes and allowlisted provider stop reasons by default. `--trace` reuses the recursive trace for sanitized tool requests, validation errors, and invocation stops, without serializing private reasoning or raw provider messages. [AWS tool-use IDs](https://docs.aws.amazon.com/bedrock/latest/APIReference/API_runtime_ToolUseBlock.html) [AWS tool-result IDs](https://docs.aws.amazon.com/bedrock/latest/APIReference/API_runtime_ToolResultBlock.html)

The second live run, `6aa5276f4e65486484f85090bfc01ac7`, completed the same 25-company, 50-section, 3,038-chunk scan. Bedrock returned `tool_use` and the decoder counted five operations in the first reply. The first four recorded requests were `get_chunk`. The decoder raised `tool_batch_limit`, confirming the cause of this run's `model_error`. No tools ran, no children started, and no evidence was delivered. The request reported 5,190 input tokens, 322 output tokens, and 2.902 seconds of provider wall time.

The fix rejects all five requests and sends a matching error for every ID before asking for a corrected turn. The investigation prompt also states the four-operation limit. If necessary, feedback drops the prose and retains the error code and numeric limit for each ID. If even that complete reply cannot fit the configured byte cap, the invocation stops. The experimental budgets and evidence rules are unchanged. Recovery has been exercised with native Bedrock stubs and remains unverified live.

The third live run, `5ae02fdd1d154776801963e39e521f57`, finished in **19.6014 seconds** with **3 provider attempts, 19,512 reported tokens, 6 corpus attempts, and 4 original citations**. It verified live source-backed span selection and structured comparative finalization. The root investigated directly with zero delegations, so recursive comparative execution remains unverified live. Both investigation batches had four requests. Oversized tool-request recovery was not exercised. Two executed corpus observations exceeded the batch observation limit, and two later requests were skipped at the local tool limit.

Both company comparisons returned `insufficient` rather than asserting novelty. Apple cited both years, while AMD cited only FY2023. One AMD assessment labeled AI accelerator demand `infrastructure` and `supports` even though its rationale described a market opportunity rather than an infrastructure risk. The run finished with research status `incomplete`. Scanning all 3,038 chunks for lexical candidates did not establish comprehensive semantic coverage.

Offline verification recorded **198 focused tests passed, 1 warning in 10.91s** and **40 related retrieval, provenance, and canonical integrity tests passed, 1 warning in 17.71s**. The warning was the existing AnyIO pytest deprecation. Bedrock stubs covered complete rejection and correction at five and sixteen calls, repeated rejections through protected finalization, duplicate and malformed requests, and the protocol and byte ceilings. The scripted comparative demo still scanned 3,038 chunks, finished with two citations and `incomplete` research status, and made zero provider attempts.

#### Delegation-first execution and budget profiles

The baseline at `3605854` produced four citations with zero delegations and no AMD FY2024 citation. The root now starts comprehensive plans with `delegate_research` as its only advertised tool. Python rejects direct reads, premature finishes, split groups, and duplicate initial assignments. The assignment restriction applies to the entire provider reply, including a batch that attempts the last unassigned group. An initial attempt counts when the host creates the child invocation. A failed child stays visible and does not block subsequent assignments. After all groups have an attempt, the root can synthesize or use remaining capacity for scoped reads and whole-group reinvestigation. When assignment capacity runs out, the root can finalize an incomplete answer if finish capacity remains. Set `delegation_first=False` to use the previous model-directed behavior.

| Setting | `diagnostic` (default) | `expanded` |
| --- | ---: | ---: |
| Company groups / depth / delegations / pair assignments | 2 / 1 / 2 / 4 | 2 / 1 / 2 / 4 |
| Shared provider attempts / attempts per child | 18 / 6 | 36 / 12 |
| Shared corpus attempts / reported-token threshold | 12 / 100,000 | 30 / 200,000 |
| Shared and local deadline | 180 s | 300 s |
| Local decisions / tool calls / response byte cap | 6 / 6 / 6,000 | 12 / 12 / 16,000 |
| Protected finish attempts / output tokens / tool choice | 2 / 2,048 / required | 2 / 2,048 / required |
| Root / child finalization token headroom | 12,000 / 12,000 | 24,000 / 24,000 |
| Protected request timeout / timeout retries | `CLAUDE_TIMEOUT_SECONDS` / 0 | 60 s / 1 |
| Post-assignment root tool calls | 2 | 2 |

The diagnostic profile retains the baseline shared ceilings. The expanded profile starts the root and each child with ten investigation attempts and two reserved finish attempts. Its 30 shared corpus calls can accommodate both children's maximum of 12 local tools each and the root's two follow-up calls. The existing allocation can return unused child attempts to the root within the configured ceiling. Execution batches remain capped at four and protocol recovery at sixteen.

Use `--profile-file` to load JSON with `max_groups`, `shared_limits`, `local_limits`, and `finalization`. The optional `max_root_reinvestigation_calls` defaults to two. `finalization` accepts `root_token_headroom`, `child_token_headroom`, `finalization_timeout_seconds`, and `finalization_timeout_retries`. Validation checks provider and token reservations, root decisions and tool slots, depth, pair capacity, and the minimum corpus allowance of one retrieval per year per group before the runner creates a provider client. The three-group offline run used the expanded profile with `max_groups=3`, `max_delegations=3`, `max_partitions=6`, and `max_provider_attempts=42`.

`execution_status` records whether the root accepted a finish. `recursive_comparative_status` also requires an acknowledged child result for each admitted group and declared use of delegated evidence when any child delivers findings. An investigator may abstain. The ledger retains failed initial attempts and any successful reinvestigation. `evidence_years` and `both_years_contributed` describe the assessed spans in each comparison. `root_cited_years_by_company` shows which fiscal years reached the answer's citations. The report also shows delivery failures, provider errors, unassigned groups, and pending scope.

The comparison resolver treats an infrastructure label without a stated risk connection as uncertain. An accelerator-demand passage needs a source-backed link to the risk mechanism. A final response accepts up to three structured comparisons and eight findings. Broader reporting needs consolidation across bounded runs.

Run the expanded profile manually from the repository root with authorized Bedrock credentials.

```bash
BEDROCK_REGION=us-east-1 \
  BEDROCK_MODEL_ID=us.anthropic.claude-sonnet-4-5-20250929-v1:0 \
  CLAUDE_MAX_OUTPUT_TOKENS=1024 PYTHONPATH=Code/src \
  python Code/examples/demo_rlm_comparative.py --profile expanded --live --trace
```

**Offline verification.** The focused RLM suite passed **218 tests** and the related regressions passed **53 tests**. Each reported the existing AnyIO pytest deprecation warning. In the expanded Bedrock stub, the root recovered from a truncated assignment reply, delegated both companies, and synthesized four original citations covering both years for each company. The stub recorded eight provider attempts and four corpus attempts. The scripted recursive, planning, planned research, comparative, and Standard RAG demos exited successfully with zero provider calls. Both comparative profiles scanned 3,038 chunks, attempted two groups, and returned two citations. The custom profile attempted three groups. Corpus-wide comparative research remained incomplete.

```bash
export PYTHONPATH=Code/src AWS_EC2_METADATA_DISABLED=true HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
python -m pytest -q Code/tests/test_rlm_*.py
python -m pytest -q Code/tests/test_retrieval_bm25.py Code/tests/test_retrieval_corpus.py \
  Code/tests/test_rag_corpus.py Code/tests/test_rag_citations.py Code/tests/test_rag_prompts.py \
  Code/tests/test_standard_rag.py Code/tests/test_corpus_regression.py::test_exported_canonical_corpus_integrity
python Code/examples/demo_rlm_recursive.py
python Code/examples/demo_rlm_plan.py
python Code/examples/demo_rlm_planned_research.py
python Code/examples/demo_rlm_comparative.py --profile diagnostic
python Code/examples/demo_rlm_comparative.py --profile expanded
python Code/examples/demo_standard_rag.py
```

#### Grounded partial results under shared limits

Expanded live run `2f2882839aca4a7b9c61e7a26463237c`, saved as `rlm-comparative-expanded-v3.json`, delegated both companies in the initial batch. It used **21 provider attempts, 20 responses, 29 corpus attempts, and 202,093 reported tokens in 147.95 seconds**. Apple acknowledged 26 whole-chunk deliveries covering 16 unique chunks. Its protected finish timed out after 20.04 seconds and returned no findings or usage. AMD acknowledged 11 whole-chunk deliveries covering nine unique chunks and returned two source-backed findings that the root acknowledged. Its structure classified the underlying water and power risk as `comparable_both_years`. Its prose opened with a claim of novelty, then stated that the underlying risk appeared in both years. The root requested six follow-up searches for Apple. Five reached the corpus, and the root received 14 whole-chunk deliveries covering 11 unique chunks. A response crossed the 200,000-token threshold by 2,093 and the root stopped without finalizing or citing evidence.

- **Token admission.** Estimate each complete request from its serialized UTF-8 bytes divided by three, rounded up, plus the requested output cap. Investigation must leave the configured reserves for the root and active or initially unassigned children. A blocked investigation can replay its assembled history in finish-only mode. A child finish can use its own reserve while protecting the root and later children. A root finish may use the remaining shared headroom. Estimates count message history and tool schemas. Provider tokenization, request framing, and cache accounting can differ, and missing usage or a single response can still push actual consumption past the threshold. Measured usage stays separate and the configured ceiling is fixed.
- **Timeout and replay.** `CLAUDE_TIMEOUT_SECONDS` defaults to 20 seconds. The expanded override applies 60 seconds to protected finish requests. Bedrock sets both socket timeouts to the smaller of the applicable setting and remaining invocation time. One protected timeout retry can reuse the same request within the attempt, token, and deadline limits. The SDK performs one request per application attempt. The trace records each attempt, including missing usage, and acknowledges tool results only once. A timed-out server request may still have done work. The deadline remains cooperative.
- **Context and follow-up.** The adapters keep native assistant messages and tool-result IDs in order. Comparative searches send IDs and span hints. Acknowledged whole chunks returned again in the same invocation are referenced by ID. Two post-assignment root tool slots bound follow-up even across a batch. The trace records estimated request bytes, effective timeout, and generated observation bytes. The historical report lacks request-size telemetry. Measured locally, the two cited AMD whole-chunk observations were 1,479 and 1,660 bytes. Their exact-span observations were 566 and 636 bytes, and each duplicate whole-chunk reference was 85 bytes.
- **Conclusions and fallback.** The comparative answer renders validated outcomes instead of publishing the model's draft prose. General infrastructure support and the reported AI-specific connection are separate fields. The same-risk finding for the cited AMD spans supports a comparison across fiscal years and leaves the AI-specific link unestablished. If the root cannot finish, `partial_result` exposes only acknowledged child findings and comparisons with original spans, failed groups, and access counts. Root citations and synthesis status remain separate. Formatting and exact-span checks establish provenance and consistency. Independent semantic verification and corpus-wide conclusions remain open.

Offline verification at this stage passed **229 focused RLM tests** and **53 related regressions**, each with the existing AnyIO deprecation warning. Bedrock stubs exercised timeout replay, projected token starvation, measured overshoot, and acknowledged-child fallback.

#### Expanded V4 live checkpoint

V4 (`7489d1f7a57949f5b99880eba68bd149`, `rlm-comparative-expanded-v4.json`) lexically scanned **3,038 chunks across 50 sections and 25 companies**, finding **87 candidate chunks and 118 matching spans**. Both children and the root finished. AMD's first protected finish combined evidence from multiple documents in individual findings, violating the one-document-and-section rule. Its second protected attempt succeeded. The root acknowledged and used four AMD findings, returned four original chunk citations, and classified the assessed data-center power and water constraint as `comparable_both_years`. The exact spans leave the AI-specific connection unestablished. Apple finished with an incomplete assessment and no validated findings. The model did not investigate the other 23 companies.

| Measure | Expanded V3 | Expanded V4 | Observed change |
| --- | ---: | ---: | --- |
| Reported input tokens | 196,764 | 133,818 | 62,946 fewer |
| Reported output tokens | 5,329 | 7,703 | 2,374 more |
| Total reported tokens | 202,093 | 141,521 | 60,572 fewer (30.0%) |
| Recursive wall time | 147.9479 s | 86.4068 s | 61.5411 s less (41.6%) |
| Provider attempts / responses | 21 / 20 | 19 / 19 | 2 fewer attempts |
| Corpus operations | 29 | 26 | 3 fewer |
| Timeouts / attempts missing token usage | 1 / 1 | 0 / 0 | Both zero in V4 |

Both runs used the shared and local ceilings in the expanded column above, including 36 provider attempts, 30 corpus operations, a 200,000 reported-token threshold, and 300-second deadlines. Both reserved two finish attempts with a 2,048-token output cap and required finish-tool choice. V3 used whole-chunk search delivery and shared/local limits for root follow-up, with no dedicated token headroom or finish-timeout override. V4 used compact evidence delivery, two root follow-up calls, 24,000 tokens of headroom each for root and child finalization, and the 60-second protected timeout with one allowed retry. V4 used no retries.

Compact results reduce the filing text repeated in provider history. V4 delivered exact spans from 13 chunks and whole text from two. The root follow-up cap limits repeated investigation after delegation. Token headroom and the longer protected timeout leave room for synthesis and validation correction, as exercised by AMD's second finish. The lower reported input and wall time are consistent with these changes. One run per configuration cannot isolate causes or establish statistical significance. V3's missing usage prevents a complete token accounting, and the reported token difference cannot establish a monetary cost reduction.

The live command above applies to V4. To reproduce the V3 configuration, run the same `--profile expanded --live --trace` command with the earlier implementation and the V3 settings recorded here. Use the same local corpus for both configurations. Results and usage can vary across runs.

`execution_status` and `recursive_comparative_status` both succeeded in V4. `research_status` remained incomplete and independent semantic verification remained false. The public answer now identifies evidence-supported comparisons, states when the validated outcomes leave novelty unestablished, and lists admitted companies with unresolved assessments and companies outside the admitted scope. Possible novelty still requires review. The same scope disclosure accompanies acknowledged-child fallback, and the validated comparisons and original citations remain the source of the answer's claims.

Checkpoint verification passed **230 focused RLM tests** and **53 related regressions**, each with the existing AnyIO deprecation warning. Both offline comparative profiles finished with two original citations, zero provider attempts, and incomplete research status. The regression cases cover an unresolved admitted company, non-admitted scope, tentative novelty, and acknowledged-child fallback.

## Bounded live recursive experiment · Four observed runs

The first live recursive experiment asks Claude to compare one documented supply-chain risk disclosure from NVIDIA's FY2023 and FY2024 filings. It should identify similarities and differences supported by the retrieved evidence and disclose limitations. The demo resolves the two canonical filings and their Item 1A sections locally. These exact document/section pairs are the entire authorized scope. The root is prompted to delegate one separate investigation per year. Each child chooses its own queries and tool actions, starts with small evidence pages, and returns a compact finding with an exact quotation and original chunk ID. The parent synthesizes the delivered findings.

The default demo still runs the scripted offline tree. The `--live` flag opts in to Bedrock. The factory creates a fresh `BedrockRootClient` for each invocation, and the existing `RecursiveResearch` runner binds the shared budget. Depth one permits the two expected children and leaves grandchildren outside the experiment. The controller omits the delegation tool at the depth ceiling and keeps the runtime depth check. Starting with this shallow tree makes failures in delegation, evidence delivery, and synthesis easier to distinguish. A scripted live tool sequence would bypass model-directed decisions. Giving the root a wider corpus would make it harder to attribute evidence and resource use to the two target filings.

### Run comparison

All four runs used Amazon Bedrock with Claude Sonnet 4.5 (`us.anthropic.claude-sonnet-4-5-20250929-v1:0`) in `us-east-1`.

| Metric | Initial | Batching | Reservations | Latest |
| --- | ---: | ---: | ---: | ---: |
| Provider attempts | 1 | 12 | 10 | 9 |
| Corpus attempts | 0 | 8 | 6 | 5 |
| Input tokens | 3,835 | 54,703 | 43,451 | 36,417 |
| Output tokens | 416 | 2,392 | 3,190 | 2,866 |
| Total reported tokens | 4,251 | 57,095 | 46,641 | 39,283 |
| Wall time (seconds) | 4.0379 | 35.6985 | 43.8476 | 37.2452 |
| Delivered findings | 0 | 1 | 1 | 2 |
| Final original citations | 0 | 0 | 0 | 2 |
| Outcome | `multiple_tool_uses` | `budget_exhausted` | `truncated_response` | `success` |

The successful run used about 31.2% fewer reported tokens than the budget-exhausted run and 15.8% fewer than the preceding reservations run. The reservations run itself used 18.3% fewer reported tokens and took 22.8% longer than the batching run. These are individual runs with changes to prompts and finalization policies. The comparisons do not isolate the effect of any one change, support statistical generalization, or establish measured billing savings.

### First live result

The single-tool adapter rejected the response with `multiple_tool_uses`. The run ended as `incomplete` with stop reason `model_error`. It recorded one session, one decision, one provider response, 3.952s provider-reported latency, no delegation, and no exhausted budget. The exact tool names and arguments were not recorded, so the trace does not establish which requests were grouped.

### Batch-enabled live result and finalization starvation

Run `f3e66af80dab48179df5627829f56e7f` recorded 3 sessions, 13 decisions, 12 provider responses, and a maximum depth of 1. The root requested two delegations in one reply. Both children ran sequentially and the root acknowledged both outcomes. No provider protocol errors occurred.

- **FY2023:** Four searches delivered four chunks. The fifth API call finished with a validated finding on geopolitical tensions and supply continuity. The parent acknowledged original chunk `bd263969e91358073d0ea0a1`. The child used 24,198 tokens. Per-request input was **3,328 → 4,000 → 4,637 → 5,270 → 5,838**.
- **FY2024:** Four retrieval operations delivered four chunks, including `d21883065d62ee6692558dfe`, the chunk used by the earlier targeted experiment. The fifth API call requested another retrieval and hit `tool_call_limit`. The child used 23,689 tokens and submitted no validated finding, so the root acquired no citation access from it. Per-request input was **3,328 → 4,000 → 4,591 → 5,231 → 5,855**.
- **Root:** Its additional retrieval hit `corpus_attempt_limit`. Its next decision was blocked by `provider_attempt_limit`, ending with `budget_exhausted`. Root usage was 8,625 input and 583 output tokens.

This run demonstrated live recursive delegation and child-to-parent evidence transfer. Investigations consumed the capacity needed to finalize. The child token sequences also show that fresh conversations isolate parent context while each child's own history still accumulates.

### Protected finalization

The live demo keeps the same shared limits. With the default 12 provider attempts and two child slots of four each, the root initially has four attempts. Each pool holds **three investigation attempts and one finish-only attempt**. Prospective child pools are held before admission, so neither the root nor an early child can spend a later child's share. Unused attempts from an admitted child return to root investigation on exit, including failure. Slots for children that never launch stay set aside until the run ends. A voluntary early finish during investigation uses an investigation attempt.

Run `71927fc9d79b444589f7aecdd244fc57` recorded 3 sessions and 10 decisions, completed both depth-one delegations, and made nine investigation attempts and one protected finish attempt. No shared attempt, reported-token, or deadline limit was exhausted.

- **FY2023:** Three provider attempts and two searches delivered four unique chunks. The child finished during investigation with a validated finding citing `bd263969e91358073d0ea0a1`. The parent acknowledged the finding. The child used 15,343 reported tokens and returned one unused provider slot.
- **FY2024:** Three investigation requests delivered three chunks. On the protected attempt, Claude requested `search_chunks` despite the finish-only tool list. The runtime rejected it as `finalization_only` and the child stopped with `budget_exhausted` / `finalization_attempt_limit`. It used 15,930 reported tokens and granted no findings or citations to the parent.
- **Root:** The root acknowledged both child outcomes and directly retrieved FY2024 chunk `948f04ad7acdaaa298cc3d01`. Its third provider reply reached the 1,024 output-token cap. The adapter rejected it as `truncated_response` without recording a complete action. The root stopped with `model_error` despite remaining provider capacity.

#### Finish request controls and truncation recovery

Investigation turns show the remaining local and shared budgets and leave tool choice to the model. The controller enters finish-only mode when investigation attempts or local tool slots run out, when it reaches the last local decision, or when neither corpus work nor delegation is available. It replaces the investigation prompt and offers only `finish_research`. The default `auto` choice can still yield a prohibited request, as observed in the protected run. `--finalization-tool-choice required` requests the named finish tool in Bedrock Converse or direct Anthropic Messages. Runtime enforcement rejects further research and validates the finish, citations, and quotations. The prompt asks for an incomplete result or abstention when evidence is insufficient.

The course Sonnet 4.5 profile accepted named choice in the successful run below. Converse support varies by model and configuration. The AWS `SpecificToolChoice` reference lists Claude 3, while the AWS Claude guide describes the Converse setting more broadly. The demo defaults to `auto`. A validation rejection with named choice is reported as `aws_required_finish_validation` (or `http_required_finish_validation` for a direct Messages HTTP 400) without retry or automatic fallback. The adapters do not enable extended thinking. [AWS SpecificToolChoice](https://docs.aws.amazon.com/bedrock/latest/APIReference/API_runtime_SpecificToolChoice.html) [AWS Claude tool use](https://docs.aws.amazon.com/bedrock/latest/userguide/model-parameters-anthropic-claude-messages-tool-use.html#forced-tool-use) [Anthropic tool choice](https://platform.claude.com/docs/en/agents-and-tools/tool-use/define-tools#forcing-tool-use)

Reservations protect request slots. The finish output cap is separately configurable and defaults to 2,048 tokens, while investigation defaults to 1,024. The experiment asks each child for a one-sentence answer plus one supported finding with the quote given once. The root is asked for a concise comparison with original citations, the IDs of findings it used, and coverage limits. Queries remain model-driven. These prompt and cap changes affect comparability with earlier live runs.

A `max_tokens` investigation reply supplies usage but no executable action. The implementation at this milestone could replay a valid history in a reserved finish slot after investigation truncation. A truncated protected finish still ended the invocation. The later corpus checkpoint extends that recovery to remaining protected slots and records the live outcome. See [protected replay](#protected-replay-and-its-limit).

### First successful end-to-end live run

Run `1b803beef0f948d9943f23e582c57cd7` ended with status `success` and stop reason `finished`. All six structural criteria passed. The root requested both fiscal-year delegations in one batch. The run recorded 3 sessions, 9 decisions, 9 provider responses, zero retries, 2 partition assignments, and a maximum depth of 1. The nine attempts comprised eight investigation attempts and one protected finish. Provider-reported latency summed to 33.601 seconds. Cache reads and writes reported zero tokens, and there were no provider or validation errors.

| Invocation | Provider / corpus attempts | Reported tokens | Evidence and finish |
| --- | ---: | ---: | --- |
| FY2023 child | 4 / 3 | 16,171 | Received two unique chunks, with one repeated direct lookup. Exhausted its investigation allowance, then used `finish_research` with required tool choice and 332 output tokens. Delivered `child-1:finding-1`, citing `a19fccaa6f0cd45a5fb8c0a8`. |
| FY2024 child | 3 / 2 | 12,825 | Two searches delivered two unique chunks. Finished during investigation and released one unused provider slot. Delivered `child-2:finding-1`, citing `02834a6d106b2138d0425352`. |
| Root | 2 / 0 | 10,287 | Received and declared both findings used. Its final response used 976 output tokens to synthesize a comparison citing both original chunks. Both partitions retained partial coverage. |

This establishes live model-directed delegation, protected finalization, child-to-parent evidence transfer, and synthesis with Claude. The protected finish used fewer than 1,024 output tokens, so this run does not establish a need for the increased finish cap. At this milestone, depth-two delegation and truncation recovery had only been tested offline.

### Configuration and manual reproduction

With the local canonical files available and temporary AWS credentials configured outside the repository, run from the repository root:

```bash
BEDROCK_REGION=us-east-1 \
  BEDROCK_MODEL_ID=us.anthropic.claude-sonnet-4-5-20250929-v1:0 \
  CLAUDE_MAX_OUTPUT_TOKENS=1024 PYTHONPATH=Code/src \
  python Code/examples/demo_rlm_recursive.py --live --trace \
    --finalization-tool-choice required --finalization-max-output-tokens 2048
```

The successful run used the configuration above. Use `--finalization-tool-choice auto` for a separate run with the default policy if the provider rejects a named request. The demo disables automatic retries even if `CLAUDE_MAX_RETRIES` is set. The Bedrock SDK permits one transport attempt per call. The request timeout defaults to 20 seconds and is capped by the remaining time.

| Limit | Default | Option |
| --- | ---: | --- |
| Shared recursion depth | 1 | `--max-depth` |
| Shared delegated invocations | 2 | `--max-delegations` |
| Shared provider attempts | 12 | `--max-provider-attempts` |
| Shared corpus attempts | 8 | `--max-corpus-attempts` |
| Shared partition assignments | 2 | `--max-partitions` |
| Shared reported-token threshold | 60,000 | `--max-reported-tokens` |
| UTF-8 bytes per observation | 6,000 | `--max-response-bytes` |
| Shared and per-invocation deadline | 120 seconds | `--deadline-seconds` |
| Model decisions per invocation | 6 | `--max-iterations` |
| Tool attempts per invocation | 4 | `--max-tool-calls` |
| Provider attempts per child | 4 | `--child-provider-attempts` |
| Reserved finish-only provider attempts per invocation | 1 | `--finalization-attempts` (`0` restores the unreserved policy) |
| Output tokens per investigation response | 1,024 | `CLAUDE_MAX_OUTPUT_TOKENS` |
| Output tokens per protected finish response | 2,048 | `--finalization-max-output-tokens` |
| Finish-only tool choice | `auto` | `--finalization-tool-choice {auto,required}` |

The shared counts are checked before new work. Both deadline settings use the same flag so the root's usual 30-second controller default cannot shorten the experiment. Children inherit the time remaining. The deadline remains cooperative for blocking SDK calls. Token admission uses reported usage after a request, so an individual response can cross the threshold and missing counters can hide usage. The run never raises its budgets in response to an error.

With reservations enabled, the configuration must leave at least one investigation attempt after reserving finalization for the root and for each configured child. Reduce the child count or allocation explicitly when lowering the provider cap.

### Reading the report

The recursive demo exits `0` for a finished synthesis using acknowledged child findings from both years, `1` for incomplete execution, and `2` for invalid setup. Direct root citations cannot substitute for the required delegated findings in this demo. Partial analysis and coverage remain visible even when the execution criteria pass.

The JSON records requested tools, executed operations, delivery, original citations, partition coverage, errors and shared usage. Add `--trace` for per-decision and per-attempt detail. Private reasoning and raw provider payloads stay outside the report. Use the root elapsed time for wall-clock comparisons. Per-invocation times include descendants, and summing them double-counts time.

**Semantic review of the successful run.** The final answer inferred a shift toward geopolitical risks in FY2024 from two independently selected excerpts. An earlier FY2023 run retrieved `bd263969e91358073d0ea0a1`, which explicitly discusses geopolitical tensions involving Taiwan and China and their implications for supply continuity. The latest excerpts cannot establish that geopolitical risk was new or received greater emphasis in FY2024. The latest FY2023 quotation also does not independently support its finding's additional claim about demand estimation challenges. That child returned `finished` with a finding marked `analyzed`, while its invocation-level analysis status remained `incomplete`.

Both NVIDIA partitions remained partial, and the demo reports per-invocation coverage.

### Offline verification of the live path

Stubbed Bedrock and Anthropic responses verify both-years delegation in one reply, provider result IDs, sequential execution, malformed and duplicate IDs, mixed finish rejection, mid-batch budget exhaustion, and the aggregate byte cap. The default scripted demo still runs without provider attempts. These checks do not estimate live latency, token savings, or answer quality.

The starvation regression reproduces 12 provider attempts, 13 model decisions, 8 corpus attempts, and no final citations with reservations disabled. Other stubbed tests inspect named finish choice and output caps in both provider payloads, preserve pending single and batched results across truncation, and verify usage, runtime rejection, evidence validation, and budget stops. A combined regression recovers the root after truncation and still reports the experiment incomplete when the FY2024 child's finish attempt requests a prohibited search. A direct FY2024 citation cannot satisfy the delegated-finding criterion.

| Check | Result |
| --- | --- |
| Focused RLM suite, including starvation, finalization, and truncation recovery | 138 passed, 1 warning in 2.51s |
| Related retrieval, RAG provenance, and canonical corpus regressions | 40 passed, 1 warning in 17.41s |
| Default scripted demo on the canonical corpus | Exit 0, two original chunk citations, zero provider attempts |

Both test runs reported the existing AnyIO pytest deprecation. Reproduction uses the same offline test commands from the recursive milestone above.

## Sequential corpus-wide research

The V4 checkpoint finished one two-company tree and left 23 companies outside model investigation. `execute_corpus_research()` takes the original resolved `ResearchPlan` and uses the same admission policy to schedule whole company groups in ticker order. Each batch starts a fresh delegation-first tree. A group keeps its requested years and sections together. Unresolved requirements, groups too large to fit, and batches left pending at a resource stop remain in the original denominator. Explicit company subsets use the same scheduler.

`CorpusLimits` sets the maximum batches, provider attempts, reported tokens, corpus tool calls, delegations, partition assignments, and elapsed time. Admission requires enough remaining allowance for one full configured tree, including the final smaller batch. The scheduler charges actual counters after each tree, including work already charged when a tree raises an exception. This conservative policy can leave unused capacity below the next tree's allocation. The existing profiles, protected finish reservations, and local limits apply within each tree. Each tree inherits the earlier of the overall deadline and its own deadline. The deadline is cooperative and cannot interrupt a blocking request or filesystem read.

The optional lexical scan runs once inside the overall deadline with separate chunk and time caps. Its pages, scanned chunks, candidates, and matching spans are reported separately from model tool calls and assessed evidence. A group with zero lexical matches remains eligible. Estimates from attempted provider requests are reported separately from measured tokens and missing counters. A response can cross a reported-token threshold, and missing usage can hide consumption. The next tree starts only if the remaining reported-token allowance can cover its allocation.

Aggregation runs in Python without a corpus-sized model conversation. Invocation and finding IDs carry a run and batch namespace. Coverage unions original chunk IDs, delivered span IDs, and section character ranges against the full plan. Reports track retained root findings, acknowledged child findings, terminal selections, citations, and comparisons. Findings from a failed child contribute delivered evidence only after acknowledgement. Exact source excerpts and SEC provenance survive deduplication. Conflicting assessments and uncertainty stay visible. The deterministic answer reports completed execution, unresolved assessments, and pending scope. Partial access or lexical coverage cannot establish absence or novelty.

Run from the repository root. The first command uses scripted providers. The limited command deliberately exits `1` after returning its partial report. A live invocation requires both `--live` and an explicit JSON `--limits-file` containing `CorpusLimits`.

```bash
PYTHONPATH=Code/src python Code/examples/demo_rlm_corpus_research.py
PYTHONPATH=Code/src python Code/examples/demo_rlm_corpus_research.py --limited
PYTHONPATH=Code/src python Code/examples/demo_rlm_corpus_research.py --company AMD --company NVDA
```

| Offline canonical run | Full | Limited |
| --- | ---: | ---: |
| Required / resolved filing-section targets | 50 / 50 | 50 / 50 |
| Batches launched | 13 (12 pairs and one singleton) | 1 |
| Company groups attempted / finished / pending | 25 / 25 / 0 | 2 / 2 / 23 |
| Lexical chunks / pages | 3,038 / 328 | 3,038 / 328 |
| Model corpus calls / partition assignments | 2 / 50 | 2 / 4 |
| Original citations / provider attempts | 2 / 0 | 2 / 0 |

The scripted AMD example delivers the two original water-and-power spans and one batch-root comparison. The other company scripts abstain and remain semantically unassessed. Both reports retain incomplete research status. The limited run stops at the overall partition allowance and keeps the first batch's evidence. Independent semantic verification and live corpus-wide reliability remain unmeasured. Scheduling and aggregation state is in memory for this milestone.

Verification passed **246 focused RLM tests** and **53 related retrieval, provenance, and corpus integrity regressions** with the existing AnyIO deprecation warning. The offline corpus-wide, limited, explicit-subset, planning, planned research, recursive, and comparative demos ran with zero provider attempts. The focused and related test commands are in the earlier verification section.

### Six-company live checkpoint and bounded recovery

Run `4255c0412c34480882f8fde99e5fcace` (`rlm-corpus-six-expanded.json`) used the expanded profile on AAPL, AMD, AMZN, GOOGL, MSFT, and NVDA. All **6 requested companies were scheduled and attempted**. All **12 resolved Item 1A targets** had partial access. Of three batch roots, one finished and two failed. Five children finished and one failed. Five companies had pending work. The report held **17 acknowledged child findings, 4 root findings, 20 retained evidence spans in the accepted inventory, and 3 final root citations**. Execution and research both remained `incomplete`.

| Measure | Two-company V4 | Simple V4 × 3 | Six-company run |
| --- | ---: | ---: | ---: |
| Provider attempts | 19 | 57 | 52 |
| Reported tokens | 141,521 | 424,563 | 401,314 |
| Corpus operations | 26 | 78 | 76 |
| Elapsed seconds | 86.4068 | 259.2204 | 308.505648646 |
| Finished roots | 1 | 3 | 1 |

The six-company run estimated **438,919 tokens** and had **zero missing usage records**. Batches reported **127,700**, **137,172**, and **136,442** tokens. The lexical scan covered **762 chunks across 82 pages** in **0.016620522 seconds**. The six-company timer includes scan and coordination, while the V4 figure measures its recursive tree. The extrapolation is arithmetic. Different filings, tool choices, findings, and failed invocations prevent causal efficiency comparisons or cost conclusions.

#### Six-company reliability validation

Run `c00c4eda1b6640719a18e4ee87790f4d` (`rlm-corpus-six-expanded-validation.json`) used the same expanded ceilings and company pairs. The corpus demo now shares the standalone synthesis guidance. Both runs scheduled and attempted all six companies, scanned all 762 requested chunks across 82 pages, and recorded partial access for all 12 sections. Execution and research remained `incomplete` with independent semantic verification `false`.

| Measure | First six-company run | Reliability validation |
| --- | ---: | ---: |
| Finished children / roots | 5 / 1 | 6 / 2 |
| Companies with pending work | 5 | 2 (AMZN, GOOGL) |
| Acknowledged child findings / root findings / final root citations | 17 / 4 / 3 | 19 / 10 / 10 |
| Provider attempts / corpus operations | 52 / 76 | 59 / 74 |
| Reported / estimated tokens | 401,314 / 438,919 | 460,211 / 505,122 |
| Elapsed seconds | 308.51 | 315.32 |

The validation reported no provider timeout, missing usage, or shared-budget exhaustion. The number of finished roots rose alongside token and attempt counts. Different retrieval and generation workloads and incomplete roots limit performance comparisons.

#### Shared observation-byte delivery

The first run logged `batch_observation_limit` and `tool_call_limit` at the Batch 1 root. AMD finished with four validated findings and no acknowledgements. Code inspection confirmed that an overflowing batch member was replaced wholesale with an error. The original telemetry cannot identify AMD as the overflowing member or prove that overflow caused the missing acknowledgements.

The controller reserves error envelopes for native tool IDs, then apportions remaining bytes across remaining operations. The comparative fallback packs whole validated findings and comparison summaries whose referenced findings fit in the same result. The full byte cap still applies. Omitted findings retain their original IDs and exact SEC provenance in the ledger. Only offered findings in a successful, acknowledged observation enter the parent's evidence. Submitted IDs mark an attempted request. The stub regression delivers both siblings when their individual payloads fit and their combined full payloads exceed the cap. Failure-isolation tests keep unacknowledged excerpts outside accepted evidence and citations.

In validation, the three delegation envelopes measured **10,438**, **14,302**, and **12,741 bytes**, below the **16,000-byte** cap. Full and offered payload sizes matched for all children. All **19** generated findings were offered, submitted, and acknowledged. The finished roots declared **10** child finding IDs used. The unacknowledged inventory was empty. This verifies live delivery of the full results. The compact fallback remains covered by offline tests, and it can still omit findings when the byte share is small.

#### Protected replay and its limit

The first run logged terminal truncations at the first two roots and the NVIDIA child. The old controller rejected replay in the protected phase even with a finish slot available. This was a code defect, but the original telemetry cannot assign each truncation to a phase or establish that another slot remained.

The controller now permits replay in either phase when valid request history and a protected slot remain. Recovery discards partial output, keeps pending native tool results and IDs, and credits acknowledged evidence once. Finish-only restrictions and decision, provider, token, and deadline checks still apply. The comparative prompt asks for shorter output on replay. Root and child Bedrock stubs verify recovery using a second protected slot, and the multi-batch stub verifies policy propagation and sanitized diagnostics.

In validation, Batch 1 recovered from an investigation truncation and finished with **1,990 output tokens**. Batch 2 truncated during investigation, then reached **2,048 output tokens** on both protected attempts. Each protected request measured **24,496 bytes** and **7,554 input tokens**. The root stopped on the second truncation, leaving Amazon and Alphabet pending despite acknowledged child findings. This verifies bounded protected replay in live execution, with successful protected recovery still unobserved. Default diagnostics record phases, stop reasons, output caps, recovery, observation sizes, and delivery status. `--trace` adds tool IDs, timing, and usage without raw messages or reasoning blocks.

The validation search ledger recovers Microsoft passages despite zero fixed-term candidates and Amazon's semiconductor supply excerpts in both years despite both relevant chunks missing from the shortlist. Public comparisons identify the risk and cite assessed chunk IDs. The explicit AI category requires an AI reference in an exact span, and contextual claims can use a separate same-company, same-year exact span. These checks preserve attribution for model assessments.

Microsoft FY2024 adds water to the reviewed operational risk wording. Alphabet's prior-year excerpt describes general data-center supply interruption, while its later excerpts name AI accelerator supply and deployment dependencies. NVIDIA's reviewed earlier excerpt concerns its own facilities, while the later excerpt describes customer expansion constraints. The model labeled these comparisons `conflicting` by treating missing support or differently scoped evidence as contradiction. The excerpts support differences in reviewed disclosure. Establishing contradiction requires evidence that opposes the same proposition, and establishing novelty requires stronger prior-year coverage.

Reproduce the targeted validation from the repository root with authorized Bedrock credentials. The existing root-level `evidenceroute-six-company-limits.json` specifies 3 batches, 108 provider attempts, 90 corpus operations, 6 delegations, 12 partition assignments, 600,000 reported tokens, and a 900-second deadline.

```bash
BEDROCK_REGION=us-east-1 \
  BEDROCK_MODEL_ID=us.anthropic.claude-sonnet-4-5-20250929-v1:0 \
  CLAUDE_TIMEOUT_SECONDS=20 CLAUDE_MAX_OUTPUT_TOKENS=1024 PYTHONPATH=Code/src \
  python Code/examples/demo_rlm_corpus_research.py --live --trace --profile expanded \
    --limits-file evidenceroute-six-company-limits.json \
    --company AAPL --company AMD --company AMZN --company GOOGL --company MSFT --company NVDA \
    > rlm-corpus-six-expanded-validation-rerun.json
```

The two protected truncations motivate testing a more compact finish representation under the existing ceilings. The trace measures saturation and leaves the reason for the long generation unresolved.

Verification passed **254 focused RLM tests** and **53 related regressions**, each with the existing AnyIO deprecation warning. Bedrock stubs exercised compact sibling delivery, replay from a truncated protected finish, and shared policy propagation across trees. Offline six-company, full and limited corpus, comparative, planning, recursive, and Standard RAG demos passed their expected checks with zero provider attempts.

### Compact root synthesis by finding reference

In validation run `c00c4eda1b6640719a18e4ee87790f4d`, the root regenerated findings to assess evidence already validated by its children. Batch 1 finished at 1,990 output tokens and Batch 3 at 1,956. Batch 2 had seven acknowledged findings and exhausted both 2,048-token protected attempts. Total usage was 460,211 reported tokens across 59 attempts and 315.32 seconds. The new representation targets redundant root output under the same resource ceilings.

Comparative roots advertise `finish_research` with a compact `synthesis` payload. Results label delivered child findings with invocation-local `dN` references. The root reassesses those findings directly and may add independently read spans as `nN` findings, where the number is the one-based position in `new_findings`. The host renders the answer and derives the sorted, deduplicated original chunk citations and used child finding IDs. One rationale per assessment records the root's judgment. Child assessments and conflict labels do not determine the compact root outcome. Child and non-comparative finish schemas retain their existing formats. Legacy root decisions can still be validated for compatibility.

References become eligible only after acknowledgement of the delivered result. Compaction can leave gaps in `dN` numbering, and gaps grant no authority. Comparison evidence must stay within one company and the requested years. Contextual AI references require an exact AI span from the same company and year. Root-created findings require directly acknowledged spans in one document and section. Rejected synthesis leaves root selections and citations empty while the acknowledged-child and retained-unacknowledged ledgers remain available. Coverage and corpus reports distinguish original child findings selected by the root from findings generated by the root. Native tool IDs, caps, and protected replay rules are unchanged.

A four-excerpt fixture reconstructs the recorded Batch 1 Apple regulatory and AMD capacity assessments using canonical SEC spans. The raw validation JSON was absent from the checkout. For equivalent outcomes and assessed chunks, serialized finish input fell from **2,085 to 868 UTF-8 bytes (58.4% smaller)**. This measures the reconstructed tool-input JSON only. The available offline tokenizer was for the retrieval embedding model, so no Claude token estimate is reported. Live provider-token usage and latency remain unmeasured.

```bash
PYTHONPATH=Code/src python -m pytest -q -s Code/tests/test_rlm_comparison.py::test_serialized_compact_finish_fixture
PYTHONPATH=Code/src python Code/examples/demo_rlm_corpus_research.py
```

Verification passed **260 focused RLM tests** and **53 related regressions**, with the existing AnyIO warning. The Bedrock stub replayed a truncated compact finish with the same tool-result IDs and used two original child findings without regenerating either one. Offline corpus-wide, limited, six-company, comparative, planning, recursive, and Standard RAG demos passed with zero provider attempts.

Aliases add a small amount to child observations, which still fit or compact under the existing byte limit. The compact form does not guarantee that a protected finish fits its output cap.

#### Targeted live reference synthesis

Run `d34a62a374c647e18f50f3c257f36cf5` (`rlm-reference-synthesis-validation.json`) repeated the Amazon–Alphabet scope from Batch 2 of `c00c4eda1b6640719a18e4ee87790f4d` with the same per-tree ceilings. Both children finished in each run.

| Measure | Earlier Batch 2 | Reference synthesis |
| --- | ---: | ---: |
| Root | Failed | Finished |
| Provider attempts | 22 | 20 |
| Reported tokens | 179,036 | 156,778 |
| Elapsed seconds (approximate) | 126.47 | 83.04 |
| Root reported tokens | 31,710 | 11,403 |

The earlier root had three truncated responses, including two protected finishes. The new root finished in investigation with **843 output tokens** under the ordinary 1,024-token cap. It selected all six acknowledged child findings, generated zero new root findings, and cited seven original chunks. The run recorded zero errors. Execution finished and research remained incomplete. The 12,790-byte delegation envelope carried both full results, and the root finished without replay. These are two observations with different investigation and synthesis call sequences, which preclude attribution of the time and token differences to the compact format alone. The earlier batch's metrics come from the previously reviewed baseline. Its raw report was absent from this checkout.

From the repository root with authorized Bedrock credentials, use the expanded profile and the one-tree limits file from the experiment (`max_batches` 1, `max_provider_attempts` 36, `max_reported_tokens` 200000, `max_corpus_attempts` 30, `max_delegations` 2, `max_partitions` 4, `deadline_seconds` 300, `max_scan_chunks` 30000, and `scan_deadline_seconds` 30).

```bash
BEDROCK_REGION=us-east-1 \
  BEDROCK_MODEL_ID=us.anthropic.claude-sonnet-4-5-20250929-v1:0 \
  CLAUDE_TIMEOUT_SECONDS=20 CLAUDE_MAX_OUTPUT_TOKENS=1024 PYTHONPATH=Code/src \
  python Code/examples/demo_rlm_corpus_research.py --live --trace --profile expanded --fixed-terms \
    --limits-file rlm-two-company-limits.json --company AMZN --company GOOGL \
    > rlm-reference-synthesis-validation-rerun.json
```

### Question-dependent candidate discovery

The targeted live run scanned **208 chunks** and found **15** initial candidates with the fixed terms. Five of its seven assessed chunks were outside that set. Subsequent scoped exploration found the missing passages, including both Amazon semiconductor-supply chunks and Alphabet's references to third-party infrastructure. The earlier six-company run likewise recovered Microsoft evidence after a zero-candidate scan.

`DiscoverySpec` validates the intent topic and up to 32 caller-supplied phrases, including spelling, acronym, and word-form variants. When phrases are omitted, the leading clause of the topic supplies the search phrase. The scanner reuses the BM25 tokenizer's case, Unicode compatibility, and punctuation normalization with stop words preserved, then matches contiguous token phrases. This catches formatting variants such as hyphenation. The original phrase-only scan required explicit variants for fused words, abbreviations, and inflections. In the original phrase-only scan, ranking favors the longest matched phrase, then the number of distinct matches, then the original chunk ID. The expansion in the corpus-wide follow-up adds contextual anchors and inflection handling. Each section retains at most 16 candidates by default and reports its total matches separately. The example phrase set lives in the demo. The engine works with any resolved plan, including the one-year review below.

Reads interleave exact filing sections and divide the remaining chunk allowance across the current round. A large filing or high candidate count cannot take another section's candidate allowance. The scanner records section metadata reads, page reads, scanned chunks, unvisited targets, and deadline or limit stops. The page cap defaults to the chunk cap and can be set lower with `max_scan_pages` in corpus limits. Metadata lookups have a separate upper bound of one per resolved section, and all discovery runs inside the existing scan and overall deadlines. A budget too small for one round can leave some sections unscanned. The deadline is cooperative at corpus-call boundaries.

The initial scan makes zero provider calls or extra BM25 passes. BM25 remains the scoped `search_chunks` follow-up under the existing model tool and corpus limits. Its token-based ranking can surface passages that lack a contiguous configured phrase. Zero-candidate groups stay eligible for investigation. Candidate IDs and span hints confer no citation authority. Exact span delivery, reference-based synthesis, and source verification still use their existing paths. Missing or differently scoped prior-year evidence still cannot establish contradiction or novelty.

| Offline canonical scope | Scan | Chunks / page reads / metadata reads | Candidate chunks | Known targets recovered |
| --- | --- | ---: | ---: | ---: |
| Amazon, Alphabet, Microsoft FY2023–FY2024 Item 1A | Eight literal terms | 321 / 35 / 6 | 15 | 2 of 9 |
| Same sections | Normalized example phrases | 321 / 35 / 6 | 40 | 9 of 9 |
| Apple and NVIDIA FY2024 Item 1A | Foreign currency phrases | 133 / 14 / 2 | 6 | No labeled set |

The offline AI check uses seven assessed chunks from the Amazon–Alphabet validation and two Microsoft excerpts from the earlier investigation. The known targets informed the example phrases, so the comparison measures regression-target recovery. It does not estimate corpus recall, precision, or semantic correctness. The broader example produced more candidates and can surface incidental matches. The unrelated review found five candidates for Apple and one for NVIDIA without model assessment.

```bash
PYTHONPATH=Code/src python Code/examples/demo_rlm_discovery.py
PYTHONPATH=Code/src python Code/examples/demo_rlm_comparative.py
PYTHONPATH=Code/src python Code/examples/demo_rlm_comparative.py --fixed-terms
```

The research demos use normalized discovery by default. Repeat `--term` to supply phrases, or use `--fixed-terms` for the literal baseline. Verification passed **266 focused RLM tests** and **53 related regressions**, each with the existing AnyIO deprecation warning. Discovery, both comparative modes, full and limited corpus-wide research, the Amazon–Alphabet subset, planning, recursive, and Standard RAG demos passed offline.

#### Live discovery validation

Run `7ae604dd29d14d53bd01326cba9f0394` (`rlm-discovery-live-validation.json`, code at `c784491`) repeated the Amazon–Alphabet reference-synthesis scope of `d34a62a374c647e18f50f3c257f36cf5`. Both runs required and resolved four FY2023–FY2024 Item 1A targets and scanned 208 chunks under the expanded per-tree ceilings.

| Measure | Reference synthesis, literal terms | Normalized discovery |
| --- | ---: | ---: |
| Initial candidate chunks | 15 | 19 |
| Assessed chunks among initial candidates | 2 of 7 | 5 of 5 |
| Provider attempts | 20 | 17 |
| Reported tokens | 156,778 | 127,726 |
| Corpus tool attempts | 24 | 24 |
| Elapsed seconds | 83.04 | 79.40 |

The normalized metrics were checked against the saved report. The reference column uses the recorded checkpoint and the historical corpus-attempt count supplied for this comparison. The scanner recovered all seven known regression targets in those two companies using 23 chunk-page reads and four metadata reads in 0.0192 seconds. The offline count of 40 normalized candidates also included Microsoft and measures a larger scope. Known targets informed the example phrases, and the two observed runs had different investigation sequences. General recall and causal effects on latency, token usage, and retrieval quality remain unmeasured.

All three invocations finished. The root acknowledged and selected five child findings, added zero findings, and cited five original chunks supporting seven evidence spans. It finished during investigation with 924 output tokens under the 1,024-token cap. The Alphabet child logged one local tool-limit rejection. The report recorded zero provider truncations and terminal failures. Execution finished and research remained incomplete.

The Alphabet assessments treated missing prior-year accelerator or energy specificity as contradiction. The prior-year excerpt describes a more general dependency and does not oppose either current-year proposition. The FY2024 accelerator excerpt supports intense competition for supply capacity. It does not fully support the assessment that competitors could claim capacity first. Independent semantic verification remains open.

To reproduce this checkpoint with authorized Bedrock credentials, use the reference-synthesis command above with `--fixed-terms` omitted, `--limits-file rlm-discovery-limits.json`, and output redirected to `rlm-discovery-live-validation-rerun.json`. The saved limits file uses the same overall ceilings as the reference-synthesis run.

### Natural-language question interpretation

`natural_language.research_question(question, runner, limits=...)` accepts the original question and an existing recursive runner. `BedrockIntentInterpreter` requests a forced Converse tool use for both requirements and discovery phrases. It sends recorded company names and tickers, available fiscal years per company, and the set of filing section IDs and titles. The request contains no filing excerpts. The host validates the native tool response, constructs a `ResearchIntent`, checks 1–32 lexical phrases through `DiscoverySpec`, and uses the existing deterministic planner and canonical corpus IDs. The result includes the original question, scope assumptions, unresolved requirements, and execution telemetry.

| Question or requirement | Interpretation policy |
| --- | --- |
| Explicit company, year, or filing section | Preserve named requirements, including unavailable ones. Claude maps unambiguous aliases using the inventory, and Python resolves the resulting ticker or exact recorded name. Unknown names and unavailable filing or section slots stay in the plan. A group with an unresolved requirement remains pending under the existing whole-group admission policy. |
| Corpus-wide scope | Apply all corpus companies to explicit corpus-wide requests and unqualified “which companies” questions. Mark the latter company universe as inferred. Mark comprehensiveness for questions that require evaluating every requested target. |
| Unspecified or relative fiscal years | A descriptive review with no year uses the latest fiscal year in the snapshot, FY2024 here, as an inferred requirement even when it is unavailable for a named company. Relative periods and missing comparison years call for clarification. |
| Unspecified or ambiguous section or company | For risk-factor questions with no named section, Python defaults to Item 1A and records the inferred scope. Ask for clarification when company scope or identity is ambiguous or when the appropriate section is unclear. Requests for full filings or all sections are unsupported because the corpus contains selected sections. |
| Objective | Descriptive SEC disclosure reviews use scoped candidate pages and canonical evidence spans. Supported AI infrastructure risk comparisons require exactly two distinct fiscal years and comprehensive review within the requested scope, including yes/no novelty questions. Other comparison topics, predictions, recommendations, and objectives requiring external data return an unsupported outcome. |

The resolved intent records defaults in `inferred_fields` with a concise `scope_notes` explanation. The host materializes the default section, validates inferred years, and checks that the execution mode matches the objective. Only a valid executable interpretation reaches plan resolution. Schema and corpus checks establish shape and resolvability. Fidelity to the wording of the question, including alias judgments and scope extraction, still depends on the model.

Interpretation defaults to at most two attempts, 1,024 output tokens per attempt within the configured Claude cap, a 16,000-token charge threshold, and a 30-second cooperative deadline. The phase uses the lower of its limits and the overall allowances. The existing Converse transport applies the configured retry policy, credential chain, timeout caps, and sanitized error codes. Each attempt records transport latency, available provider latency and reported token counters, estimated tokens, output cap, stop reason, and errors. A missing input or output counter charges the larger of the request estimate or the available reported usage. Admission checks the estimate before each request, and an observed overage blocks research. Estimates use the existing request-byte heuristic. A blocking SDK operation can overrun the deadline.

Research receives the remaining provider-attempt and token allowances and the original absolute deadline. The scheduler applies the configured tree reservations, protected finalization, and corpus and scan ceilings. Overall usage includes the interpretation attempts and actual reported and estimated counters. The interpretation report also shows the token charge used for admission. The timer starts after the caller has loaded the corpus. Discovery searches only resolved filing sections. Citation authority requires acknowledged evidence reads. A miss cannot establish absence or novelty, and research can remain incomplete after every invocation finishes.

Run the scripted verification from the repository root. Each question produces a different mocked structured reply through the same Bedrock adapter and runs scoped research over one canonical FY2024 Item 1A section. The Amazon review scanned 44 chunks and the Apple foreign exchange review scanned 53. Each finished execution with one original citation and incomplete research. The CLI records one mocked interpretation attempt and zero live provider attempts per question.

```bash
PYTHONPATH=Code/src python Code/examples/demo_rlm_question.py \
  "What AI infrastructure supply risks does Amazon disclose in FY2024 Item 1A?"
PYTHONPATH=Code/src python Code/examples/demo_rlm_question.py \
  "What foreign exchange risks does Apple disclose in FY2024?"
```

For a future authorized Bedrock run, add `--live --limits-file rlm-discovery-limits.json` to either command with the Bedrock environment from the course setup section. The default diagnostic profile leaves room within those overall ceilings for interpretation. An expanded tree requires an overall file that also covers interpretation. `--interpretation-limits-file` can set a smaller phase allowance. The prior scripted demos remain reproducible.

Verification passed **294 focused RLM tests** (28 for the question path) and **53 related retrieval, provenance, and corpus integrity regressions**, each with the existing AnyIO deprecation warning. Use the focused and related commands in the earlier verification section. The planning, planned research, recursive, discovery, both comparative modes, full and limited corpus research, Amazon–Alphabet subset, and Standard RAG demos also ran offline. The limited corpus demo returned its expected partial result and exit code 1.

Mocked responses verify request construction, validation, budget settlement, scoped candidate access, and original evidence provenance. The following checkpoint records the first live observations. Independent semantic verification and durable findings remain future work.

#### First live question experiments

The two saved reports use Bedrock Claude Sonnet 4.5 at `91b9cce`, with the expanded research profile and the root-level `rlm-question-limits.json` and `rlm-interpretation-limits.json` files. The overall ceiling was 38 attempts, 216,000 reported tokens, and 330 seconds. Interpretation could use two attempts, 16,000 charged tokens, and 30 seconds, with a 1,024-output-token cap per request.

| Measure | A · Amazon–Alphabet novelty comparison | B · Apple foreign exchange review |
| --- | ---: | ---: |
| Interpretation attempts | 1 | 1 |
| Interpretation reported / charged tokens | 3,298 / 3,298 | 3,243 / 3,243 |
| Interpretation output tokens | 329 | 282 |
| Interpretation elapsed seconds | 4.59 | 4.01 |
| Research attempts / reported tokens | 23 / 167,651 | 0 / 0 |
| Research corpus attempts / elapsed seconds | 26 / 103.26 | 0 / — |
| Overall attempts / reported tokens / elapsed seconds | 24 / 170,949 / 107.85 | 1 / 3,243 / 4.01 |

**A.** Run `b26afad5f7b2444a8231971a83e648b4` in `rlm-question-comparative-validation.json` resolved AMZN and GOOGL, FY2023–FY2024, inferred Item 1A, and selected the year-over-year objective. Its 20 generated phrases produced 33 candidates from 208 chunks, covering six of the seven known two-company regression targets. The matched scope allows a descriptive comparison with the earlier 19-candidate, seven-target discovery run. The phrase sets, investigation sequences, and finalization outcomes differed, so these observations do not establish general recall or causal effects on retrieval, cost, or latency.

Amazon accessed relevant evidence in both years. It exhausted its protected finishes after a truncation at 2,048 output tokens and an `invalid_findings` rejection at 1,328. Alphabet and the root finished. The root recovered from `invalid_findings` on its second protected finish, acknowledged and selected five Alphabet findings, added zero findings, and returned seven evidence spans from four original citation chunks. Execution and research remained incomplete. Alphabet's child treated the third-party equipment and infrastructure dependency for AI deployment as comparable in both years. The root treated it as insufficient and judged the evidence to concern different risks. The interpreter returned `comprehensive=false` even though resolving novelty requires review across the requested scope.

**B.** In `rlm-question-foreign-exchange-validation.json`, Bedrock returned `tool_use` and the interpreter stopped at `invalid_interpretation`. The response was neither truncated nor a transport failure. The saved report contains no rejected structured payload or field-level diagnostic, so the exact validation failure is unknown. Plan resolution, discovery, and recursive research never started.

#### Interpretation validation and correction

The old `invalid_interpretation` code covered JSON and schema errors, inconsistent scope requirements, and invalid discovery phrases. The report now links up to four unique diagnostics to each rejected attempt. Each diagnostic uses a known schema path and a fixed category and code. Extra fields identify their parent path. The diagnostic excludes submitted values, unknown keys, provider messages, and reasoning.

A response with a valid native tool envelope and invalid structured input can receive one correction request. The new Converse conversation uses the original question, inventory, and forced schema with sanitized feedback. Rejected assistant content is discarded. The host validates the new submission in full and checks it against the recoverable scope from the first response. A repair can fix invalid inferred defaults or complete missing fields. Previously validated company, year, and section requirements and the comparative objective are protected from replacement. Interpreting the original wording remains a model judgment.

The correction uses the remaining attempt, estimated-token, output, and time allowances. Initial transport retries use the same attempt pool, and the correction has one transport send. The report records the correction attempt number when a send occurs, and the overall totals include its usage even when it fails. Valid ambiguous or unsupported outcomes, truncation, and native protocol failures end interpretation without a correction. Research starts only after successful validation and budget settlement.

Experiment A exposed that the original scope rule allowed `comprehensive=false` for a novelty question. The interpreter now requires comprehensive review for the supported two-year comparison mode within the requested companies, years, and sections. Descriptive reviews retain their existing policy. The flag describes the evidence needed to answer, while execution limits and incomplete-research semantics still govern what the run can establish.

```bash
PYTHONPATH=Code/src python -m pytest -q Code/tests/test_rlm_natural_language.py -k 'correction or two_year_ai'
```

The mocked Apple review exercises a missing-field repair and passes the corrected plan into scoped research, ending with one original citation. Verification passed 313 focused RLM tests and 53 related regressions, each with the existing AnyIO warning. Both question demos and the earlier planning, recursive, discovery, comparative, corpus, and Standard RAG demos ran offline. The limited corpus demo returned its expected partial result and exit code 1.

The exact rejected payload from the first live Apple run remains unknown. Amazon's protected finalization failures and the root–child disagreement on the Alphabet comparison remain open.

#### Apple correction validation

At `58078c4`, the rerun in `rlm-question-foreign-exchange-correction-validation.json` returned `tool_use` without truncation on both attempts. Correction ran on attempt 2. Both attempts reported `invalid_inferred_sections` in the `inconsistent_requirements` category at `requirements.section_ids`. The saved report omits the rejected section IDs. The run consumed 6,715 reported and charged tokens in 7.56 seconds. Plan resolution, discovery, and recursive research never started.

The previous contract asked Claude to generate inferred section IDs, then validated them against a fixed Item 1A default. The provider now selects `explicit` with all requested `section_ids`, or `risk_factors_default` with an empty list. Python supplies `item_1a` for the default, adds `section_ids` to `inferred_fields`, and records that the plan covers only Item 1A. Explicit IDs reach the existing planner, where an unavailable section such as Item 7A stays unresolved.

Correction feedback spells out both forms of the contract. A malformed default can be corrected by clearing its IDs. Correction preserves an explicit section selection even if the default would resolve to the same Item 1A target. Requests with unclear scope can still return a clarification. The existing retry and resource ceilings apply.

The offline Amazon demo supplies explicit Item 1A. The Apple demo selects the Python default. The mocked correction regression submits a representative malformed default, repairs it, and exercises the resulting scope through research. Verification passed 323 focused RLM tests and 53 related regressions with the existing AnyIO warning. Both question demos and the legacy demos ran offline.

#### Live Apple validation with deterministic section selection

Run `ee6e51027fb348ed9cf351fbf070ef30` interpreted the Apple foreign-exchange question on the first attempt as an AAPL FY2024 review with inferred Item 1A. The interpreter generated 13 discovery phrases and used 3,367 reported and charged tokens in approximately 3.09 seconds, with no validation failures or correction. The scan examined 53 chunks and found five candidates. The child received all five candidate chunks in full.

Research used 12 provider attempts, 74,172 reported tokens, and nine corpus operations in approximately 72.99 seconds. The overall run used 13 attempts and 77,539 reported tokens in 76.08 seconds. The child had a truncated investigation response followed by two `invalid_findings` protected finishes. The root made two recovery searches, then received `invalid_action` and `invalid_findings` on its protected finishes. Both exhausted their finalization allocations.

Interpretation succeeded. Research execution and research completeness remained incomplete, with no accepted findings or citations and no independent semantic verification.

### Incremental finding retention

At `d7b2d7c`, both finish paths saved findings only after validating the entire terminal payload. One rejection could discard every draft in that payload, and a truncated reply never reached validation. Descriptive research advertised quote-based findings and rejected span references. The Apple trace kept only the rejection codes, so the exact failure is unknown. The earlier Amazon investigator also returned zero accepted findings after protected finalization failed.

- `submit_findings` validates up to four findings per investigation operation and retains each valid item immediately. It takes a claim, the model's analysis status, optional uncertainty or conflict, and up to three acknowledged chunk/span pairs from one document and section. Python extracts the exact text and supplies SEC URLs, company identity, year, section and the partition's access status at acceptance. Discovery hints grant no evidence access. A span read grants only the excerpts delivered, and a read earlier in the same tool batch still needs acknowledgement.
- Each invocation can retain eight unique local findings across investigation and finish. Repeating equivalent evidence and claim fields returns the existing ID. A submission uses one local tool slot and one shared corpus attempt, counted under `finding_submission_attempts`. Receipts and child results use the existing byte and batch allowances. The update keeps the configured provider, retry, token, time and tool ceilings.
- Both objectives use the existing reference synthesis path. `sN` selects an accepted local finding after its receipt is acknowledged. `dN` selects an acknowledged child finding. Comparative synthesis can assess both reference types. Python derives original citations from the selected evidence. Legacy quote finishes and terminal `nN` span drafts still work and validate atomically. A failed finish leaves previously retained findings available and terminal selections empty.
- A failed child can offer retained findings with the original stop reason and incomplete status. The parent can use only excerpts that fit and were acknowledged. The reports distinguish retained, offered, submitted, acknowledged and selected findings. Validation diagnostics store fixed categories, codes and field paths, such as `synthesis.cite_refs[0]` for an unacknowledged reference. They exclude rejected values and private provider content.

The two scripted Apple runs each used one mocked interpretation request, scanned 53 canonical FY2024 Item 1A chunks, and found five candidates. Each child read three exact spans from one chunk and recorded one finding in two charged corpus operations. The successful run finished both invocations. With `--fail-finish`, the controller rejected an unknown child reference and the child stopped. The parent acknowledged the retained finding, finished by selecting `d1` and produced one original citation. Overall execution and research remained incomplete, so the command returned exit code 1. An additional regression fails the root finish as well and verifies that partial evidence remains available with zero terminal citations.

The comparative demos with normalized and fixed-term discovery each returned two original citations and a `comparable_both_years` assessment. The offline comparison test also uses submitted local references in a child assessment and delivered references at the root. Bedrock stubs exercised truncation, timeout and finalization exhaustion after acceptance. Verification passed 336 focused RLM tests and 53 related regressions, each with the existing AnyIO deprecation warning. No paid providers were called.

```bash
export PYTHONPATH=Code/src AWS_EC2_METADATA_DISABLED=true HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
python Code/examples/demo_rlm_question.py "What foreign exchange risks does Apple disclose in FY2024?" --trace
python Code/examples/demo_rlm_question.py "What foreign exchange risks does Apple disclose in FY2024?" --fail-finish --trace
python Code/examples/demo_rlm_comparative.py
python -m pytest -q Code/tests/test_rlm_*.py
```

Submitting during investigation spends a tool operation and can consume a provider decision within the same ceilings. A small observation may defer receipts or omit child findings while the retained records stay available in the trace.

#### Live Apple validation

Run `09a6ea22e5cf4784a6b892ab73bb870f` in `rlm-apple-incremental-live-validation.json` interpreted the AAPL FY2024 Item 1A review on its first attempt. Interpretation reported and charged 3,368 tokens in 3.31 seconds and generated 15 discovery phrases. The scan examined all 53 chunks and found five candidates. The child received four candidates and one additional chunk as whole text.

The child submitted `s1`–`s4` at decision five and `s5` at decision six. All five were accepted and acknowledged. The child finished by reference with 104 output tokens, and the root's protected finish used 79. The 6,726-byte child observation delivered all five findings. The root acknowledged and selected all five, added zero new findings, and cited seven exact spans from three original chunks. Of the three submission operations, two accepted child findings and one rejected four root drafts with `unacknowledged_span`. Two subsequent root reads were skipped at the reinvestigation tool limit.

Research used 11 provider attempts, 84,343 reported tokens and 12 corpus operations in 37.81 seconds. Overall usage was 12 attempts and 87,711 reported tokens in 41.12 seconds. Both invocations and execution finished, and research remained incomplete. The previous Apple run used 13 overall attempts and 77,539 reported tokens in 76.08 seconds and returned zero accepted findings or citations. These two runs used different discovery phrases and investigation sequences. The observed differences do not isolate a performance effect. Failed-child retention was exercised offline because the live child finished.

The selected spans include fragments such as “dollar value of the gross margins” and “dollar, while generally beneficial”. The strengthening-currency finding also claims increased component costs and adverse margin effects, while its selected excerpt describes international pricing and derivative losses. The component-cost consequence appears in the adjacent, unselected span. These cases motivate independent entailment checks for fragments and each part of compound claims.

### Durable checkpoints and targeted continuation

The API in `evidenceroute.research.rlm.checkpoint` captures a settled corpus or question result with `create_checkpoint`, writes it with `save_checkpoint`, and validates it with `load_checkpoint`. Version 1 keeps the original intent and resolved plan, accepted findings with stable IDs, recorded evidence deliveries and selections, coverage, comparisons, assignments, citations, and per-run allowances and usage. A question checkpoint also records the interpretation charge. The UTF-8 JSON format is capped at 16 MiB and 64 run records. Saves sync a private temporary file beside the destination and replace the destination atomically.

Loading checks the version and schema, compares a fingerprint of the loaded canonical filing, section and chunk records, and resolves the stored intent against that snapshot. It verifies each excerpt, citation, span and filing-section identity against canonical data and checks the consistency of recorded access and invocation scope. The fingerprint identifies the snapshot. Historical acknowledgement remains a record from a trusted local artifact, and claim entailment remains unverified.

`plan_continuation` selects unresolved executions in plan order. Completed groups with partial semantic coverage stay out of the default selection. Explicit company selection and an optional goal can direct investigation of a gap within a resolved whole group. Missing requirements remain pending against the original denominator. Each `continue_research` call requires an explicit `CorpusLimits` allowance and uses the existing scheduler and runner. The checkpoint preserves prior successes and failures, unions evidence and access by identity, and reports current, historical and cumulative usage.

Historical findings enter a new invocation through `read_prior_findings`. The operation charges a local tool slot and a shared corpus attempt, offers up to four whole findings from that invocation's authorized scope within the existing byte limits, and grants reference access after delivery is acknowledged. A historical excerpt grants access to its own text and source. Coverage counts acknowledged chunks, spans and ranges once across runs.

```bash
export PYTHONPATH=Code/src AWS_EC2_METADATA_DISABLED=true HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
python Code/examples/demo_rlm_checkpoint.py --initial-checkpoint rlm-checkpoint-initial.json \
  --continued-checkpoint rlm-checkpoint-continued.json > rlm-checkpoint-offline-report.json
python -m pytest -q Code/tests/test_rlm_checkpoint.py
```

The offline demo saved and reloaded a two-company FY2024 Item 1A review after Apple finished and Amazon's child failed. It resumed Amazon alone, delivered its retained finding to the new child, and added a second Amazon span. The merged state preserved Apple's finding ID, two required targets, three findings and two original citation chunks. Initial and continuation runs charged four and three corpus attempts, respectively. Overall execution finished and measured coverage stayed partial. The continuation tests also exercised a zero-allowance run and a comparative round trip with counted provider stubs. Verification passed 32 checkpoint tests within 368 RLM tests, plus 53 related regressions. The test runs reported the existing AnyIO deprecation warning. All work for this checkpoint used zero paid provider calls.

Version 1 checkpoints settled runs through explicit saves. Conversation history, automatic crash recovery, cross-snapshot migration, concurrent writer coordination and semantic verification are outside this format. The merged research status remains incomplete after a focused continuation.

#### Live checkpoint validation

`rlm-checkpoint-live.py` ran each phase in a separate Python process with the expanded per-tree profile and a separately authorized one-batch corpus allowance. The FY2024 Item 1A review required Amazon and Alphabet. Loading both checkpoints against the canonical corpus confirmed that the complete first run record and all three original finding IDs survived in the continued checkpoint.

| Stage | Execution and evidence | Attempts / reported tokens | Corpus operations / seconds | Lexical chunks scanned |
| --- | --- | ---: | ---: | ---: |
| Initial | AMZN finished with three retained findings and two citation chunks. GOOGL was pending at `batch_limit`. | 11 / 78,882 | 14 / 44.30 | 107 |
| Continuation | The planner selected GOOGL alone. It finished with four additional findings and four citation chunks. | 10 / 71,734 | 14 / 37.50 | 63 |
| Merged | Both assignments completed against the original two-target denominator. Seven findings and six unique citation chunks survived. | 21 / 150,616 | 28 / 81.81 | 170 |

The initial scan examined 44 Amazon and 63 Alphabet chunks before the batch cap stopped investigation. The continuation scanned the same 63 Alphabet chunks again. The cumulative count measures scan work across 19 pages and three metadata reads. The records also show 176,056 estimated tokens, two delegations, two partition assignments and two finding-submission attempts. Execution finished and research remained incomplete, with partial access for each filing section. Both continuation invocations recorded zero acknowledged prior finding IDs. Same-company historical delivery was established offline.

### Independent semantic verification

`verify_checkpoint` reviews retained findings and comparisons in separately authorized batches. Each batch is a fresh Bedrock Converse invocation with one native `submit_verification` tool. The verifier receives the claim or comparative conclusion and numbered exact selected excerpts with fiscal years. Investigator assessments, rationales and conversation history stay outside the request. An invocation using the same underlying model can share its systematic errors. The results record a second model judgment, with statistical independence and semantic correctness still unestablished.

The verifier must list each material component, including qualifiers, causal links and consequences. Each component receives a support, contradiction or insufficient-evidence assessment. Support and contradiction require selected evidence references. Insufficiency requires a concise gap. Python derives the finding result from the components. An explicit contradiction yields `contradicted`. A mix of supported and insufficient components yields `partially_supported`. Uniform support yields `supported`, and uniform insufficiency yields `insufficient_evidence`. Failed, skipped and missing assessments remain `unverified`. The host checks references and result consistency. Completeness of the component list still depends on the verifier.

Comparative reviews assess the original conclusion and separately classify the risk relationship as shared, more specifically worded, different or unclear. A resolved relationship requires selected excerpts from both years. Earlier-year nonmention and an earlier statement that explicitly opposes the risk have separate fields. The host rejects contradiction attributed solely to a year marked nonmention or insufficient. A different risk in the selected excerpts leaves filing-wide novelty unresolved.

The current span splitter divides at periods followed by whitespace, including after `U.S.`. Apple's strengthening-currency span `848:1098` therefore begins mid-sentence and omits both the opening condition and the adjacent component-cost sentence. The hedge-effectiveness span `1442:1667` omits the preceding forwards-and-options sentence. The verifier sees selected evidence only. Historical span IDs and the segmentation algorithm retain their existing meanings.

`VerificationLimits` bounds attempts, estimated admission and charged usage, generated output, cases per run and batch, selected-evidence payload bytes, and elapsed time. A batch uses at most one provider attempt. Missing usage charges at least the request estimate, and measured overage or late replies retain their charges and leave the batch unverified. Reports show current and cumulative verification usage alongside research and combined usage. Version 2 checkpoints attach review results to stable finding and comparison identities, exact subject digests and the source run prefix. Version 1 files still load. Coverage and original findings remain available, and gap recommendations identify authorized filing sections for optional continuation.

```bash
export PYTHONPATH=Code/src AWS_EC2_METADATA_DISABLED=true HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
python Code/examples/demo_rlm_verification.py > rlm-verification-offline-report.json
python -m pytest -q Code/tests/test_rlm_verification.py
```

The offline fixture uses Apple's two recorded compound claims and reconstructs the Alphabet comparison from canonical FY2023–FY2024 excerpts. In two mocked attempts, the Apple fixture produced two partial results for component costs and hedge contract types, one supported assessment of limited hedge effectiveness, and one contradicted hedge guarantee. In three mocked attempts, the Alphabet fixture produced five supported assessments and one insufficient assessment of the historical conflict claim. Its comparative results distinguished more-specific accelerator wording from a different product-recall risk while leaving filing-wide novelty unresolved. Both fixtures kept research incomplete.

The verifier CLI requires `--live --checkpoint FILE --limits-file FILE` for provider requests and accepts `--kind comparisons` and `--save-checkpoint FILE`.

#### Live semantic-verification results

The saved Apple and Alphabet runs sent scripted research controls to the live verifier. A third run reviewed the actual two-company continuation checkpoint. All three used `rlm-verification-limits.json`. The six source and reviewed files loaded against the canonical corpus. The reviewed files preserved the original research runs, findings, comparisons, citations and coverage. The three JSON reports matched the reviewed records.

| Saved report | Cases | Provider attempts | Reported and charged tokens | Seconds | Recorded verdicts |
| --- | ---: | ---: | ---: | ---: | --- |
| `rlm-verification-aapl-live-report.json` | 4 findings | 2 | 4,286 | 6.26 | One unverified, one partial, one supported, one contradicted |
| `rlm-verification-googl-live-report.json` | 3 findings and 3 comparisons | 3 | 6,484 | 9.93 | Five supported, one contradicted |
| `rlm-verification-checkpoint-live-report.json` | 7 finding records | 4 | 9,487 | 15.42 | Six supported, one partial |
| **Total** | **17 case records** | **9** | **20,257** | **31.62** | **16 valid structured assessments** |

- **Apple.** The hedging review identified the contract-type evidence gap and supported limited hedge effectiveness. The positive limited-effectiveness control and negative full-offset guarantee received their expected verdicts. The strengthening-currency case remained `unverified` with `invalid_assessment`. The exact rejection reason is unavailable. The valid hedging assessment in the same batch survived.
- **Alphabet.** The verifier assigned `contradicted` to the original conflict conclusion and classified the accelerator wording as `more_specific_wording`. It cited the FY2023 general supply-risk passage as support for the underlying risk. It distinguished product recalls from infrastructure supply risks and recorded earlier-year nonmention with filing-wide novelty unresolved. The supported verdict for that comparison applies to its conclusion that the available excerpts leave novelty uncertain.
- **Actual checkpoint.** Alphabet child finding 4 received partial support. Its selected excerpts describe general systems vulnerabilities, while the earthquake-location and AI-specific infrastructure assertions require additional evidence. Amazon root finding 1 and child finding 1 have distinct finding IDs and the same subject digest. The seven case records represent six distinct verification subjects. Research remained incomplete after verification.

The actual checkpoint used 21 research attempts, 150,616 reported tokens and 81.81 seconds. Adding verification brought the recorded sums to 25 attempts, 160,103 reported tokens and 97.23 seconds. Verification added approximately **6.3%** in reported tokens and **18.9%** in measured execution time relative to the recorded research run. These figures describe one checkpoint. The aggregate 16 of 17 measures structured-assessment completion and includes repeated subject matter.

The verdicts are model assessments. For example, the actual Alphabet accelerator finding received support for a causal link between competitors claiming capacity first and difficulty negotiating terms. Its selected SEC sentence presents those as alternative conditions that could cause supply constraints. Control agreement and valid evidence references leave this kind of entailment error possible.

## Corpus-wide acceptance follow-up

The saved Sonnet 4.5 run `ce45e24c55744535b81e80a0756e3428` in `rlm-acceptance-corpus-live.json` asked which companies introduced a new AI-related infrastructure risk in FY2024. It resolved all **25 companies and 50 Item 1A targets**. The scan took **0.250 s** over 3,038 chunks and 4,603,503 characters, including overlap. The 22 candidates were distributed across AMD (15), Amazon (4), and NVIDIA (3). Three batches attempted six companies. Five assignments completed, AMD failed, and 19 groups stopped at the batch limit.

The trace records **55 attempts**, 442,230 input and 23,559 output tokens (**465,789 reported**), 76 corpus operations, and **240.72 s** including interpretation. Research requests summed to 1,357,610 serialized bytes, with a 26,040-byte median and 45,918-byte maximum. The acknowledged retrieval operations delivered 58 chunk-ID occurrences across invocations, 14 of which repeated an ID within the invocation. This count includes distinct spans from the same chunk. The report lacks enough detail to recover the number of verbatim repeat excerpts. The root acknowledged 12 findings, selected nine and cited nine original chunks. It recorded zero finding submissions, zero established novelty conclusions and no separate verification. Execution and research remained incomplete.

AMD exceeded `comparisons[1].assessments[0].rationale` and then combined sources from different filings in one finding. Apple hit the mixed-scope rule. Bank of America exceeded `infrastructure_connection` before recovering and treated prior-year nonmention as contradiction. Some Apple and Amazon claims described both years using excerpts from one year. ConocoPhillips' root and child disagreed on a comparison that conflated support for the underlying risk with support for novelty.

### Discovery, comparative capture and final reporting

- **Discovery.** Apply normalized question phrases and conservative singular/plural variants. For AI infrastructure topics, rank contextual co-occurrence of AI, infrastructure and risk anchors. Strong infrastructure/risk co-occurrence can surface prior-year counterparts with no AI wording. Specific phrase and contextual matches outrank generic terms. Each section keeps its own deterministic candidate cap. Scoped BM25 remains available for gaps. Candidates and lexical misses grant no evidence authority or absence verdict.
- **Capture.** The original `full-corpus` profile reserved one investigator decision and tool opportunity for named native `submit_findings` before protected finish. Each accepted finding was retained immediately with canonical filing scope and exact excerpts derived in Python. The controller recorded submission attempts, accepted findings, rejected records and unused dedicated turns. [Progressive evidence capture](#reliability-phase-1--progressive-evidence-capture) now governs the timing and recovery of these turns.
- **Comparisons.** Atomic captures cite spans from one filing and section. The capture path rejects explicit comparisons against the other requested year and common relative-year formulations in the claim. The comparative finish links year-specific references. It separates passage support, risk category, AI specificity and disclosure relationship. Nonmention, different risks and explicit opposing evidence have separate representations. Python derives source years and requires appropriate evidence from both years for a resolved relationship. Risk categories distinguish AI infrastructure dependencies, AI-enabled threats, general infrastructure risks, unrelated risks and uncertainty. Invalid reference assessments produce sanitized per-record diagnostics while valid peers remain usable. Semantic errors in unrestricted claim text can still require verification.
- **Reporting.** `create_checkpoint`, `review_checkpoint`, and `verification_report` give a supported investigation-and-review path. The verifier receives the selected exact canonical excerpts and adjudicates components. Original findings and comparisons stay in the audit inventory. The final answer identifies unverified, insufficient, partial, supported and contradicted comparisons. It presents supported components from selected evidence with SEC references, and leaves flagged investigator disagreements unresolved. Related comparisons are matched by normalized risk label or overlapping evidence. Rephrasings over disjoint passages can require human review. Filing-wide novelty remains unresolved. Select a gap's company and goal for a caller-authorized continuation and then authorize a separate verification pass. New comparison identities require their own review. No automatic investigation-verification loop runs.

### Full-corpus scheduling and accounting

`full-corpus` uses two company groups per batch and the diagnostic profile's per-tree ceilings. The tree allows depth 1, 18 provider attempts, 6 child attempts, 12 corpus operations, 100,000 reported tokens and a 180-second deadline. Local limits are 6 decisions, 6 tool attempts and 6,000 observation bytes. Two finish attempts per invocation have a 2,048-token output cap and named finish selection. Root and child token headroom are 12,000 each. The profile disables root follow-up retrieval and uses explicit targeted continuation for evidence gaps. Singleton batches reserve only one delegation and the group's two filing sections. Other per-tree ceilings still apply.

Scheduling prioritizes groups with candidates across both years and higher candidate counts, with deterministic ticker tie breaking. All resolved groups, including zero-match groups, remain eligible. The overall allowance must cover the next tree's configured resources before admission. Reported-token thresholds can be exceeded by an in-flight response, and the deadline is cooperative. Checkpoint version 3 stores the complete, validated initial candidate inventory for compact comparative runs and preserves verification history from the earlier format. Resume reuses the inventory without another lexical scan. Earlier checkpoint versions still load. The original denominator and historical finding IDs survive continuation. Completed assignments stay out of default reinvestigation even if root synthesis failed. The report retains pending execution, failures, unresolved semantic outcomes and separate research, verification and combined usage. Save at bounded pass boundaries. An interruption inside a pass resumes from the last saved checkpoint.

### Offline measurements

Both scans below used the original interpretation phrases and the same 50 sections. Toggle `DiscoverySpec.expand_context` to reproduce the phrase-only policy. Times are local medians of five runs. Known evidence contains seven historical Amazon and Alphabet chunks plus two Microsoft chunks. It is a regression set.

| Measure | Original phrase matching | Contextual discovery |
| --- | ---: | ---: |
| Chunks / characters scanned | 3,038 / 4,603,503 | 3,038 / 4,603,503 |
| Matches before caps / retained candidates | 22 / 22 | 172 / 162 |
| Companies / sections with candidates | 3 / 6 | 15 / 29 |
| Known evidence found | 2 of 9 | 9 of 9 |
| Alphabet / Microsoft candidates | 0 / 0 | 12 / 12 |
| Median scan time | 0.250 s | 0.553 s |

Contextual discovery adds incidental candidates. Distribution is uneven. NVIDIA had 30, AMD 28, Intel 21, Meta 19 and Amazon 17. Ten companies had zero candidates. The foreign-exchange regression retained the same candidates under both modes. This comparison measures candidate recall on known passages. It leaves retrieval precision and held-out semantic quality unmeasured.

For the same AMD excerpt, the dispatcher serialized 1,479 bytes for a whole chunk, 566 for a single exact span and 166 for a repeated span reference. The last saves 400 bytes each time that result appears in native history, or 1,200 bytes across three subsequent requests. Exact duplicates within an authorized section can reference a previously acknowledged canonical span in an overlapping chunk. New chunk IDs receive no access credit from such references. Native tool ordering, original result IDs, and acknowledgement rules are preserved. The JSON finish schema fell from 4,707 bytes in the legacy child or 3,772 in the legacy compact root to 2,273 bytes in the capture workflow. These are serialized sizes. They exclude any live token or latency effect and depend on the actual turn sequence.

Bedrock documents explicit prompt caching for Sonnet 4.5 through Converse, including cross-region inference, with a 1,024-token prefix minimum and up to four checkpoints. The installed SDK exposes `cachePoint` for `tools`, `system` and message content. The adapter sends no cache checkpoints. Tool sets and budget notices change at phase boundaries, so a later trial should measure eligible stable prefixes within phases and examine actual cache reads and writes. The current implementation claims no cache benefit. [Sonnet 4.5 model card](https://docs.aws.amazon.com/bedrock/latest/userguide/model-card-anthropic-claude-sonnet-4-5.html) · [Bedrock prompt caching](https://docs.aws.amazon.com/bedrock/latest/userguide/prompt-caching.html)

The canonical scripted profile scheduled **25 companies in 13 batches**, including a singleton, and retained all **50 required targets**. The constrained pass used six delegations and 12 partitions before admission stopped it with `insufficient_delegations`. A fresh process resumed the other 19 groups across ten batches from the saved checkpoint, scanning zero additional lexical chunks. The merged report preserved two historical findings and two original SEC citation chunks. It recorded 28 corpus operations, 25 submission attempts including empty submissions, and 50 partition assignments. A separate AMD failure fixture accepted two findings and cited both after two deliberately invalid finishes. A native stub also covered truncation followed by an invalid reference. The separate verifier fixture used two mocked requests and 1,500 synthetic reported tokens. The merged answer reported partial support for the AMD comparison and printed the supported general infrastructure component while leaving the AI link and novelty unresolved. The remaining company outcomes were scripted abstentions. These experiments exercised execution and accounting with zero paid provider calls.

### Live validation commands

Use the [README budget generator](../README.md#recursive-research-rlm) and the Sonnet 4.5 AWS environment printed there. The CLI uses fixed scope for reproducibility. The Python integration adds natural-language interpretation and charges it to the overall allowance. These live commands await validation.

```bash
export PYTHONPATH=Code/src

# AMD capture and finish regression
python Code/examples/demo_rlm_corpus_research.py --profile full-corpus --live --trace \
  --company AMD --limits-file rlm-milestone-single-limits.json \
  --save-checkpoint rlm-amd-live-checkpoint.json > rlm-amd-live.json

# Small comparison with separately budgeted verification
python Code/examples/demo_rlm_corpus_research.py --profile full-corpus --live --trace \
  --company AMD --company GOOGL --limits-file rlm-milestone-single-limits.json \
  --verification-limits-file rlm-milestone-verify-limits.json \
  --save-checkpoint rlm-small-verified-live-checkpoint.json > rlm-small-verified-live.json

# Full denominator, bounded first pass
python Code/examples/demo_rlm_corpus_research.py --profile full-corpus --live --trace \
  --limits-file rlm-milestone-constrained-limits.json \
  --save-checkpoint rlm-full-live-checkpoint.json > rlm-full-live-initial.json

# In a new process, continue from the settled checkpoint
python Code/examples/demo_rlm_corpus_research.py --profile full-corpus --live \
  --resume rlm-full-live-checkpoint.json --limits-file rlm-milestone-continuation-limits.json \
  --verification-limits-file rlm-milestone-verify-limits.json \
  --save-checkpoint rlm-full-live-checkpoint.json > rlm-full-live-continued.json
```

Use `rlm-milestone-full-limits.json` on the first call for an allowance covering all 13 trees in one pass. Inspect pending assignments after any live allowance stops. For a specific verification gap, add `--company TICKER --goal "Find earlier-year evidence for the same mechanism"` to a resume call and supply fresh allowances. A separate verifier invocation, even with the same model, provides a semantic assessment whose accuracy remains subject to review. Full-corpus live execution, live cost and latency changes, and held-out quality remain open.


## AMD live capture follow-up

The focused AMD run `4837bdbd50f34b999b2543b88f8b0e20` at `71c6733` used the economical `full-corpus` profile. The saved report and validated checkpoint record **6 attempts, 23,300 reported tokens, 16.96 seconds, 187 scanned chunks and 20 candidates**. Four calls delivered six exact spans. One scoped search subsequently returned candidate IDs, and the other search was skipped at the local read cap. The named capture tool received a valid empty list. The investigator and root both finalized by reference. The checkpoint holds zero findings, comparisons and citations, and no submission records were rejected. Execution finished with unresolved analysis.

### What the delivered evidence supported

| Fiscal year | Original chunk and span | Supported observation |
| --- | --- | --- |
| 2023 | `a13ada334ad8f009b2a43f01` `359:520`, `521:724` | Demand varies across AMD end markets. AMD reported significant AI accelerator demand in Q4 2023. |
| 2024 | `e7fbf3d91de1c9c912d9ab11` `970:1167` | AMD reported significant AI accelerator demand since Q4 2023. |
| 2024 | `e8e013b9b919159fb6168bca` `626:787`, `788:999` | Similar demand language recurred in a second chunk. |
| 2024 | `26bd14970249e9ca31c54908` `1319:1486` | AMD expected intense competition in the supply of GPUs and other AI accelerators. |

These are valid year-specific observations. They establish demand variability, demand history and expected competition. The selected sentences and their surrounding chunks leave a particular infrastructure dependency unresolved. FY2023 rank 2 repeats the FY2024 competition sentence. Neither demand nor competition establishes a new infrastructure constraint.

The stronger mechanism was already in discovery. FY2023 rank 3 (`043757f52188a8c6fb2a2857`, `296:513`) says that power or water shortages could impair customers' data-center expansion and consumption of AMD products. FY2024 rank 5 (`483314af3b949a29920abbbf`, `393:680`) repeats the mechanism and adds a potential revenue impact. The executed FY2024 search surfaced that later chunk ID after the allotted reads, and no exact text from either mechanism reached the model. Those two spans support separate general infrastructure findings and a shared underlying constraint. The AI-specific causal link remains unresolved. Other retained candidates concern third-party operations, supplier constraints, export controls and regulation. The root-level `rlm-amd-live-audit.json` contains the six verbatim excerpts, their chunk context, and the ranked candidates with canonical URLs.

### Capture request and targeted changes

The live request contracted from **15,084 to 12,156 bytes** and **5,166 to 4,310 input tokens** at capture. The Converse adapter appends the latest native tool results to its message list and sends the full history with the new tool list. The six span IDs were already acknowledged on the previous turn. The capture request offered only `submit_findings`, used named tool choice, and replaced the investigation budget notice with the capture instruction. An offline replay at `71c6733` retained the earlier messages as an exact prefix. Its tool configuration shrank by 4,805 bytes and its system prompt by 176 bytes, while messages grew by 1,044 bytes. The replay used substitute search arguments because the artifact omitted the original arguments and raw payload. It demonstrates request construction and evidence retention. It cannot determine how the model evaluated those excerpts or why it chose an empty list.

The capture prompt and schema now ask for atomic supported observations from one filing. An evidenced infrastructure risk remains eligible while AI linkage, another fiscal year or novelty is unresolved. The investigator records those gaps as uncertainty. Demand alone supports a demand observation. An empty list remains valid when the excerpts support no useful scoped observation.

The comparative shortlist surfaces one infrastructure mechanism hint per year when the retained lexical candidates contain both a strong infrastructure anchor and a disruption or constraint term. The existing ranking and candidate inventory remain available. The investigator starts with original text from each year, can combine up to four nearby spans from one chunk in one call, and can follow a lower-ranked mechanism or use scoped search as needed. For a resolved two-year assignment, the controller reserves one scoped original-text attempt for each year before the final exploration slots can be used elsewhere. The reservation also applies to a year with zero candidates. This protects an opportunity. Provider behavior, tool errors, deadline and token admission still affect actual coverage.

### Quality profile and continuation

The economical `full-corpus` profile retains its ceilings. Use `full-corpus-quality` for the next live validation. Its nine local tool slots allow four investigation operations per year and one capture. Its nine child provider slots allow six adaptive investigation turns, a capture turn and two protected finishes. Two child pools plus two root assignment turns and two root finishes require 22 shared attempts. The 160,000-token threshold provides room for the longer conversation history. It is a configured ceiling subject to in-flight reported usage, and the actual costs still require live measurement.

| Per-tree setting | Economical | Quality |
| --- | ---: | ---: |
| Shared provider attempts / corpus attempts | 18 / 12 | 22 / 18 |
| Local decisions / tools / child attempts | 6 / 6 / 6 | 9 / 9 / 9 |
| Reported token threshold | 100,000 | 160,000 |
| Observation bytes / deadline | 6,000 / 180 s | 6,000 / 180 s |
| Depth / root follow-up tools / protected finish attempts | 1 / 0 / 2 | 1 / 0 / 2 |

Read `assignment_evidence` for execution state, retained finding counts and years, and findings with verifier support. A completed zero-finding assignment has unresolved analysis. Default continuation selects unresolved execution, and an explicit `--company AMD --goal "Inspect the water and energy dependency in both filings"` selects the completed AMD assignment for a bounded revisit. `outstanding_verification` counts unreviewed or previously unverified current cases. The verifier CLI's `--outstanding` uses `review_checkpoint` to advance the saved review inventory. Settled reviews, including insufficient-evidence judgments, are reused. Each pass has a fresh explicit allowance. Cases that remain unverified may need smaller batches, revised evidence, or explicitly selected IDs.

### Next live validation

The [settings catalog](../examples/rlm_experiments.json) preserves these JSON limits. Export one with `python Code/examples/run_rlm_experiment.py limits NAME`, using the filename below without `.json` as `NAME`. All research files also set 3,038 scan chunks, 328 scan pages, and a 10-second scan allowance. The continuation has capacity for all 25 groups even if the whole first pass fails. Completed groups remain outside its default selection.

| Limits file | Batches | Attempts | Reported tokens | Corpus calls | Delegations / partitions | Seconds |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `rlm-quality-tree-limits.json` | 1 | 22 | 160,000 | 18 | 2 / 4 | 180 |
| `rlm-quality-initial-limits.json` | 3 | 66 | 480,000 | 54 | 6 / 12 | 540 |
| `rlm-quality-full-limits.json` | 13 | 286 | 2,080,000 | 234 | 25 / 50 | 2,340 |

`rlm-quality-verification-limits.json` allows 16 requests, 64,000 charged tokens, 32 items, two items per request, 1,024 output tokens, 16,000 evidence input bytes, and 240 seconds per pass.

```bash
export PYTHONPATH=Code/src BEDROCK_REGION=us-east-1
export BEDROCK_MODEL_ID=us.anthropic.claude-sonnet-4-5-20250929-v1:0
export CLAUDE_TIMEOUT_SECONDS=20 CLAUDE_MAX_OUTPUT_TOKENS=1024

python Code/examples/demo_rlm_corpus_research.py --profile full-corpus-quality --live --trace \
  --company AMD --limits-file rlm-quality-tree-limits.json \
  --save-checkpoint rlm-amd-quality-live-checkpoint.json > rlm-amd-quality-live.json

python Code/examples/demo_rlm_corpus_research.py --profile full-corpus-quality --live --trace \
  --company AMZN --company GOOGL --limits-file rlm-quality-tree-limits.json \
  --verification-limits-file rlm-quality-verification-limits.json \
  --save-checkpoint rlm-amzn-googl-quality-live-checkpoint.json > rlm-amzn-googl-quality-live.json

python Code/examples/demo_rlm_corpus_research.py --profile full-corpus-quality --live --trace \
  --limits-file rlm-quality-initial-limits.json \
  --save-checkpoint rlm-full-quality-live-checkpoint.json > rlm-full-quality-initial-live.json

python Code/examples/demo_rlm_corpus_research.py --profile full-corpus-quality --live \
  --resume rlm-full-quality-live-checkpoint.json --limits-file rlm-quality-full-limits.json \
  --save-checkpoint rlm-full-quality-live-checkpoint.json > rlm-full-quality-continued-live.json

python Code/examples/demo_rlm_verification.py --live --outstanding \
  --checkpoint rlm-full-quality-live-checkpoint.json --limits-file rlm-quality-verification-limits.json \
  --save-checkpoint rlm-full-quality-live-checkpoint.json > rlm-full-quality-reviewed-live.json
```

The first full-corpus pass can exit 1 after saving partial progress. Each additional verification pass requires a new invocation with the explicit limits file. For the Amazon–Alphabet run, compare Amazon's paired semiconductor supplier excerpts (`b79aa2561327a953e141e2aa` and `4d1474550060251037c5f981`) and Alphabet's paired third-party equipment disclosures (`15787429383b3e9839f69716` and `62bad042e2e9d8334c2e6267`). Amazon states substantially the same AI supply dependency in both years. Alphabet states the deployment dependency in both years and names more cost drivers in FY2024. The positive-control replay above audits candidate ranking, acknowledged text and retained evidence for these passages. Novelty remains unresolved.

Native offline regressions replayed the six AMD excerpts and exercised abstention, both-year capture, a missing earlier-year mechanism, and failed finalization after capture. The Amazon–Alphabet fixture retained four year-specific findings and independently reviewed six cases across two authorized stub passes. The second pass reused the first pass's two settled comparisons. The quality workflow retained the 25-company and 50-target denominator across restart. A separate failure simulation left 20 companies eligible after the first six attempts. Continuation investigated all 20 under the new allowance, reusing the initial scan and preserving the failed child's accepted findings. No paid requests were made. At this stage only the offline profile had been measured. The final experiment below records the subsequent live results.


## Final stabilization before corpus-wide evaluation

The quality runs at `b437d97` spent **8 attempts, 40,335 reported tokens, and 29.75 seconds** on AMD and **12 attempts, 63,847 tokens, and 40.68 seconds** on Amazon and Alphabet. Reviewing the second checkpoint added **3 attempts, 6,733 tokens, and 10.44 seconds**. AMD retained three findings from both years. One cross-year draft was rejected. A child risk label exceeded 120 characters and a root assessment used invalid AI context. The general water and power dependency was disclosed in both years, with a potential revenue consequence in FY2024. The selected evidence leaves the AI link unresolved.

Amazon's acknowledged excerpts included the limited semiconductor supplier statement in both years. The exact sentence appeared twice per year in overlapping chunks. The selected offsets at the end of the earlier overlapping chunks had no following text. The offsets in the later chunks ended just before the consequence sentence, which says availability constraints could adversely affect the ability to develop and operate AI technology. The explicit supplier dependency was already grounded. The trace shows an empty submission, zero rejected finding records, and later references to aliases that had never been issued. Native Converse replay kept the delivered results in history. Long history, repeated text, alias confusion, and novelty-oriented assignment wording remain hypotheses about the model's choice. The local audit includes the verbatim spans and their canonical context.

Alphabet retained four findings. The bundled root reply reduced its child result from **4,563 to 2,443 bytes** and offered only the first two FY2024 findings. The FY2023 finding remained in checkpoint state. Four historical finding reviews returned supported and two comparisons returned `invalid_assessment`. The original verification arguments were not recorded. Schema bounds, unknown evidence aliases, wrong-year references, and relationship/evidence inconsistency can produce that code. Historical marks of support also overstated some exact wording. Competitive accelerator capacity does not establish an actual shortage, and the deployment disclosure says it **may** depend on availability and pricing.

The stabilization keeps the quality ceilings unchanged.

- **Capture** indexes up to six acknowledged span locators per year and explicitly invites shared risks as separate, useful observations. Single or two-span reads can supply a following canonical span where it fits the existing byte share. Exact text, offsets, and aliases remain stable. An empty capture remains valid.
- **Root delivery** sends a local alias, fiscal year, claim, and whole selected quotes with canonical chunk and span IDs. Host-side findings keep full metadata. When space is tight, the packer tries a complete two-year comparison, including its context references, then a related cross-year pair. The exact Alphabet finding replay offered all four records in **2,879 bytes** with a two-child envelope of **4,384 bytes**. A pressure fixture offered the central pair in **1,630 bytes** and logged the other two as omitted. Acknowledgement remains restricted to delivered records.
- **Synthesis** gives explicit alias and label instructions. Invalid optional AI context is stripped and its category downgraded where needed, preserving general evidence. When all attempted comparisons fail on correctable inputs and usable aliases exist, a native invocation can spend one existing protected finish attempt on correction. Already valid comparisons stay available. No provider ceiling increases.
- **Recovery and verification** offer at most one lexically related pair per selected company, from up to twelve distinct retained excerpts or excerpt sets per year. A fresh review judges the relationship and the original year-specific claims. Proposals, results, diagnostics, and usage are recorded separately from investigator comparisons. Previously omitted findings retain their original access history. Unclear one-year reviews can provide no earlier evidence and request a gap. Invalid cases retain bounded field and code diagnostics while valid peer results survive. Narrow checks flag categorical dependency language and shortage claims unsupported by competitive-capacity wording. Finding reports can quote reviewed evidence even when a comparison fails. Historical review records are preserved.
- **Evaluation** keeps investigator metrics in new checkpoints so continuation can report company-level capture, rejection, provider usage, and latency. Root and shared verification usage stay in overall totals. Historical invocation telemetry can be supplied with the original detailed report.

Offline checkpoint-only recovery loaded the two actual checkpoints and selected AMD's water/power pair and Alphabet's deployment-cost pair, including its previously omitted FY2023 finding. The scripted verifier assessed both as more specific later wording with the underlying risk already present. Reload preserved the original findings, access ledgers and verification history. The canonical demonstration completed **25 companies, 50 targets and 13 batches**, including the singleton. An initial failure simulation resumed 20 assignments with zero additional scan and a separate verification pass. These are offline control results. The subsequent full-corpus experiment measures live capture and resource use. Independent verifier accuracy remains unmeasured.

### Final live commands

Use the Sonnet 4.5 environment and explicit quality limit files documented in the preceding section. `rlm-stabilization-recovery-limits.json` allows two requests, 12,000 charged tokens, two items, one item per request, 1,024 output tokens, 10,000 evidence input bytes and 60 seconds per recovery pass. The dated historical checkpoints remain valid input.

```bash
export PYTHONPATH=Code/src BEDROCK_REGION=us-east-1
export BEDROCK_MODEL_ID=us.anthropic.claude-sonnet-4-5-20250929-v1:0
export CLAUDE_TIMEOUT_SECONDS=20 CLAUDE_MAX_OUTPUT_TOKENS=1024

python Code/examples/demo_rlm_verification.py --live --recover --company AMD \
  --checkpoint rlm-amd-quality-live-checkpoint.json --limits-file rlm-stabilization-recovery-limits.json \
  --save-checkpoint rlm-amd-recovered-live-checkpoint.json > rlm-amd-recovered-live.json

python Code/examples/demo_rlm_verification.py --live --recover --company GOOGL \
  --checkpoint rlm-amzn-googl-quality-live-checkpoint.json --limits-file rlm-stabilization-recovery-limits.json \
  --save-checkpoint rlm-amzn-googl-recovered-live-checkpoint.json > rlm-amzn-googl-recovered-live.json

python Code/examples/demo_rlm_corpus_research.py --profile full-corpus-quality --live \
  --resume rlm-amzn-googl-recovered-live-checkpoint.json --company AMZN \
  --goal "Compare reliance on semiconductor suppliers and the effects of availability in both filings. Capture year-specific shared risks." \
  --limits-file rlm-quality-tree-limits.json \
  --save-checkpoint rlm-amzn-targeted-live-checkpoint.json > rlm-amzn-targeted-live.json

python Code/examples/demo_rlm_corpus_research.py --profile full-corpus-quality --live --trace \
  --limits-file rlm-quality-initial-limits.json \
  --save-checkpoint rlm-final-corpus-live-checkpoint.json > rlm-final-corpus-initial-live.json

python Code/examples/demo_rlm_corpus_research.py --profile full-corpus-quality --live \
  --resume rlm-final-corpus-live-checkpoint.json --limits-file rlm-quality-full-limits.json \
  --save-checkpoint rlm-final-corpus-continued-checkpoint.json > rlm-final-corpus-continued-live.json
```

The historical verification chain used the following inputs and outputs. Each row represents a separate authorization of the same limits. The command template describes the recorded experiment.

```bash
python Code/examples/demo_rlm_verification.py --live --outstanding \
  --checkpoint "$input" --limits-file rlm-quality-verification-limits.json \
  --save-checkpoint "$output" > "$report"
```

| Input checkpoint | Output checkpoint | Report |
| --- | --- | --- |
| `rlm-final-corpus-continued-checkpoint.json` | `rlm-final-corpus-reviewed-checkpoint.json` | `rlm-final-corpus-reviewed-live.json` |
| `rlm-final-corpus-reviewed-checkpoint.json` | `rlm-final-review-pass2-checkpoint.json` | `rlm-final-review-pass2.json` |
| `rlm-final-review-pass2-checkpoint.json` | `rlm-final-review-pass3-checkpoint.json` | `rlm-final-review-pass3.json` |

## Final full-corpus experiment

At the audited revision `44d9eba50e4c6111aaed63cac908576b2d783133`, the Sonnet 4.5 experiment used the `full-corpus-quality` profile and the Bedrock model configuration above. The artifacts record the profile and limits. The checkpoint does not attest the Git revision or deployed model ID. The question asked which companies introduced a new AI-related infrastructure risk in FY2024 relative to FY2023. The demo supplied the intent, discovery phrases and Item 1A scope programmatically. There was no natural-language interpretation request. The denominator was all 25 companies and both years, or 50 filing sections. Other sections could also contain relevant disclosures.

Each tree allowed two company investigators, depth one, four partitions, 22 provider attempts, 18 corpus attempts, 160,000 tokens and 180 seconds. The initial allowance admitted three batches. Five of six investigators completed. AMD retained three findings before its protected finish failed schema validation and reached `finalization_attempt_limit`. The initial checkpoint retained 11 findings overall. Continuation admitted ten two-company batches covering AMD and the 19 untouched companies. No completed assignment repeated. All **13 actual batches were pairs**, with 26 child invocations and 52 partition assignments against the original 25 companies and 50 targets. The singleton described in the offline demonstration belongs to a different execution.

The complete discovery cache matched across continuation. The first research run was an unchanged prefix of the continued checkpoint, including stable finding IDs, evidence references, quotations and access history. All three review checkpoints preserved the entire continued research state, including original comparisons, citations and counters. The canonical loader checked the snapshot identity, source metadata, chunk text, span offsets and access provenance. The final state was `execution_status=finished`, `research_status=incomplete`.

| Execution | Provider attempts | Reported tokens | Estimated tokens | Measured seconds | Newly settled reviews |
| --- | ---: | ---: | ---: | ---: | ---: |
| Initial research | 39 | 222,632 | 263,866 | 124.30 | — |
| Continuation increment | 141 | 794,092 | 941,207 | 401.83 | — |
| Research subtotal | 180 | 1,016,724 | 1,205,073 | 526.14 | — |
| Initial review | 16 | 40,636 | 48,729 | 68.60 | 29 |
| Review pass 2 | 16 | 37,217 | 46,542 | 48.11 | 29 |
| Review pass 3 | 10 | 24,001 | 29,331 | 34.87 | 18 |
| Review subtotal | 42 | 101,854 | 124,602 | 151.57 | 76 |
| Combined | 222 | 1,118,578 | 1,329,675 | 677.71 | 76 |

Provider attempts count requests. Reported tokens sum available input, output and any recorded cache-token counters. Estimates are separate request-budget estimates. No attempt lacked usage. The initial detailed trace records 211,303 input and 11,329 output tokens. Continuation and verification totals omit that split, so full-run monetary cost is unavailable. Seconds sum measured run intervals, excluding time between authorizations. Subtotals use unrounded times.

Research charged 54 + 180 corpus tool attempts and 6 + 20 finding submission calls. Accepted finding references numbered 11 + 33, with 1 + 1 rejected record diagnostics. The lexical inventory scan charged 328 pages, 50 section metadata reads and 3,038 scanned chunks initially and zero on continuation. Scanning a chunk does not measure delivery or understanding.

### Evidence yield and assessment inventory

Eleven companies retained both years (AMD, AMZN, BAC, GOOGL, HD, JPM, META, MSFT, PFE, PG and V). COST retained FY2024 alone. The other 13 completed with zero retained findings. All 50 merged target access records remained partial and none recorded complete section text. All 25 novelty conclusions remain unresolved. No observed trace establishes the prevalence of risks among the zero-finding companies.

| Cases | Supported | Partially supported | Insufficient evidence | Unverified | Total |
| --- | ---: | ---: | ---: | ---: | ---: |
| Findings | 34 | 7 | 3 | 0 | 44 |
| Comparisons | 27 | 5 | 0 | 1 | 33 |
| Total | 61 | 12 | 3 | 1 | 77 |

Assessment completion was 76/77 (98.7%). These are model judgments on selected evidence. No independent accuracy measurement or exhaustive coverage estimate follows. `findings_with_verifier_support` includes both full and partial support (41/44). Historical comparisons deduplicate identical serialized records. Current comparisons retain the latest run's set per ticker and normalized risk label. Both inventories contain 33 records here, across 29 ticker/label keys. Related labels and multiple assessments of the same passages preclude interpreting the count as unique semantic claims. Later passes selected only outstanding cases and preserved all settled reviews.

Selected passages received `same_risk` for AMD power/water, AMZN semiconductor suppliers and META technical infrastructure, and `more_specific_wording` for AMD. HD, MSFT and PG each had a `different_risk` relationship between selected passages. That outcome cannot establish absence from an earlier filing. A separate HD assessment of AI implementation and integration remains unverified, ID `552b49c73bd1e1044a5c0c240c19178cfe4e87eb7ebe3dc58af0ba1df23ba687`. All three attempts recorded `invalid_assessment`, successively diagnosing `assessment/value_error`, `components.2.statement/string_too_long` and `comparison.earlier_year/inconsistent_support`.

The local evaluator intersects configured control chunk IDs with direct-span or whole-chunk access for receipt, and with retained finding evidence chunk IDs for retention. Amazon accepts either overlapping chunk in each year. Citation membership is a separate test. Checking the offsets confirms that AMD's water/power sentence and Amazon's supplier disclosure were delivered and retained in both years. Alphabet's FY2023 control had neither receipt nor retention. Its FY2024 deployment sentence was delivered at `62bad042e2e9d8334c2e6267:634:926` without a retained finding on that chunk. A chunk hit alone would also match another sentence from the same chunk.

The **separate earlier recoveries** gave AMD a supported shared water/power dependency with a more specific FY2024 potential revenue consequence. Alphabet's recovery supported the FY2023 component. Both FY2024 components were contradicted, with the same recorded gap, “e2 states 'may depend' not 'depends'”. The raw relationship was more specific wording, but the report withheld a verified relationship. These recoveries contribute zero to the full-corpus totals.

The [offline evaluation command](#recorded-results-and-offline-checkpoint-replay) reconstructs these results with the canonical loader, merged coverage and report functions. The earlier `rlm-final-corpus-evaluation.json` describes the first review stage.

### Answer and integration decision

The initial research answer reports batch progress and defers substantive conclusions. The continued output has `result=null`; its checkpoint report lists company yield and unverified risk labels. After three reviews the answer contains qualified excerpts and supported components, interleaved with 25 assignment summaries. For example, “Verifier-supported component. Reliance on a limited group of suppliers for semiconductor products related to AI infrastructure such as GPUs”. The structured relationship and evidence fields are more informative than the text for some comparisons.

* **Verified publication.** The saved answer used one sentence for two relationships, omitted the different-risk judgment and collected ordinary comparison sources from components alone. Recoveries collected relationship sources without printing their IDs. The corrected renderer gives each eligible relationship distinct wording, preserves its evidence pointers in ordinary conclusions, and cites the original chunks inline for both ordinary and recovered relationships. Different-risk judgments leave filing-wide novelty unresolved. Existing verification and disagreement rules still govern publication.
* **Integration blockers for general dispatch.** Interpretation supports descriptive disclosure review and an explicit two-fiscal-year AI-infrastructure comparison. The demo's scripted scope and comparison taxonomy constrain comparative financial and other arbitrary benchmark questions. Discovery gates domain-specific context ranking on the topic. Scope-aware routing needs to surface unsupported questions. Before the general publication milestone, the quality-profile answer deferred substantive evidence to optional verification.
* **Citation contract.** Original `citations` belong to research. `finding_citations` covers supported finding excerpts, including those available only in structured data. `conclusion_citations` covers published comparative components and relationships. The additive `answer_citations` contains exactly the sources printed in the verified answer, deduplicated by canonical chunk ID in first citation order. Exact quotes and spans remain available through finding evidence. The shared `ResearchResponse` expects canonical `Chunk` citations and one verification status, so an adapter still needs to resolve `EvidenceRef` and preserve interpretation outcome, failed/pending execution, evidence gaps and per-case support. `research_status` has no dedicated evidence-abstention value.
* **Empirical limitations.** Sparse two-year capture, missed positive controls, overlapping claims, model judgments, 1.12 million reported tokens and 678 measured seconds make general routing and cost-effectiveness unproven. Comparative evaluation requires reviewed benchmark questions, including answerable and abstention cases. Presentation brevity is an optional optimization after the citation and result contracts are settled.

The offline verified-publication replay increased distinct printed IDs from 27 to 31 and conclusion citations from 17 to 21, including MSFT's earlier water-risk chunk `4815881d3fdefcf0a17e31d7`. AMD's supported recovery now cites both years inline. Alphabet's contradicted recovery remains unresolved. Every printed ID matched the answer citation collection and canonical evidence. The 44 findings, 33 historical comparisons, judgments, one outstanding comparison, incomplete research status, 25 unresolved novelty conclusions and resource totals matched the saved reports. The focused verification, comparison, checkpoint and corpus-reporting suites passed **146 tests** offline.

### General research publication

Corpus research publishes atomic investigator findings with company ticker, fiscal year, original claim text, qualifications and inline canonical chunk IDs. Descriptive runs use the same projection with or without lexical discovery. Finished roots contribute their recorded selections. Unfinished roots can contribute their own retained findings and acknowledged child findings under a partial-evidence heading. Unselected and undelivered findings remain inspectable in the ledger. The projection flags incomplete research, insufficient eligible evidence and the limits of lexical misses. Its claims are semantically unverified, including when viewed alongside a separate verified report.

`answer_citations` contains exactly the sources cited in `answer`, deduplicated by canonical chunk ID in first-citation order. Research-wide `citations` retain their original meaning. Exact quotes and span pointers remain in the finding evidence. `publication_state` reports `selected_evidence`, `partial_evidence` or `insufficient_evidence`. Legacy comparison text uses `comparison_evidence` when it cites assessed passages. These states describe publication yield. Execution status, research status, usage and coverage retain their existing semantics. Separate work is required to assess whether the evidence answers the question, reconcile cross-source operands and broaden natural-language admission.

`checkpoint.publication` reconstructs the same atomic evidence view across saved runs and continuations. Historical findings without reconstructible selections stay in the ledger and the answer flags the gap. Compact comparative research retains its structured comparisons and leaves filing-wide novelty unresolved. The verified renderer and its citation fields remain independent of this view.

The [offline publication replay](#recorded-results-and-offline-checkpoint-replay) rendered 36 selected findings with 30 aligned chunks from the continued full-corpus checkpoint. The earlier descriptive checkpoints render 3 findings with 2 chunks and 7 findings with 6 chunks. The final verified report still has 44 retained findings, 33 historical comparisons, 31 answer chunks, 21 conclusion chunks, 10 published relationships, one outstanding comparison, incomplete research status and unresolved novelty for all 25 companies. Saved judgments and usage matched.

The six focused research, natural-language, checkpoint, verification and comparison test modules passed 210 tests offline. Regression cases cover discovery parity, terminal and partial selections, missing historical selection records, empty and ineligible findings, conflicting claims, canonical evidence and citation order.

## Issue #16 acceptance review

The criteria below refer to the [issue checklist](https://github.com/ibrahimhamza01/EvidenceRoute/issues/16). Implementation evidence is relative to `Code/src/evidenceroute/research/rlm/` unless specified.

| Criterion | Verdict | Implementation and demonstration | Qualification |
| --- | --- | --- | --- |
| Document architecture and operational definition | Satisfied | Architecture and control flow above describes the external environment, root, children, aggregation and stopping. | Bounded RLM-inspired strategy. |
| Read-only access to all 75 filings | Satisfied | `environment.py:71`; environment and canonical hash/provenance regressions. | The experiment selected 50 sections. |
| Recursively analyze selected subsets | Satisfied | `recursive.py:88`; scripted grandchild aggregation in `test_rlm_recursive.py:365`, 26 live children. | Live profile depth one. |
| Preserve original SEC provenance | Satisfied | `findings.py:108`, `checkpoint_validation.py:57`; reloaded all five research/review snapshots. | Source identity and quotation checks do not measure entailment. |
| Aggregate companies and fiscal years | Satisfied | `execute_corpus_research`, `verification_report`; live multi-company cross-year records. | Only 11 companies yielded both years. |
| Inspect corpus coverage | Satisfied | `ResearchCheckpoint.merged_coverage`; 50-target ledger with discovery, access and finding references. | Lexical and semantic coverage differ. |
| Trigger additional investigation on uncertainty/conflict | Satisfied | `verification.py:487` derives scoped gaps, `checkpoint.py:232` selects follow-up, bounded reinvestigation tests and earlier live recoveries. | Final reviews selected saved evidence. No automatic commitment to close every gap. |
| Track depth, tokens, calls and latency | Satisfied | Invocation tree, `CorpusUsage`, `VerificationUsage`; five run intervals and zero missing usage records. | No complete directional billing totals. |
| Bound execution with configurable limits | Satisfied | `budget.py:78`, `CorpusLimits`, verification caps; live batch and finalization stops and mocked budget regressions. | Cooperative time checks and transport timeouts. |
| Trace final claims to original passages | Satisfied | The offline publication replay resolved all 31 printed IDs, including relationship citations, to canonical evidence. Structured pointers preserve exact spans. | Traceability applies to the evidence cited by the renderer. Semantic judgment quality is a separate evaluation question. |
| Qualify incomplete coverage | Satisfied | `checkpoint.py:146`, `verification.py:569`; saved final answer explicitly leaves novelty unresolved. | Completion applies to assignments or assessments only. |
| Run automated tests without paid calls | Satisfied | Scripted clients, mock Converse transports and native regression tests, including continuation and verification. | No independent human validation. |
| Document reproducible Sonnet 4.5 demonstration | Satisfied | Demo, profile, historical invocation chain, limit files/values and offline evaluation above. | Access and local artifacts are prerequisites; live judgments can vary. |
| Preserve ingestion, retrieval and RAG regressions | Partially satisfied | Canonical regeneration, BM25, RAG, provenance and selected dense/hybrid tests passed. | The full dense/hybrid sweep was not certified in this audit. |

The earlier closeout recorded 399 focused RLM, 53 retrieval/RAG/canonical and 40 ingestion/benchmark/routing passes. The final offline audit ran **572 distinct passing cases**, with 30 dense/hybrid cases deselected. No implementation changes or live requests were made for this audit.

## Milestone 2 — evidence-bound generic synthesis

A generic recursive root can use its existing reference finish to answer a question about several disclosures. For example, the offline Apple–Amazon fixture distinguishes conditional exchange-rate exposure in component costs from reliance on a limited group of semiconductor suppliers. The finish contains this optional array inside `synthesis`:

```json
{
  "conclusions": [{
    "statement": "Apple describes exchange-rate exposure in component costs, while Amazon describes reliance on a limited group of chip suppliers.",
    "disposition": "answered",
    "qualification": "The passages describe exposures rather than realized losses.",
    "bindings": [
      {"ref": "d2", "ticker": "AMZN", "filing_year": 2024, "section_id": "item_1a"},
      {"ref": "d1", "ticker": "AAPL", "filing_year": 2024, "section_id": "item_1a"}
    ]
  }]
}
```

A finish accepts up to three conclusions. Each binds two to eight operands covering at least two distinct acknowledged findings. An `sN` alias requires an acknowledged submission receipt. A `dN` alias requires delivery from a child or a scoped prior-finding read. A binding selects all original evidence for its finding. `filing_year` identifies the source filing. Optional `period_text` anchors a reporting period literally in a quoted excerpt, including a historical period discussed in a later filing. Preserve units, conditions and conflicts in the statement and qualification. Descriptive answers can continue using `cite_refs` alone.

Structured callers can set up to eight `ResearchIntent.required_operands` using the binding source fields. Each conclusion must cover them all. A generic review plan can span several filing years and use ordinary discovery. The existing specialized year-over-year discovery path retains its own comparison schema. The host checks source identity, authorized partitions, delivery, required bindings and existing citation limits. A failed proposal is withheld within the same finish. Valid sibling conclusions, separately selected findings and the retained evidence ledger survive.

`published_conclusions` attributes each record to its finished root. Bindings contain stable finding IDs linked to the original quotes and spans. `answer_citations` follows first mention in the answer, beginning with conclusion citations. `answer_disposition` is an **unverified** assessment of the requested answer. A single root may report `answered` within the full authorized scope when its conclusion binds the required operands. Unread chunks in an authorized section keep research incomplete, but they do not by themselves change that disposition. Conditional or conflicting findings can reduce the disposition to `partial`. A rejected conclusion keeps its selections and records a sanitized reason such as `wrong_source` or `unacknowledged_finding_reference`. Missing required bindings can yield `insufficient_evidence` alongside eligible atomic findings. A descriptive answer without an assessment retains a null disposition. Separate roots publish their own conclusions in ledger order. Relationships requiring evidence split across roots remain unresolved.

Checkpoint v4 stores structured requirements and conclusion state in the plan and invocation ledger, including the local receipt IDs needed to check bindings. Loading rechecks root ownership, selection, acknowledgement, canonical evidence and operands. Continuations retain earlier records and may bind historical findings after scoped delivery. Versions 1–3 retain their original meaning and receive no inferred selections or conclusions. Finding-level reviews leave generic conclusions semantically unverified. Entailment, numerical accuracy, sufficiency and filing-wide absence remain outside the structural checks.

From the repository root, run `PYTHONPATH=Code/src python -m pytest -q Code/tests/test_rlm_synthesis.py` for the scripted cases, or use `Code/tests/test_rlm*.py` for the full RLM regression. The tests exercise companies, source years, sections, reporting-period anchors, conflicts, rejected bindings, split batches, citation order, checkpoint tampering and continuation. These offline cases measure contract behavior. Live model accuracy remains open. Natural-language operand extraction is specified in the next milestone and is still scripted, not live.

## Milestone 3 — generalized natural-language interpretation

### Problem and baseline

Milestone 2 can bind a generic conclusion to canonical ticker, filing year, and section operands, but the natural-language interpreter only admitted a descriptive review or a two-fiscal-year AI-infrastructure comparison. An ordinary cross-company, cross-year, or cross-section filing question was rejected or would have been forced onto the specialized comparison executor. At `08324d70` that executor still owns novelty judgments, literal two-year scans, and the historical ranking path.

### Hypothesis

A separate interpretation mode can preserve a comparison through validation and correction while the stored research objective remains `review`. The existing generic discovery, research, synthesis, and publication path can then answer filing-grounded comparisons without a new executor.

### Solution and alternatives

`generic_synthesis` is an interpretation mode, not an execution mode. Its `ResearchIntent.objective` stays `review`, so discovery remains the ordinary phrase scan and the root stays a generic root. The specialized `ai_infrastructure_comparison` mode still requires objective `year_over_year`, exactly two fiscal years, and comprehensive review. Adding a third research objective was rejected because `year_over_year` already selects comparative execution whenever discovery is present.

The interpreter may now use `section_selection: inferred` for inventory section IDs when the question names none. The host records `section_ids` as inferred and appends the inventory explanation. Unnamed risk-factor questions still use the Item 1A default. Named sections, including unavailable ones, stay explicit. Inferred IDs that are not in the inventory are rejected rather than replaced.

For cross-source questions the interpreter fills `required_operands` with two to eight `SourceOperand` bindings. The host canonicalizes an unambiguous company alias to its ticker, checks each operand against the requested companies, filing years, and sections, and keeps unavailable operands on the intent. It does not invent `period_text`. A bare year or any anchor that is not a literal substring of the question is rejected. One section that already discloses several periods stays a review of that filing year, with no required operands and no second finding. Two named sections keep an operand each, even in that same filing. More than eight companies, filing years, explicit sections, or operands — including a corpus-wide comparison on this 25-company snapshot — returns `unsupported_operand_capacity` instead of a shorter operand list.

A correction cannot change `generic_synthesis` into a review, drop a preserved company, year, section, or operand, or replace an inferred section. Ranking, forecasting, external data, and arbitrary calculation stay unsupported when the interpreter says so. The host does not rewrite those judgments into a descriptive review.

Root guidance and the existing generic-root prompt both receive the original question and the required operands. Generic discovery does not add AI-infrastructure context anchors unless the topic itself contains both signals. That boost and the compact comparative prompt remain on the specialized path.

### Supported question contract

| Question | Mode | Execution |
| --- | --- | --- |
| Descriptive disclosure, including a corpus-wide description | `review` | Generic research. No required operands. |
| Risk factors with no named section | `review` or `generic_synthesis` | Item 1A is supplied and marked inferred. |
| Named section, available or not | either ready mode | Explicit IDs are preserved. Unavailable targets stay missing. |
| Section implied by the inventory but not named | either ready mode | `inferred`, limited to inventory IDs, with an explanation. |
| Cross-company, cross-year, or cross-section comparison within eight operands | `generic_synthesis` | Generic research. Objective remains `review`. |
| Explicit question over two or more sections, including one filing | `generic_synthesis` | One operand per requested section. Sufficiency does not require reading every chunk. |
| Comparative figures stated inside one section | `review` | That filing year only. One atomic finding can answer. |
| Two-year AI-infrastructure novelty | `ai_infrastructure_comparison` | Existing comparative executor. |
| Ranking, forecast, external data, arbitrary calculation, or more than eight required sources | `unsupported` | No plan. |
| Missing company, year, or section identity | `ambiguous` | No plan. |

### Interpretation assumptions

Named comparison years are filing fiscal years. A year discussed inside a filing is not a second filing year. Relative periods are ambiguous. The latest snapshot year is still the default only for a review that names no year. Company aliases map to one inventory ticker or stay verbatim. Corpus-wide scope is still `company_selection: all` and does not silently drop a named company. Comprehensive review is required for a generic synthesis and for the AI comparison, and it does not add companies, years, or sections. An operand is required only for a source the conclusion must bind, not for every partition in the scan. `period_text` is empty until a quoted excerpt can contain a literal anchor, and the interpreter may supply one only when that non-year phrase already appears in the question. Conclusions remain `semantic_status: unverified`. A missing operand or a lexical miss does not establish filing-wide absence.

### Verification

Verification used the local full-v1 snapshot (25 companies, fiscal years through 2024, sections `item_1`, `item_1a`, `item_1c`, `item_7`, `item_8`, and `item_15`). The interpreter was a mocked Converse client. Research was a scripted recursive client. No paid provider call and no live model trial were run. Development questions `q045`, `q029`, `q042`, and `q024` are not in this checkout, so they were not executed and no gold evidence was loaded. Each scripted case is one trial. Live token, latency, and accuracy metrics are unavailable.

The scripted cases cover an inferred business-section review, a non-AI FY2023–FY2024 foreign-exchange comparison, a three-year business comparison, an Apple–Amazon comparison, a business-versus-MD&A comparison, comparative periods disclosed inside one FY2024 filing, unavailable operands, ambiguous and unsupported objectives, operand-capacity refusal, a correction that drops a year or operand or the synthesis mode, generic discovery without AI anchors, the legacy AI comparison, a token-budget stop, and an unbound conclusion. The Apple–Amazon result reloaded from checkpoint v4 with the same operands, unverified conclusion, and absence qualification.

From the repository root:

```bash
PYTHONPATH=Code/src PYTHONDONTWRITEBYTECODE=1 python -m pytest -q \
  Code/tests/test_rlm_natural_language.py \
  Code/tests/test_rlm_planning.py \
  Code/tests/test_rlm_discovery.py \
  Code/tests/test_rlm_synthesis.py \
  Code/tests/test_rlm_corpus_research.py \
  Code/tests/test_rlm_checkpoint.py
```

That focused set passed **177** tests. `test_rlm_comparison.py` and `test_rlm_recursive.py` passed **152** more. The [offline checkpoint tools](#recorded-results-and-offline-checkpoint-replay) reproduced the saved historical publication with 44 findings, 33 comparisons, 31 answer chunks, 21 conclusion chunks, 10 relationships, one outstanding comparison, incomplete research, 25 unresolved novelty conclusions, and unchanged judgments and usage. `git diff --check` reported no whitespace errors.

### Before and after

Before, a comparison of Apple's FY2023 and FY2024 foreign-exchange risk was unsupported unless it was restated as the AI-infrastructure task. After, a scripted interpretation plans a generic review of AAPL Item 1A for 2023 and 2024, requires those two operands, and publishes one unverified conclusion. A three-year plan keeps three operands. A nine-company comparison is refused with the eight-operand limit instead of keeping eight companies. The historical AI checkpoint is unchanged.

### Trade-offs and limitations

The host trusts the interpreter’s mode. It will not convert an explicit unsupported or ambiguous judgment into a review, and it will not parse the question itself to decide that one filing already contains the comparison. Live prompt compliance is unmeasured. Generic conclusions are structurally bound and semantically unverified. A bound conclusion can be `answered` while research stays incomplete because the section was not read exhaustively. Relationships split across roots, full-filing requests, and comparisons above eight operands remain out of scope. Ranking, forecasting, external data, and arbitrary calculation are still refused. Live validation is blocked until a provider run is separately authorized; this milestone did not start one.

## Live q045 stabilization

The first live Cisco fiscal-2024 Splunk question used 6 provider requests, 28,610 reported tokens, and 25.11 seconds. It found the relevant passages, spent the child’s six tool calls on weakly ranked mentions, reported product revenue for a total-revenue question, omitted the two section operands, and withheld the root conclusion with only `withheld_conclusion`.

Generic discovery still admits candidates by lexical phrase, then orders each section with the existing BM25 formula over the matching passages. The query is the question clause for that section, so a passage that covers the requested terms outranks an incidental mention of a longer phrase. A component, segment, or balance the question did not name ranks after the same terms without that extra measure. The specialized AI-infrastructure rank is unchanged. Investigator prompts tell the model to read an unresolved part before extra hits and to keep the requested metric, unit, period, and qualifiers. Explicit multi-section questions, including two sections of one filing, keep one operand per section. A single section that already states several periods stays a review. Answer disposition follows the bound conclusion; unread chunks remain an incomplete-research note. Rejected conclusions keep provenance checks and publish the path and code, not the model text. Generic child deliveries send the alias, source identity, claim, and quote instead of repeating filing metadata.

Offline checks are `test_rlm_discovery.py`, `test_rlm_synthesis.py`, and `test_rlm_natural_language.py`. No provider call was made. The saved q045 artifacts were not rerun. A local tool cap can still end investigation while shared budget remains, BM25 cannot recognize a role description that does not use the question’s words, and conclusions stay semantically unverified. The next live trial can reuse the q045 limits. The useful change is the code above, not a larger tool budget.

The second live run answered both parts and then withheld the conclusion as `synthesis.conclusions[0] string_too_long`. Schema diagnostics now name the field, such as `statement` or `qualification`. A conclusion statement may be 1200 characters and a qualification 600, and those limits are in the schema and the finish instruction. One schema rejection can use the remaining reserved finalization attempt; provenance failures still withhold the conclusion and keep the atomic findings. Reading text from an assigned document and section does not close retrieval. Once submitted findings cover every assigned document-section pair, the investigator may finish or keep reading within budget.

The q029 AMD gaming-revenue question failed both interpretation attempts at `requirements.inferred_fields[0]` with `literal_error`. Section scope is only `section_selection`: `explicit`, `risk_factors_default`, or `inferred`. `inferred_fields` accepts only `company_selection`, `fiscal_years`, `objective`, `topic`, and `comprehensive`. A redundant section token in that list is dropped before validation, so an otherwise valid plan is kept. Companies, years, sections, objectives, and required operands stay strictly checked. A remaining literal error names the permitted values in the correction feedback.

## Final stabilization and integration

The following results come from the saved Claude Sonnet 4.5 runs on the full-v1 corpus. Each row is one live trial with investigator assessments and no independent semantic review.

| Saved report | Attempts / reported tokens | Observed result |
| --- | ---: | --- |
| `rlm-generalization-q045-v2-live.json` (`19d7475`) | 8 / 41,752 | Cisco Item 1 findings described how Splunk fits into security and observability. Item 7 reported approximately $1.4 billion in total FY2024 revenue from Splunk. The root exceeded the conclusion length cap and the report retained the four findings. |
| `rlm-generalization-q029-v2-live.json` (`f6cd934`) | 8 / 46,511 | AMD's FY2023 and FY2024 MD&A supported a drop from $6.2 billion to $2.6 billion, about 58%. The FY2023 report explained its own 9% decline and the FY2024 report explained its 58% decline. Both pointed to lower semi-custom product sales or revenue. A search result overflowed the tool batch, and an invalid finding reference required recovery. |
| `rlm-generalization-q042-live.json` (`f6cd934`) | 13 / 76,506 | Both children searched Item 1. The root received NVIDIA's fabless strategy and Intel's selective use of outside foundries. The NVIDIA finding that named TSMC and Samsung stayed in the child ledger. The root's qualification about Intel's four years of investment lacked that period in its bound excerpts. |
| `rlm-generalization-q024-live.json` (`f6cd934`) | 8 / 34,551 | The cited table recorded iPhone revenue. The investigator inferred filing-wide nondisclosure and a change in reporting practice in FY2019 from that evidence. The terminal conclusion also failed the two-binding minimum. |

For generic research, bounded child delivery now ranks whole findings by question terms and discovery phrases, with early representation for separate required sources. Inferred scope can include several plausible sections. A required filing can be bound through its authorized candidate sections. If the highest-priority sections fit the partition allowance and still cover each resolved filing, lower-priority inferred alternatives can be left out and recorded in the scope notes. Explicitly named sections remain required.

A single binding can support a direct answer. An abstention can identify a gap in the reviewed evidence with optional citations. An answer that makes a cross-source assertion still requires distinct acknowledged findings for all required operands and any literal reporting-period anchors. The host rejects common ungrounded disclosure-absence and historical assertions in generic findings and conclusions. Investigators must tie a historical explanation to the change and source that states it.

Generic search pages fit the observation allowance and return a continuation offset. Repeated acknowledged pages and spans use compact receipts. A page or span that has yet to be delivered remains eligible for retrieval. The host keeps the same investigation ceilings and leaves unresolved parts open while tool slots remain. The specialized corpus-wide comparative path retains its capture, continuation, and verification workflow.

The closeout used scripted regression checks and separately reloaded the four saved checkpoints against the canonical corpus. The older live reports remain historical observations. Lexical relevance can miss paraphrases, inferred breadth depends on interpretation and available partitions, and evidence spread across separate roots can remain unresolved. The assertion checks catch common wording and scope errors. They cannot determine entailment for every paraphrase or establish filing-wide absence. Live answer quality, token savings, and latency after these changes remain unmeasured.

## Reliability phase 1 — progressive evidence capture

At `3a9c414`, the `comparative-amd` acceptance investigator received text from six chunks over three investigation decisions. It reached its capture turn after four investigation decisions and submitted an empty list. Its finish then proposed two unacknowledged references. The child used six provider attempts, and the tree retained zero findings. In `q042`, Intel submitted no intermediate findings. Both protected finishes failed schema validation at `synthesis` with `model_type`, and the root could only bind NVIDIA evidence. Reserving a late capture or finish protected an opportunity to reply. Evidence retention still depended on the model using that opportunity correctly.

The controller now requests a named `submit_findings` turn after a successful chunk or span observation can supply citable text for an assigned filing-section pair without a submitted finding. Capture can use spans carried in that request's tool results once the provider acknowledges them. Only successful, deliverable observations with citable spans qualify. If capacity allows, the controller gives untried sources one scoped read turn to join the same capture. It holds a local tool slot and an investigation attempt for capture and protects the first citable read opportunity per assigned pair. In delegation-first execution, later groups retain shared corpus slots for their first reads and, when affordable, one capture per group.

Each valid finding is retained as soon as it passes the existing scope and span checks. An unresolved source can receive one additional capture opportunity. A malformed submission can use it for correction. A valid empty submission stays an abstention over the supplied excerpts and can reopen capture only with fresh spans from that source. Accepted findings suppress automatic capture for their source. Further ordinary investigation and voluntary submissions use the existing budgets. A correction can reuse intact native tool history. Finishing still requires acknowledged aliases, and a failed finish leaves retained findings available for bounded delivery to the parent. Checkpoint formats and resource ceilings are unchanged.

The scripted comparative replay requests capture on the first turn after its initial evidence batch. It tests an abstention with no extra capture and a second opportunity when different excerpts arrive. Mocked Converse tests exercise malformed submissions, an exhausted child finish, sibling corpus reservations, and parent selection of the retained evidence. Run them with `PYTHONPATH=Code/src python -m pytest -q Code/tests/test_rlm*.py`. The acceptance checkpoints can also be replayed offline with `Code/examples/run_rlm_experiment.py replay`.

Capture needs usable source text and remaining decision, tool, token, and time allowances. A protected read can fail or turn up irrelevant text. The model can still abstain or misinterpret an excerpt, and provenance checks establish source and wording.

### Phase 1 live results at `7f616df`

The two acceptance reports under `.rlm-runs/acceptance-7f616df/` are single Bedrock Claude Sonnet 4.5 trials on full-v1. Usage below includes interpretation for q042. Assessments are model-reported.

| Run | Attempts | Reported tokens | Elapsed | Evidence outcome |
| --- | ---: | ---: | ---: | --- |
| `comparative-amd` | 10 | 55,470 | 27.07 s | Two capture turns retained one finding per fiscal year. The root cited both power and water constraint passages. The child assessed the mechanism as shared across the years, with AI specificity unresolved. |
| `q042` | 13 | 69,506 | 42.00 s | Two capture turns retained six intermediate findings across the two investigators. Both children finished. The root published an unverified comparison and four answer citations. The comparison covered NVIDIA's fabless strategy and Intel's selective use of external foundries. Both assignments were confined to Item 1, so Intel's Item 1A disclosure of TSMC dependence was outside the authorized scope. |

## Reliability phase 2 — adaptive scope and evidence recovery

The q042 report exposed a scope failure. The model's inferred Item 1 was treated as both the search location and the binding constraint. The host now treats an inferred section as a starting location. A conclusion still needs a finding from every required filing or explicitly named section, with any literal reporting-period anchor present in the bound quote.

For generic questions with inferred sections, Python uses the existing BM25 index to request a small result page from the first suggested section and another from the remaining indexed locations in each resolved filing. Other suggested sections are candidates in that second probe. An alternative needs a comparable relevance score and additional discovery-phrase coverage. At most one extra section per filing can be admitted when the partition allowance and existing group assignments can accommodate it. One further indexed page can refine the selected alternative's span hints. Probes use up to one quarter of the existing lexical chunk and page allowances and share the scan deadline with ordinary discovery. The report's `scope_probe` records relevance, new phrases, decisions, and probe usage. Coverage reports identify which locations are optional. The required denominator counts one filing for inferred scope and each named section for explicit scope.

A protected investigator can use one host-selected recovery read when the existing allowance can also fit capture. The host prioritizes sources that lack a topical finding matching the requested filing, section, and literal period. If those sources have findings, it can retrieve from an authorized complementary section with additional lexical evidence. Recovery requests exact chunk and span IDs, or one unread chunk from an authorized section when lexical candidates are exhausted. The controller checks the arguments before dispatch. The ensuing capture uses the existing acknowledged-evidence checks and immediately retains any valid finding. The report records the recovery reason and locator.

The saved q042 interpretation replayed through mocked Converse with its recorded limits. Five probe pages returned 40 chunks and selected Intel Item 1A as the sole additional location. The recovery turn delivered Intel's TSMC manufacturing passage from chunk `1a2e74118ced76be22cc80ab`, and the root bound it alongside NVIDIA Item 1 evidence. The resulting version 5 checkpoint round-tripped. Earlier checkpoint versions still replay their recorded scope and evidence. The specialized two-year comparison uses its established scope and capture policy.

Run the offline checks with `PYTHONPATH=Code/src python -m pytest -q Code/tests/test_rlm*.py`. The cases cover explicit scope, partition and scan allowances, complementary reads, empty capture recovery, out-of-scope requests, and exact checkpoint replay. Bounded lexical probes can miss paraphrases or passages below the indexed page. Recovery can end with an evidence gap when time, tools, provider capacity, or usable text run out.

### Phase 2 live result at `70c6add`

The q042 acceptance report in `.rlm-runs/acceptance-70c6add/q042/` records one Claude Sonnet 4.5 trial on full-v1. The run used 13 attempts, 67,481 reported tokens, and 44.24 seconds, including one interpretation correction. Research used 11 requests, 14 corpus operations, and 163,464 serialized request bytes. Five scope-probe pages returned 40 chunks and added Intel Item 1A. Both investigators captured findings, and the root published four citations. Intel's Item 1A findings came from passages about margins and experience in the third-party foundry business. The answer omitted its disclosed TSMC manufacturing dependence.

## Reliability phase 3 — evidence selection and efficiency

The Phase 2 planner stopped looking in a complementary section once any topical finding represented it. In q042, the first Intel capture marked Item 1A as represented even though the selected TSMC cue remained uncovered. The next batch spent Intel's three remaining tool slots on two span reads and a candidate page. Finalization began at the tool limit, and the trace recorded no recovery. NVIDIA used two more investigation decisions after capture. The second read delivered no new chunks. Its investigation requests grew from 14,570 to 22,903 bytes.

Generic recovery now checks whether retained excerpts cover the complementary cues that admitted an optional section. It can request a different canonical passage from a section that already has a finding. Fresh spans with an uncovered cue can also trigger capture when they arrive through an ordinary read. Recovery and bounded child delivery prioritize new cues across the required sources. Exact repeat span reads and acknowledged repeat candidate pages return receipts without new evidence. The dispatcher checks these receipts against the acknowledged inventory.

For a focused question with a complete discovery pass, a generic investigator can proceed directly to protected synthesis once its retained excerpts cover the question-linked lexical anchors for each required source and no complementary read remains. The final request presents an alias-only schema. A compact context includes accepted or offered aliases with their exact quotes and preserves the latest native assistant message and tool results. The adapter uses it when it is smaller than full history and the conversation carries ordinary tool exchanges. Conversations with reasoning blocks replay their original history. The host still requires acknowledged receipts before accepting aliases. Open-ended questions, unresolved cues, and incomplete discovery retain the regular investigation and finish paths. Shorter candidate lists and scoped tool menus reduce repeated prompt material. The specialized comparison uses its established execution and history.

An offline reconstruction used the archived q042 limits, interpreted scope and discovery phrases, and the initial span and finding records from its checkpoint. Mocked Converse supplied the original type of follow-up actions where available and used substitute arguments for the unrecorded search. Under the same mock strategy, research moved from 11 to 10 requests, from 14 to 11 corpus operations, and from 155,826 to 90,513 serialized request bytes. The updated reconstruction captured the Intel TSMC manufacturing passage and bound it alongside NVIDIA evidence. Both versions produced replayable version 5 checkpoints. The serialized sizes describe this reconstruction. Phase 3 live token use, latency and answer quality remain unmeasured.

Run the offline regressions with `PYTHONPATH=Code/src python -m pytest -q Code/tests/test_rlm*.py`. They cover represented sections with an uncovered cue, exact repeat reads, alias-only synthesis, invalid aliases, and native tool-result replay. Lexical coverage guides the choice to synthesize. Paraphrases and unindexed details can still leave evidence gaps, and semantic support remains subject to review.

### Phase 3 live failure and correction at `81955fe`

The q042 acceptance report under `.rlm-runs/acceptance-81955fe/q042/` records one Claude Sonnet 4.5 trial. The run used 14 provider attempts, 66,779 reported tokens and 45.07 seconds including interpretation. Intel Item 7 scored 54.9851 against Item 1A's 54.0044 in the chunk probe. Choosing a section before examining its best passages sent recovery to a description of Intel Foundry's competitors. NVIDIA retained a direct disclosure, made two more investigation requests and failed its first finish with `too_long` on both `new_findings` and `cite_refs`. Neither child reached compact synthesis. The readiness rule required literal question words such as “outside” even when a passage described the relationship using other wording.

The correction keeps BM25 as the candidate generator. The repository also has dense and hybrid retrieval, and ordinary discovery already scores question terms within passages. The comparative miss involved the issuer's role in the sentence, so scope selection now examines bounded passage pools from the leading alternative sections before choosing one. It prefers a direct disclosure carrying a complementary detail, with chunk BM25 used after passage relevance. Recovery ranks the exact candidate spans and discounts competitor-only mentions when the question asks about the issuer's own activity. Validated child findings receive the same passage-relevance priority when delivery must fit a byte limit. These are local ranking signals. A scoped quote still needs semantic review for entailment.

The existing generic capture decision can report whether retained findings answer the assignment. A sufficient assessment can settle the child directly when local validated findings cover the distinct required sources and period anchors and the host has no unresolved complementary read. The parent receives those findings through the ordinary delegation result and must acknowledge them before citation. Direct settlement creates no child citations or terminal alias selections. Unassessed captures can enter compact reference-only synthesis when the bounded evidence is responsive. A request for more evidence leaves investigation open. The final schema advertises the remaining finding capacity. A reference-only child reply can discard surplus terminal drafts and repeated references within the same decision while retaining the existing ledger and validating every selected alias. The specialized comparative workflow and checkpoint formats are preserved.

The offline reconstruction started from the saved interpretation, limits, initial span deliveries, and captured claims. The report omits raw tool arguments and the rejected finish JSON. The reconstruction used checkpoint offsets, substitute search arguments, and representative overflowing arrays that reproduced both recorded length errors. The original code selected Intel Item 7, retrieved competitor text, and required NVIDIA's second finish. Under the correction, Intel Item 1A supplied its direct TSMC manufacturing disclosure, both children used compact synthesis, and NVIDIA's surplus terminal material required no retry. Research moved from 13 to 10 requests, from 12 to 10 corpus operations, and from 161,714 to 79,182 serialized request bytes. Both versions produced replayable version 5 checkpoints. A separate mocked capture exercised direct child settlement. The archived replies carried no sufficiency field, so the reconstruction used the unassessed path. Phase 3 correction metrics are offline.

### Interpretation reliability at `96df992`

The saved q042 retry under `.rlm-runs/acceptance-96df992-retry1/` spent two interpretation attempts and 9,396 reported tokens before research could start. The first attempt reported `extra_forbidden` at the submission level. The correction reported `operands_required`. The report omits the raw submissions, so the extra field's identity and the exact operand payload are unknown.

The interpreter discards an exact echo of the original question or a top-level requirement that exactly duplicates its nested value. Conflicting echoes fail with a fixed code and known field path. Unknown fields still require correction. Nested operand errors identify declared fields by name, and diagnostics omit submitted values and unknown keys.

For generic synthesis with named companies and explicit filing years, the host can derive omitted or empty operands after validating the scope. Exactly one dimension must vary across companies, years, and explicitly required sections. Inferred alternative sections remain evidence locations for the same filing. The host preserves unavailable sources and derives no reporting-period anchors. A correction can reuse a complete prior set of validated operands, including literal period anchors. Partial operand lists, unclear pairings, and conflicting corrections remain subject to validation. Valid ambiguous or unsupported outcomes retain their existing handling.

Mocked Converse tests cover both recorded failure shapes, duplicate and conflicting fields, source derivation, and period preservation. An offline check also took the prior successful q042 scope and phrases from `acceptance-81955fe`, removed the operands, and recovered the same two FY2024 Item 1 operands against the full-v1 inventory. A recognized echo with uniquely determined operands succeeds on the first attempt. An unknown field still uses the existing correction, which can recover omitted operands within the same attempt and token ceilings. Run the tests with `PYTHONPATH=Code/src python -m pytest -q Code/tests/test_rlm_natural_language.py`. No live provider request was made for this correction.

### Deterministic recovery execution at `0302e2c`

The saved q042 run in `.rlm-runs/acceptance-0302e2c/` selected the Intel Item 1A disclosure in chunk `1a2e74118ced76be22cc80ab` at offsets `1155:1353`. Claude returned two reads despite the forced tool choice. The controller rejected both with `evidence_recovery_only` and spent the one recovery opportunity. NVIDIA retained three validated findings, then made two more investigation requests and entered finalization at the investigation limit.

The controller now executes the existing selected read through the scoped dispatcher, charging one local tool call and one shared corpus attempt. It reserves room for capture and needs no provider decision for the read. The next capture request carries the recovery excerpt as ordinary user text after the native receipts for the preceding tool calls. Only those real calls have tool result IDs. The provider must acknowledge the request before the recovered spans enter the evidence ledger. A rejected request leaves those spans unavailable for citations and findings. The existing ranking, interpretation, checkpoint formats, and resource ceilings are unchanged.

The archive omits the capture assessment and the raw recovery tool arguments. The offline replay used saved scopes, findings, offsets, and the two-call shape with substitute arguments. On the original code it reproduced both recovery rejections and the missing disclosure. With the saved NVIDIA findings, a mocked `needs_evidence` assessment reproduced the extra investigation turns, an omitted assessment led to compact finalization, and `sufficient` allowed direct handoff. The live assessment remains unknown. New decision diagnostics record fixed reason codes for the assessment, pending work, and evidence sufficiency, without provider text.

With the same NVIDIA assessment in both offline runs, research went from 12 to 10 provider requests and from 136,536 to 112,756 serialized request bytes. Corpus operations rose from nine to ten as the actual read and capture replaced the rejected batch and follow-up read. The recovered Intel finding and the NVIDIA evidence were bound in the answer, and both checkpoints round-tripped. Run the regressions with `PYTHONPATH=Code/src python -m pytest -q Code/tests/test_rlm_recursive.py`. These results use mocked Converse and no paid requests.

### General reliability correction at `9479e0f`

The final acceptance directory contains four reports. The same-revision q042 report is under `.rlm-runs/acceptance-9479e0f/`.

| Run | Saved evidence path and outcome |
| --- | --- |
| q029-v2 | Both interpretation attempts reported `extra_forbidden` at `submission`. Research never started. The report has neither the rejected inputs nor the names of the extra fields. |
| q045-v2 | Both required sections were assigned. Item 7 delivered and retained three financial findings from `417d9471d77c1e51edaac777`, including the $1.4 billion contribution. Item 1 originally delivered general security text from `99a69b3137f6fbd426517ed9`. Its strategy spans were in the shortlist and absent from the delivered offsets. Recovery read the employee check-in passage in `62472954bb5dd282e4a7cb01`, and the later read delivered executive biography text. Neither capture accepted an Item 1 finding. The root rejected the conclusion with `missing_operand`. |
| comparative-amd | Both years received acknowledged text before capture. The first capture retained one FY2023 finding. Two records failed `cross_year_claim`, one in each capture. The raw drafts and their exact references are missing. Later, the child received the FY2024 water and energy disclosure in `483314af3b949a29920abbbf` at `393:680`. The source had exhausted its capture retry, and the correct passage never reached capture. The answer cited only FY2023. |
| q024 | The initial and recovery reads failed to yield a supported iPhone unit count. Both captures were empty, and publication recorded insufficient evidence without claiming filing-wide nondisclosure. |
| q042 | The selected Intel Item 1A manufacturing disclosure was delivered, captured, acknowledged by the root and cited alongside NVIDIA. The answer was marked unverified. |

The interpretation request now asks for semantic choices and lets Python fill omitted objective, comparative comprehensiveness, scope notes, and uniquely determined operands. A rejected schema response names the allowed keys for the affected object. When a correction supplies a valid requirements object, the host can discard unrecognized outer metadata. Known scope echoes must agree, unknown nested fields still fail validation, and previously validated scope stays protected. Requiring explicit company scope, filing years and section selection preserves uncertainty handling and reporting-period constraints.

Missing-source recovery now prefers authorized passages that connect several existing discovery cues. It can select unread offsets in a chunk whose other spans were already delivered. Complementary-evidence ranking is unchanged. A failed capture can still get one repair with the same evidence. An unrepresented source can become eligible again when it receives fresh canonical evidence, within the same attempt and tool limits. Comparative capture still requires one source year per finding. Rejected cross-year claims receive a fixed repair instruction and never enter the ledger.

Detailed traces record delivered span IDs, the sources targeted for capture, and record-to-source attribution when provenance resolves to one filing section, even if claim validation then fails. Per-source progress connects retrieval, acknowledgement, capture attempts, rejection codes, retained findings, parent acknowledgement and published chunks. Records without a validated source remain unattributed; scope and coverage reports still show unresolved and unassigned sources.

Offline q045 replay reproduced the employee check-in recovery and the missing Item 1 binding. With the same archived shortlist and initial deliveries, recovery instead returned the Splunk security and observability spans in `99a69b3137f6fbd426517ed9`. Mocked capture retained both sections and the root bound them, using five research requests versus seven in the baseline. Mocked comparative replay reproduced both original rejection codes with substitute drafts, then used the fresh FY2024 span to capture and publish both fiscal years at the original ten requests and eight corpus attempts. The saved q029 inputs were unavailable, so mocked interpretation checked the two outer-field failure shapes with representative metadata. These replays exercise host behavior and leave live model behavior unmeasured. Run the offline suite with `PYTHONPATH=Code/src python -m pytest -q Code/tests/test_rlm*.py`.

### Planned execution and the obligation ledger

Natural-language and corpus research now use host-coordinated collection. Interpretation validates explicit source dimensions even when the model supplies an operand list. The host compiles the resolved plan into obligations for filing, section and literal period. Alternate sections can serve the same obligation. Unavailable filings stay in the denominator with an explicit reason. Collection and synthesis consult the same obligations. Exact span provenance and distinct finding assignment apply at binding time.

Python schedules whole company groups, primes them with ranked canonical spans from existing discovery, and drives capture, exploration and return. The investigator can still search, request more evidence, or delegate a narrower scoped problem. A returned finding is validated individually. A rejected sibling does not discard it. The host only grants evidence access after a provider response acknowledges a packet. Fresh decisions carry bounded user text, with exact excerpts recalled only where needed for capture repair. Tool-use IDs come from genuine provider replies. The planned path removes paid initial delegation, first-read and reference-only child finish decisions. The lower-level recursive interface and explicit historical scripted runs retain the native tool conversation protocol for compatibility.

Batch budgets are clipped to remaining allowances. Resolvable partitions can run when another source is unavailable or a whole group exceeds the remaining partition budget. The host consolidates findings from all collected batches before synthesis, gives each required obligation priority in packet packing, and derives source metadata from acknowledged aliases. Comparative packets keep an issuer's years together. Broad reviews may synthesize several explicitly partial packets within the existing allowance. Synthesis is the existing answer or comparison assessment stage. No extra assessment stage is required.

Version 6 checkpoints add obligation progress, authorized work targets, and synthesis packet acknowledgement alongside the invocation graph. Version 7 adds information requirement progress when a run has information requirements. Versions 1–6 remain readable. The ledger distinguishes retrieval, investigator delivery, validated findings, synthesis acknowledgement and selection. Continuation targets authorized locations with collection gaps and reuses retained findings for synthesis when the gap is in the answer. Fully cached discovery can be reused.

The ledger tracks source representation and question-level information requirements. Semantic entailment, causal claims and comparison judgments remain unverified until separately reviewed. A partial scan can miss relevant paraphrases, and an oversized evidence set can leave a packet incomplete. The existing per-conclusion reference ceiling prevents a single full cross-source conclusion over more than eight source obligations. Broad descriptive work can publish supported partial conclusions. An unsatisfied obligation records a gap in the available evidence.

**Live acceptance criteria.** Keep the corpus identity, profiles, overall ceilings and provider configuration fixed. Compare the same acceptance questions and at least one multi-batch run to their saved baselines. Require zero provider decisions for initial assignments, host primer reads and child reference-only finishes. Record provider attempts, input tokens, serialized bytes by phase, maximum packet bytes and corpus attempts. Require every selected finding to trace back to an exact acknowledged span and an acknowledged synthesis packet. Require every unavailable or unrepresented obligation to report a gap, and rerun a targeted continuation to check that previously covered sections are skipped. Check that the supported business and financial sections, both comparative years, the cross-issuer disclosures and the legitimate abstention survive the change. Compare answer quality against the original excerpts and leave unverified claims labeled. Offline mocked Converse and saved-checkpoint replay validate host transitions and provenance; live answer quality, latency and token savings remain unmeasured.

### Host-owned interpretation and synthesis at `34924d7`

The two reports in `.rlm-runs/architecture-34924d7/` expose separate failures. q029-v2 never reached research. Its first interpretation rejected `objective_mode_mismatch`, and its correction rejected `comprehensive_required_for_synthesis`. Both fields were still exposed to the model. The provider schema now omits them. Python compiles the executor from the semantic mode, requires comprehensive scope for both comparison modes, and preserves an exhaustive review when the request explicitly asks for it. Legacy copies of these fields have no authority. The model still resolves meaning, suggests evidence locations and identifies required source pairings when the host cannot derive them.

For Cisco, Item 1 was represented by an employee check-in passage and an executive biography. Neither described Splunk's product or security strategy. The shortlist already included the business-strategy spans in `99a69b3137f6fbd426517ed9`, but neither span reached the investigator. The Item 7 primer delivered deferred-revenue text. A later read delivered the separate $1.4 billion total-revenue sentence at `332:422` in `417d9471d77c1e51edaac777`. The retained claim naming that amount cited only `273:331`, which stated the acquisition date. The terminal provider acknowledged all eight findings and returned two rejected records. The trace records only the coarse rejection code, so the cause of each rejected draft is unknown.

When explicitly required sections answer separate parts of a question, the primer now uses the existing section-specific discovery order. An offline selection check using the saved Cisco scope and phrases chose the security and observability spans at `988:1148` and `1149:1362` and the total-revenue sentence with its adjoining acquisition sentence. Planned capture and synthesis also check that cited excerpts contain any literal dollar amount asserted, allowing equivalent units and formatting. That check establishes the presence of an amount. It does not determine whether the amount is the metric the question asks for.

Synthesis records sanitized schema, alias, source, period and grounding failures. A whole-question answer must bind each required operand. A supported partial conclusion can bind only its own sources and is retained independently of a rejected whole answer. The host can make one correction from the existing finalization allowance, with the same packet and aliases, after preserving valid peers. If synthesis still produces no valid answer, publication preserves bounded, exact filing excerpts for review and keeps the answer insufficient. An explicit empty result remains a valid abstention. Historical checkpoints remain readable.

Mocked Converse checked that a scope error can be corrected without discarding a valid partial and that exhausted synthesis exposes its failure. Offline replay of the saved Cisco checkpoint retains original excerpts without reasserting the uncited revenue claim. No live model outcome was measured.

### Question-level evidence requirements after `8e3bc22`

The latest live reports are under `.rlm-runs/architecture-8e3bc22/`. The AMD run (`q029-v2`) marked its answer complete with both fiscal reports represented. It gave the direction and stated reasons, but omitted the 2023 and 2024 Gaming revenue levels and the 58% decline. Two retained records repeated the same partnership claim and excerpt. An FY2024 draft failed literal amount validation after the quantitative passage had been delivered. The trace gives the rejection code and source, while the rejected wording is unavailable. Cisco (`q045-v2`) bound its business description and the exact passage for the $1.4 billion revenue contribution. The two baselines used Claude Sonnet 4.5 through Bedrock and charged six and two research provider attempts respectively, plus one interpretation attempt each.

The existing interpretation call can now identify separate measures, requested values and changes, reporting periods, reasons, and relationships. A requirement may name an expressly requested section or apply to each required source. The host also recognizes explicit quantitative and multipart wording in older intents. The resulting ledger rows record validated, synthesis-acknowledged, and selected findings and expose unresolved parts in `synthesis.information`.

Priming and recovery rank passages for unresolved requirements within the authorized discovery shortlist. The ranker looks for the requested measure and its value or relation in the same clause. Adjoining exact spans can supply an antecedent for a stated reason. Synthesis gives responsive findings priority and collapses repeated claims that carry the same evidence for the question. An answered conclusion must bind the required sources and address the information requirements using their bound excerpts. The existing correction attempt can fill an omission, and supported partial conclusions remain available.

If a local draft fails a literal quantity or assertion check, the investigator can recall already acknowledged support or use an existing read slot to fetch the exact excerpt from the same filing section. The next capture may resubmit the draft with the exact references. The normal scope, acknowledgement, canonical span, and grounding checks still apply. Monetary amounts and rates keep their units during validation. The same packet, tool, provider, and finalization ceilings apply, including when capacity runs out before repair.

Offline replay of the saved shortlist selected the AMD passage with both levels and the 58% decrease, together with the adjoining reason. The saved AMD answer is partial under the new ledger, and its four retained records consolidate to three distinct claims. A reconstructed answer using the exact excerpts covers the comparison and both reasons. The saved Cisco answer remains answered and its exact $1.4 billion contribution still ranks ahead of incidental financial mentions. Scripted Converse tests exercise an incomplete synthesis, duplicate capture, recall of an acknowledged span, a charged read of an unread supporting span, and checkpoint round-trip. Run them with `PYTHONPATH=Code/src python -m pytest -q Code/tests/test_rlm_recursive.py -k 'coordinated_information or planned_claim_repair'`. The matching rules are conservative lexical and provenance checks. They can miss paraphrases, and the offline tests do not measure live model behavior.

## Reliability repair after `ce7131c`

### Problem and baseline

The live acceptance run in `.rlm-runs/comprehensive-ce7131c-20261129-085048/` kept the same profiles, corpus, and ceilings as `ce7131c`. Nine checks ran. q010 and q024 stopped in interpretation. q038, q042, and q045-v2 collected cited excerpts and then rejected every conclusion. The six-company comparative run finished collection with three `tool_call_limit` skips, no validated FY2023 evidence for META or NVDA, and duplicate comparisons. Continuation then treated previously selected issuers as open again.

q010 failed both interpretation attempts with `scope_notes_required` because the provider sent `scope_notes: null`. q024 failed the same way on the first attempt. Its correction then changed `section_ids` and was rejected as `correction_changed_scope`. The host already filled a missing `scope_notes` key, but an explicit null still reached the consistency check.

q038, q042, and q045-v2 each returned two conclusions. Each conclusion cited one company or one section. `_generic` required every `answered` conclusion to bind every required source, so both records were discarded with `missing_operand` on the correction as well. Cisco's Item 7 capture cited product-category revenue, including the $1.2 billion Security figure, and did not deliver the total-revenue contribution passage that earlier ranking had preferred. Overlapping fallback requirements (`revenue` related to Splunk, and a second Splunk relationship) let incidental revenue clauses outrank the requested contribution. Comparative findings skipped `unsupported_assertion` whenever a comparison scan was present, so filing-wide absence wording could be retained. Invalid AI context on a comparison rejected the comparison instead of keeping the infrastructure assessment. Continuation rebuilt obligation gaps for issuers the new run did not revisit, and `plan_continuation` treated `not_delivered_to_synthesis` as a reason to collect those issuers again.

### Hypothesis

The failures are host checks that treat descriptive metadata, per-conclusion completeness, and lexical overlap as if they were provenance. Generating scope notes in Python, judging source coverage after conclusions are combined, and using lexical overlap only to rank passages should keep the cited evidence without relaxing exact span, period, or quantity checks.

### Solution and alternatives

Scope notes are no longer a provider field. `_normalize_inference` drops a missing or null note. Python writes the note from the validated inferred fields and section selection. Companies, years, sections, operands, information requirements, and discovery phrases stay provider responsibilities because they change what is retrieved. An explanation is still required for an ambiguous or unsupported outcome because that text is the public result.

A conclusion is checked against the findings it cites: acknowledged aliases, authorized source, period text, and literal amounts. It does not have to bind every required source. Conclusions with the same evidence are replaced when a correction arrives. A later conclusion replaces an earlier one only when the statements are nearly the same and one evidence set contains the other. Distinct companies and sections both remain. After the packet, Python records `incomplete_coverage` when the combined conclusions still omit a required source, and that hint can use the existing correction attempt. Publication marks the answer answered when those conclusions together cover the required sources and no information gap remains. One company or section conclusion stays partial on its own.

Each information requirement has a stable id derived from its kind, subject, related entity, periods, section and source. Investigator `requirement_assessments` judge the claim against the finding’s exact spans. Synthesis assessments cite a subset of the conclusion’s evidence aliases and assess whether those excerpts answer the requirement. Each assessment records `supports`, `does_not_support`, or `uncertain` with a rationale. For a multi-part conclusion the assessment can quote the portion it addresses. The host resolves references and checks source identity, authorized scope, periods and literal quantities. Bare `requirement_ids` cannot close a gap. Conclusions remain `semantic_status="unverified"` pending independent verification.

`compile_information` adds a fallback requirement only when no interpreted requirement already covers that component. Coverage means a compatible kind, a compatible section, and subject words that are a subset either way. A change does not cover its explanation, so a reason asked for in the question is still added when the interpretation omitted it.

Discovery ranking now prefers a passage that places a quantity on the question's own entity and metric, then term coverage, then the penalty for a measure qualifier the question did not name. A component that follows the metric, such as revenue in a product category, is a narrower figure than the metric stated on its own. Inflected forms such as contributed and contribution count as the same ranking term. `information_read` selects the strongest window for each unresolved requirement and keeps the adjacent exact span when the selected sentence depends on it for an antecedent or unit and the gap is at most eight characters. Attempted span ids are recorded and skipped on the next recovery. While a source still has no finding, a recovery read of a source that already has a finding is skipped if the remaining tool slots are needed for the open sources, and recovery spans for covered sources are not offered as capture candidates.

Comparative findings use the same `unsupported_assertion` check as other findings. A filing-wide absence, an unsupported change in reporting practice, or a novelty claim that is not in the cited excerpt is rejected. A missing prior year stays an unresolved comparison, not evidence that a risk is new. Synthesis runs the same AI-context repair as comparative finish: an `invalid_ai_context` assessment keeps the infrastructure comparison, clears the AI link, and records the issue. Contextual AI relevance still requires a same-company, same-year excerpt that states the AI connection.

Comparisons with the same issuer, years, finding ids, outcome, relationship, and assessment are one comparison. A different entailment or a different finding set is kept. Comparative synthesis packets keep every issuer-year that still has a finding before another issuer is added to the packet.

Continuation selects companies from collection gaps only: not retrieved, not acknowledged, no validated evidence, no responsive evidence, or an unavailable source. `unselected`, `not_delivered_to_synthesis`, `not_addressed_in_answer`, and `semantic_match_unresolved` do not reopen collection. A later run that did not revisit a source does not erase an earlier selection. Publication still merges comparisons and keeps earlier generic conclusions whose sources the latest run did not target. Unverified semantic status is not a collection gap.

An alternative was another model pass that rewrites scope notes, judges entailment, or reconciles conclusions. That would add a mandatory stage and spend attempts the current ceilings do not have. The host already has the validated scope, the cited spans, and the quantities.

### Verification

Offline checks are the existing RLM suite plus the interpretation, synthesis, discovery, and continuation cases these branches cover. No live provider call and no git mutation were made for this repair.

```bash
PYTHONPATH=Code/src python -m pytest -q Code/tests/test_rlm_natural_language.py Code/tests/test_rlm_recursive.py Code/tests/test_rlm_synthesis.py Code/tests/test_rlm_discovery.py Code/tests/test_rlm_comparison.py Code/tests/test_rlm_checkpoint.py
```

Scripted interpretation now accepts an inferred topic with `scope_notes` null and records a host-written note. Scripted synthesis keeps a one-source conclusion and asks for `incomplete_coverage` instead of discarding it as `missing_operand`. The question-ranking fixture still places the total-revenue sentence ahead of product revenue and an incidental acquisition mention. An offline replay of the saved Cisco Item 7 candidates, using the interpreted requirement `Splunk revenue contribution`, selects span `332:422` in `417d9471d77c1e51edaac777` together with the adjacent acquisition sentence `273:331`. The product-category sentence that the live capture cited is not a direct match for that requirement. That replay does not rerun the investigator.

### Before and after

| Observed failure | Host behavior after this repair |
| --- | --- |
| q010, q024 `scope_notes_required` | Null or missing notes are ignored. The note is generated from inferred companies, years, topic, and section selection. |
| q038, q042, q045-v2 `missing_operand` on each company or section conclusion | Each conclusion is kept when its own citations ground it. Completeness is the union of conclusions. |
| Cisco Item 7 ranked incidental revenue above the contribution passage | A quantity on the requested metric outranks a component figure, including one whose qualifier follows the metric. The adjacent antecedent span stays with that sentence. |
| Comparative absence and novelty wording | The same assertion check used for other findings rejects filing-wide absence that the excerpt does not state. |
| `invalid_ai_context` dropped the infrastructure comparison | The comparison remains, with the AI link unresolved until a same-year excerpt supports it. |
| Duplicate conclusions and comparisons | A correction replaces the conclusion with the same evidence. Equivalent comparisons collapse. Disagreements and distinct mechanisms remain. |
| META and NVDA tool-call exhaustion and continuation reopening AMD, AMZN, GOOGL, and MSFT | Open sources keep capture slots ahead of supplementary reads. Continuation collects only sources that still lack evidence and preserves selections the new run did not revisit. |

### Trade-offs and limitations

Retrieval can leave a supported passage unread. `semantic_match_unresolved` indicates that in-scope evidence has yet to establish support for the requirement. Publication can mark the combined answer complete when its conclusions cover the required sources and information requirements. Semantic status remains unverified until independent review.

## Hybrid retrieval in RLM

Recursive execution is unchanged. Hybrid retrieval replaces the BM25-only search dependency inside one shared `CorpusEnvironment` and feeds the same discovery, scope, recovery, and investigator tools.

### Architecture

`RetrievalConfiguration` supports lexical BM25, hybrid BM25 plus dense retrieval, and hybrid retrieval with an optional cross-encoder. Every investigator uses the same environment. `prepare_retrieval` loads the models once per execution.

Lexical mode scores the existing `BM25Retriever`. When the caller has authorized document-section pairs, each filing is scored with only its own sections. Independent document and section lists do not authorize their Cartesian product. A filter that names filing A with section 1 and filing B with section 2 does not also admit A/section 2 or B/section 1. BM25 IDF remains corpus-wide. Pagination, chunk IDs, and provenance stay on the canonical chunks. Lexical pages return every positive BM25 hit in score order, then `chunk_id`.

Hybrid mode calls `build_hybrid_retriever`. That is the shared `SentenceTransformerEmbedder`, Qdrant cosine search, BM25, and reciprocal rank fusion with `k = 60`. The embedding model is `BAAI/bge-small-en-v1.5`. Its recorded model id includes the BGE query prefix: `sentence-transformers:BAAI/bge-small-en-v1.5#prefix=fb3d45af17fb`. The default index is `data/indexes/full-v1`, beside `data/processed/full-v1`. `prepare_retrieval` reuses that index only when the Qdrant manifest matches the corpus fingerprint, embedding model, dimension, and cosine distance. A mismatch rebuilds through the same factory. There is no second embedding pipeline and no second vector database. Device and batch size are not part of the model id.

Hybrid search runs inside each authorized filing, or inside each filing in an unscoped query. Component ranks stay with each hit. In hybrid-only mode the logged fused rank is the position after the filing lists merge. When more than one filing is searched, results are interleaved by best fused score so one company or fiscal year cannot fill the page. Accession number does not decide which filing appears first. A single authorized filing keeps score order.

Natural-language queries are preserved for dense retrieval. Discovery uses the original question, the interpreted topic when it differs, discovery phrases joined as phrases, and up to three information-requirement sentences. Those queries are not reduced to keyword bags. Identical query and filter pairs are cached. Query embeddings are cached across filings. Hybrid operations count toward `max_operations` (512). Crossing that ceiling raises `RetrievalOperationLimit`. Lexical searches are counted and are not capped by that ceiling. Semantic discovery pages come out of the existing `max_scan_pages` budget, up to one third of it. Provider, token, time, and packet ceilings are unchanged.

Discovery merges candidates on canonical chunk ID. Lexical matches keep their discovery terms. Phrase-free hybrid hits stay eligible and can receive span hints. Hybrid-only mode chooses hints by token overlap, or by sentence-embedding similarity when overlap is absent and the execution embedder is available. `get_spans` and direct section reads return canonical text.

If an information requirement is still unresolved after the ordinary read, hybrid mode issues one focused semantic query per unresolved slot, against that slot's authorized locations. Attempt tracking, source obligations, capture reservations, and stopping rules stay in place. Investigator prompts in hybrid mode say that a passage can be relevant without the question's exact words and that similarity is not proof. Lexical prompts are unchanged.

### Cross-encoder ranking

The cross-encoder uses the implementation shared with PR #22. The RLM keeps
`HybridRetriever` and passes its retrieved chunks to the shared ranking function.
It retains the per-filing BM25, dense and RRF ranks and records the cross-encoder
score and position within the scored pool. RRF rank breaks score ties. Comparative
similarity and ordinary passage embeddings still use the first-stage embedder.

For a multi-filing query, the first-stage filing lists are interleaved before the
global scoring pool is selected. The pool contains at most `candidate_k` chunks
across the entire search. Delivery interleaves filings again, with each filing's
scored hits ordered by relevance. The first-stage tail remains pageable, including
filings outside the scoring pool. An early page has room for one result per filing
only when its page size permits it. Required source reads and per-filing source
obligations continue to control investigation coverage.

Discovery orders scored candidates by relevance within each section and can reserve
a place for the best strong lexical match when it would otherwise be excluded.
A one-slot shortlist can therefore select the direct lexical match. Discovery
prioritizes sections with less visible evidence and uses supplemental queries
where lexical coverage is weak. When a candidate occurs in multiple query pools,
its strongest cross-encoder result supplies its ranking metadata. Adaptive scope
uses relevance to rank proposals within its existing source allowances. Scope
comparisons use ordering on scores for the same query, since a score can be
negative and a ratio of scores is unstable. Complementary direct evidence can
still qualify a section. Recovery checks the unresolved requirement, period and
authorized locations before ranking eligible evidence. Relevance does not
establish entailment.

Where a strong direct span is unavailable, the same cross-encoder can rank up to
four windows within a selected chunk. Token overlap shortlists window centers.
Each window holds up to three contiguous canonical spans with room for adjacent
causes, amounts, units and antecedents. The 700-character limit applies when
adding context, so an individual longer canonical span can still be returned.
Focused recovery uses the unresolved requirement as the query and prefers unread
windows. When a window meets the requirement's existing lexical and structural
signals, recovery prefers it over a window chosen by relevance alone. Window reranking operates on candidate chunks only.

The execution cache uses model identity, exact query and passage text as the
scoring key. Repeated text can share scores while each result keeps its own chunk
and span IDs. Chunk scoring batches unique misses. The same cache serves passage
windows and overlapping filing filters. The existing hybrid operation, page, and
provider ceilings still apply. Deadline checks run between work units, and an
in-flight synchronous inference can run past a deadline before returning. A
loading or scoring error terminates the reranked path explicitly.

Checkpoints record the retrieval and reranking modes, embedding and index
identities, reranker model identity, candidate depth, initialization times, and
scoring totals for the active environment. Older checkpoints remain readable.
Continuation in hybrid mode compares depth, mode, index and model identities.
A checkpoint with no retrieval object can continue in lexical mode.

### Configuration

| Setting | Default | Effect |
| --- | --- | --- |
| `RetrievalConfiguration.mode` / `--retrieval` | `lexical` | `lexical` or `hybrid` for the whole execution |
| `embedding_model` / `EVIDENCEROUTE_EMBEDDING_MODEL` | `BAAI/bge-small-en-v1.5` | Shared SentenceTransformer model |
| `index_path` / `EVIDENCEROUTE_INDEX_PATH` | `data/indexes/<processed-dir name>` | Persisted Qdrant index |
| `embedder` / `EVIDENCEROUTE_EMBEDDER` | `sentence-transformer` | `hashing` is a deterministic fixture, not a quality measurement |
| `candidate_k` / `--candidate-k` / `EVIDENCEROUTE_CANDIDATE_K` | 50 | Hybrid depth per filing and maximum cross-encoder pool per search |
| `max_operations` | 512 | Hybrid retrieval operations for one execution |
| `rerank` / `--rerank` / `EVIDENCEROUTE_RERANK=1` | off | Enables cross-encoder ranking in hybrid mode |
| `reranker_model` / `EVIDENCEROUTE_RERANKER_MODEL` | `BAAI/bge-reranker-base` | Shared SentenceTransformer cross-encoder |
| `reranker_revision` / `EVIDENCEROUTE_RERANKER_REVISION` | `2cfc18c9415c912f9d8155881c133215df768a70` for BGE | Selects model weights and identifies them in checkpoints |
| `reranker_device` / `--reranker-device` / `EVIDENCEROUTE_RERANKER_DEVICE` | auto | Cross-encoder inference device |

The live question runner and child corpus demo time retrieval initialization
before research and report `research_seconds` separately. Retrieval events report first-stage wall time, total search
wall time, scores, ranks and scoring-cache counters. Execution scoring totals
include additional passage-window scoring. Run summaries use the child demo's
telemetry when the child owns the environment.

Build or reuse the canonical index with the existing factory. The first hybrid open reuses `data/indexes/full-v1` when the manifest matches and otherwise builds it:

```bash
PYTHONPATH=Code/src python - <<'PY'
from evidenceroute.retrieval import load_chunks
from evidenceroute.retrieval.dense import SentenceTransformerEmbedder
from evidenceroute.retrieval.factory import build_hybrid_retriever
chunks = load_chunks("data/processed/full-v1/chunks.parquet")
retriever = build_hybrid_retriever(chunks, SentenceTransformerEmbedder(), index_path="data/indexes/full-v1")
print(retriever.retrievers["dense"].manifest())
retriever.retrievers["dense"].close()
PY
```

### Reproduction

These commands make no Bedrock calls. `--retrieval hybrid` loads the local SentenceTransformer weights and opens the persisted Qdrant index. `compare-retrieval` ranks the catalog questions whose keys do not end in `-v2` (`q024`, `q029`, `q042`, `q045`) with the same limits and does not execute research. Pass `--gold path/to/gold_evidence.csv` only when a development gold file is actually present. Rows for other question ids are ignored. This checkout has no gold file.

```bash
export PYTHONPATH=Code/src:Code/examples
python Code/examples/run_rlm_experiment.py run q045-v2
python Code/examples/run_rlm_experiment.py run q045-v2 --retrieval hybrid
python Code/examples/run_rlm_experiment.py compare-retrieval --top-k 8
PYTHONPATH=Code/src python -m pytest Code/tests/test_rlm_hybrid_retrieval.py Code/tests/test_rlm_environment.py Code/tests/test_rlm_discovery.py -q
```

The recorded local run used `/home/ubuntu/dl-venv/bin/python` because that environment has `sentence-transformers`, `qdrant-client`, and PyTorch. System Python on this machine does not.

### Hybrid-only baseline measurements

The historical verification used the canonical 24,766-chunk corpus. No provider budget was increased and no Bedrock call was made.

- `pytest Code/tests/test_rlm*.py`: 523 passed. That run included the real SentenceTransformer and Qdrant reuse test on `data/indexes/full-v1` for Cisco fiscal 2024 Item 7, with dense, BM25, and fused ranks. A later fair-ordering change was covered by the hybrid unit tests (8 passed, live-index test deselected) and by the comparison below.
- Hybrid preflight of `q045-v2`: `provider_attempts` 0, mode `hybrid`, `reranking_mode` `none`, `index_reused` true, `index_initialization_seconds` 14.95, model `sentence-transformers:BAAI/bge-small-en-v1.5#prefix=fb3d45af17fb`. Lexical preflight of the same preset stayed on BM25 with the same zero provider attempts.
- `compare-retrieval --top-k 8`: `provider_attempts` 0. Lexical initialization 3.06 seconds. Index initialization 15.38 seconds, separate from the searches. Index identity `sentence-transformers:BAAI/bge-small-en-v1.5#prefix=fb3d45af17fb|86667380f1e341e89781cd7f92251cd3afc95b4c6d71356543e2d6a5d31caeb6|24766|cosine`, `index_reused` true. The corpus snapshot identity in the experiment catalog remains `sha256:86478c32613c870a510d70cd60966ed2635166a2bf9c64afbfa246be48a855a7`. Those two hashes measure different objects. Hybrid search used 303 operations and 1 cache hit. Each unscoped question searched every filing, about 24 seconds per question. Lexical search of the same questions took 0.06 to 0.54 seconds.
- Top-8 chunk overlap between lexical and hybrid was 1, 1, 0, and 1 for `q024`, `q029`, `q042`, and `q045`. Lexical pages concentrated on the named issuer: Apple for `q024`, AMD for `q029`, Intel for `q042`, and Cisco for `q045`. Hybrid pages took the best chunk from each of the eight highest-scoring filings. A company with several fiscal years can still occupy several slots, one per filing. One filing cannot fill the page. The shared chunk for `q024` is Apple fiscal 2024 Item 7 `3ebecef640968910ef5ed83c`, which mentions iPhone 16. Its per-filing ranks were BM25 2, dense 1, fused 1. The shared chunk for `q029` is AMD fiscal 2024 Item 7 `57aa606c8bd45c12183c644d`. The shared chunk for `q045` is Cisco fiscal 2024 Item 7 `417d9471d77c1e51edaac777`. `q042` shared no top-8 chunk. This comparison is not a recall score.
- No development gold file was in the checkout, so recall was not computed and nothing was tuned on held-out questions.
- The evidence-pipeline probe scoped the first hybrid hit, Apple fiscal 2024 Item 7, and discovered with a phrase that does not occur in the passage. Semantic candidate `3ebecef640968910ef5ed83c` still received span ids `300:492`, `493:599`, and `920:1024`. `focused_semantic_read` returned that same chunk and window. The window is the fiscal-calendar and net-sales table text. It shows that a phrase-free candidate reaches investigator delivery. It does not show that the passage answers the question. A scripted unit test does the same with a chunk whose text is only "The acquired analytics platform expanded subscription sales" and a query about supply interruptions. `get_spans` then returns that text. Hashing embeddings are used only in the Qdrant cache fixture.

### Limitations

Unscoped hybrid search fans out to every filing and then interleaves them. On a question that names one company, most of the top page is other issuers' best chunks. Scoped discovery and recovery search one authorized document-section pair at a time, which is the path investigators use. The catalog comparison does not measure that scoped path's recall.

Hybrid pagination is the fused pool, bounded by `candidate_k` inside each filing. It is not the full BM25 hit list. Semantic discovery can consume up to one third of `max_scan_pages`, so a large lexical scan can stop earlier under the same page ceiling.

Qdrant embedded mode warns above 20,000 points. This corpus has 24,766. One local client holds the index directory. Close it before another process opens `data/indexes/full-v1`.

Hashing embeddings exercise index reuse only. The local comparisons measure retrieval and evidence delivery. Answer completeness requires a separate research evaluation.

## Reliability repair after 3affbbf

### Problem and baseline

Baseline `3affbbfe70312b0fdfa2482a0464d3be94f9524b` on `feat/rlm-hybrid-retrieval`. Saved live reports under `.rlm-runs/`, including `hybrid-comparison-3affbbf-20261129-104213`, were used as diagnostic evidence. They were not treated as an implementation specification, and no company, question, or gold chunk was encoded as a special case.

Confirmed from the code, and illustrated by those reports:

- In discovery, semantic candidates were kept first, up to `max_candidates_per_section`, and lexical candidates filled only the leftover slots. Semantic rows were appended in query execution order, so a weak early hit could occupy the budget ahead of a stronger later hit and ahead of a direct lexical match.
- `bounded_evidence_window` ordered sentences by token overlap and returned the leading spans when overlap was absent. A semantic chunk could therefore be delivered as its opening text.
- Semantic discovery searched every retained query in every section. Subset queries repeated the same request. Rank signals from those queries were not merged.
- A slot could be treated as covered by a grounded quantity or by a requirement id the model attached. Topical rank could finish an investigation while an information requirement was still open. A number, by itself, was not the requested fact.
- Equivalent fiscal-year wording was not recognized, while a four-digit year matched whether it was fiscal, calendar, or only a comparative baseline. A conclusion that mixed a supported sentence with an unsupported amount or absence claim was rejected as a whole. A later wording that dropped a supported amount or cause replaced the earlier conclusion. Publication repeated a gap sentence in the statement, the uncertainty, and the qualification after the excerpts already contained the missing point.
- `possible_new_needs_review` was assigned when the later year supported an infrastructure risk and the earlier year had any source in the comparison, including relevance `other`. Cross-year pairing used a raw token overlap of three, which joins related topics. `same` and `more_specific` were kept even when the excerpts did not share a specific mechanism.

### Hypothesis

The failures are selection, coverage, and aggregation rules. They do not require another model stage, a larger budget, or a second index. One bounded policy can reserve strong lexical matches, rank complementary semantic hits by fusion, and score a phrase-free window from the embedder already loaded for that execution. Coverage should ask whether a passage answers the requirement. Publication should keep supported sentences and drop a repeated gap that the cited excerpts already answer. A comparison should stay unresolved when the excerpts do not share a mechanism or when one year is silent.

### Solution and alternatives

Candidate selection is `bound_section_candidates`. Lexical hits stay in their existing best-first order. Semantic hits are deduplicated against that list and ordered by reciprocal-rank fusion with k 60, using the best dense, BM25, and fused rank seen for the chunk across queries. When the limit is at least 2 and a ranked semantic hit is waiting, one slot stays open for it even if strong lexical hits would otherwise fill the budget. A limit of 1 keeps the strong lexical hit. Comparative scans, which have no discovery spec, still keep every lexical hit and then at most eight fusion-sorted semantic hits. The same window helper is used by discovery, adaptive scope, recovery, and search observations.

The window still returns canonical span ids. Token overlap orders a direct lexical hit and pulls an adjacent antecedent or unit. When overlap is absent and the execution embedder is available, only the sentences of that chunk are embedded, cached up to 256 sentences, and ordered by dot product with the query vector. Scores at or above 0.72 times the best positive score are kept, then the same antecedent and unit neighbors. A trailing sentence period no longer hides a bare amount from its unit. Without an embedder, or when every score is non-positive, the window falls back to the leading spans. The corpus is not re-embedded and the Qdrant index is not rebuilt.

`retrieval_queries` drops a query whose tokens are contained in an earlier query, and drops an earlier query when a later one is a strict superset. The information-requirement cap stays at three. Discovery searches the primary query once per section. A follow-up query runs only for a section whose current windows do not already cover at least half of that query's content tokens, with a minimum of two. Identical query and filter pairs still hit the existing search cache. Page and operation ceilings are unchanged, and a cache hit still counts as a page.

`covered` follows `support` on the excerpt. A requirement id is recorded only when that support holds, and it cannot prove or block coverage by itself. `topical_evidence_ready` returns false while `information_gaps` is nonempty. A question with no information slots can still stop on topical evidence. Requirement ids stored on a finding use the same support check.

Fiscal-year labels match `FY`, `fiscal`, and `fiscal year` of the same year. A fiscal label does not match a calendar-only mention, and a calendar label does not match a fiscal-only mention. A year that appears only as a comparative baseline does not satisfy a value requirement. A change requirement can still use it. A filing's fiscal year satisfies a fiscal or unspecified period, not a calendar period. `text_has_period` is the shared check for synthesis, recovery, and operand matching.

`retain_supported_sentences` keeps sentences that pass the amount and assertion checks and drops the others. A conclusion whose only sentence fails still fails, including an unsupported amount. A negation the excerpt itself states is kept. Filing-wide absence, an unsupported reporting-history claim, and a relative period that no quote expresses are still rejected. `_keep_conclusion` does not replace a conclusion with a similar one that drops a supported amount or a supported cause. `present_supported_text` drops near-duplicate sentences and a gap sentence that the cited excerpts already state, including the same gap repeated as uncertainty or qualification.

At this point in the implementation, comparison used an overlap threshold to gate cross-year mechanism decisions. The semantic decision boundary described below supersedes that behavior.

Rejected alternatives: embedding every sentence in the corpus, adding a cross-encoder, raising `max_operations` or `max_scan_pages`, and adding a mandatory model call. Those would change cost or architecture rather than the selection rule.

### Verification

Offline and scripted. No Bedrock call. No provider budget change. No live research run.

```bash
PYTHONPATH=Code/src python -m pytest -q \
  Code/tests/test_rlm_reliability_repair.py \
  Code/tests/test_rlm_natural_language.py \
  Code/tests/test_rlm_recursive.py \
  Code/tests/test_rlm_synthesis.py \
  Code/tests/test_rlm_discovery.py \
  Code/tests/test_rlm_comparison.py \
  Code/tests/test_rlm_checkpoint.py \
  Code/tests/test_rlm_hybrid_retrieval.py \
  Code/tests/test_rlm_corpus_milestone.py
```

That command passed 374 tests in 68.62 seconds, including the real SentenceTransformer and Qdrant reuse test. `Code/tests/test_rlm_reliability_repair.py` uses synthetic entities, periods, amounts, and paraphrases. It checks that a strong lexical chunk survives a full semantic list, that the best dense rank wins across queries, that a phrase-free window selects a non-leading sentence and its unit, that fiscal, calendar, and comparative years stay distinct, that a requirement id and a bare quantity do not cover a value slot, that a mixed conclusion keeps the supported sentence, that a correction cannot drop a supported cause, that a repeated contradicted gap collapses, that a different mechanism and a silent prior year are not novelty, and that discovery reserves the lexical match inside a two-candidate budget.

### Before and after

The behavior above is what the offline tests lock in. The saved hybrid reports remain the before state. This change does not include a new live run, so answer completeness, citation overlap, and the published text of any benchmark question were not remeasured. In particular, nothing here establishes that a previously missed reason sentence, unit figure, or comparison is now answered under the existing tool ceilings.

### Trade-offs and limitations

The sentence window uses the execution embedder’s dot product to rank excerpts. The sentence cache holds 256 entries per process. Requirement support is decided by the evidence-bound assessments described below.

Follow-up semantic queries are skipped only when the current windows already cover the query's content tokens. A section the primary query missed still receives the follow-up, until the page budget stops the scan. Unscoped hybrid search still fans out across filings. Cache hits still consume a discovery page. The requirement-query cap is still three. Continuation does not reopen `semantic_match_unresolved`.

A retrieval miss leaves the earlier-year mechanism unresolved. The model evaluates the cited excerpts when judging whether the disclosures concern the same risk.

Qdrant embedded mode warns above 20,000 points. This historical run used hybrid retrieval before cross-encoder integration.

## Ongoing engineering record

For each future milestone, add a short entry to this guide with the **problem and baseline**, **hypothesis**, **solution and alternatives**, **verification method**, **before-and-after results**, and **trade-offs and limitations**. Include a reproduction command and, where applicable, the model and provider, corpus scope, execution limits, commit reference, and whether verification was scripted, offline, or live. Identify which variables changed, how many trials ran, and which metrics were unavailable. Link to the relevant design decision when it already explains the architecture.

### Semantic decision boundaries

The investigator and synthesis use their existing calls to assess meaning against acknowledged filing spans. Lexical scores and, when an execution embedder is already available, dense similarity order comparison candidates. The comparison resolver uses the model’s relationship judgment and per-finding entailment to decide the outcome. High similarity can bring an unrelated passage into the packet while leaving its assessment unresolved or different. Candidate similarity and model assessments leave independent verification available through the existing verification path.

Offline fixtures exercise the boundary with synthetic excerpts and scripted assessments.

| Requirement or comparison | Evidence and assessment | Result |
| --- | --- | --- |
| FY2024 berth revenue | “Docking charges brought in $4.2 million in fiscal year 2024.” The assessment binds the excerpt and explains the equivalence. | Covered despite low lexical overlap. |
| FY2024 berth revenue | “Berth revenue was discussed. Fuel expense was $4.2 million in FY2024.” The assessment identifies an unrelated amount. | Revenue remains unresolved. A bare requirement id has the same result. |
| Vessel arrival constraints | “Too few harbor navigators limit ship arrivals” and “Pilot shortages constrain vessel calls at the coastal terminal.” Both assessments support the same mechanism. | `comparable_both_years`. |
| Vessel arrival constraints | An earlier passage describes warehouse leases constraining storage at the same coastal terminal. The later passage supports a vessel arrival constraint. | `possible_new_needs_review`. Both findings remain available and novelty remains unresolved. |

The fixtures also reject unresolved aliases, wrong periods and unsupported amounts. They exercise host decisions with scripted judgments. Live model judgment quality was outside this offline check.

## Evidence-to-answer reliability repair after 5a69e4b

The baseline is `5a69e4b` on `feat/rlm-hybrid-retrieval`. The saved reports under
`.rlm-runs/generalization-5a69e4b-20261129-232305/` use the existing hybrid pipeline and
Bedrock Sonnet 4.5. This repair uses the same collection and synthesis limits, with offline
tests and replay against the local filing chunks. It leaves the recorded provider runs unchanged.

### Confirmed causes and repairs

- **Semantic assessments.** Synthesis previously needed its own assessment to close an information
  slot even when the investigator had supplied a valid assessment for the selected finding. A
  conclusion now carries that assessment forward when it retains the assessed claim and cites the
  original finding with its exact spans. Case, whitespace, punctuation at the end of a sentence,
  and a narrow positive attribution wrapper may vary. Material rewriting requires a new assessment
  tied to the specific answer component. These remain investigator and synthesis judgments with
  `semantic_status="unverified"`. Independent verification uses the existing workflow.
- **References and validation.** Investigator and synthesis packets give requirements short
  `r1`, `r2` aliases. Synthesis also constrains the `dN` choices to the current packet in its
  tool schema. Python resolves aliases against the delivered packet before storing canonical IDs.
  An invalid assessment, including an empty or unknown evidence reference, supplies no coverage
  for its requirement. The finding or conclusion still goes through its own source, scope and
  grounding checks. A fabricated primary finding reference still fails provenance validation.
- **Scheduling.** Recovery previously selected largely by passage score and could cycle through
  the same section even with authorized alternatives. The investigator holds a read and capture
  within its existing limits when an alternative is available. Recovery prefers unresolved,
  unexplored authorized locations, then complementary locations and remaining evidence. It tries
  existing ranked candidates before falling back to an unread chunk in the alternative section.
  Required source reads retain priority where the available slots are tight.
- **Decomposition.** The interpreter distinguishes qualitative descriptions, quantitative changes,
  reported levels, numeric differences, and explanations. Compilation reconciles simple
  qualitative changes and their event context and removes a duplicate level requirement already
  implicit in a multi-period change. Explicit multipart requests and per-filing reasons survive.
  A section-specific information slot can use a matching authorized section when the underlying
  source obligation allows alternatives.
- **Grounding.** Separate parts survive a failed claim or qualification when they pass the
  grounding checks. Adjacent exact spans from the same canonical chunk can be read together to
  recover a unit or causal continuation. Two explicitly bound, compatible values can support a
  comparison even when neither individual excerpt uses comparative wording. Synthesis supplies
  the evidence-bound judgment that the values measure the requested quantity. Python validates the
  literal operands, calculates the difference with decimal arithmetic and generates its direction
  and units. Checkpoint validation recomputes the derived sentence from those bindings.
- **Publication.** Combined source bindings and supported information slots determine completeness.
  The answer shows supported components with citations and describes the remaining gaps from the
  obligation records. Exact repetitions are merged, including their citations. Gap qualifications
  that contradict the cited evidence or duplicate the structured gap are removed. Batch counters
  and validation details remain in diagnostics.

### Saved-report review and replay

The detailed operation traces preserve delivered locators, retained findings, and rejection paths
and codes. The rejected finding payloads are omitted. The rejected synthesis drafts behind the
`unsupported_amount` and `unsupported_assertion` codes in these saved reports were also unavailable.
A delivered excerpt can establish that a supported answer was possible. It cannot establish the
wording, cited spans, or correctness of the discarded draft.

| Saved report | Confirmed evidence or failure | Offline result |
| --- | --- | --- |
| q007 | Two rejected claims in Item 7. The delivered spans discuss Automotive revenue growth and operating expenses, distinct from Automotive operating income. Item 8 was authorized but unread. | No Automotive operating-income claim recovered. Filing-wide absence remains unestablished. |
| q011 | Three Item 8 reads produced no retained finding. The authorized Item 1 candidate was already in the scan shortlist. | Replaying recovery on the recorded state selected the Item 1 span stating 46,500 employees and the 50% / 20% / 30% regional breakdown. |
| q020 | The interpretation created a numerical structure-change slot and a separate transaction slot even though the transaction supplied context. | Recompiled to one qualitative slot. The saved segment conclusion covers it under replay. |
| q021 | One delivered Item 7 span explicitly attributes the operational decline to lower Comirnaty and Paxlovid revenue, including the $3.5 billion reversal. The adjacent delivered span gives the total and operational declines separately. Three claim rejections are recorded. | The evidence permits a scoped driver answer. The discarded claims cannot be diagnosed individually from the trace. |
| q024 | The investigator read Item 8 repeatedly while Item 7 was also authorized. No finding established fiscal 2024 iPhone units sold. | The saved evidence still supports abstention. |
| q029-v2 | The reports record several grounding rejections and retain the magnitude and FY2023 reason. In both cited FY2024 chunks the reason follows the selected amount sentence. The answer also claimed the FY2024 reason was missing. | Recompiled to one change and two explanation slots. Replaying the saved conclusions leaves only the FY2024 reason open. Recovery selected the exact adjoining FY2024 amount and cause spans. |
| q034 | Two findings were rejected for malformed assessment IDs, and a synthesis record was rejected for empty assessment refs. Both headcount figures were in delivered exact spans. | A reconstructed submission using those two spans passed the new year-end bindings and produced the nominal gap of about 104,233 employees from the reported counts. |
| q042 | The two issuer components already had valid synthesis assessments. | Replay remains answered. |
| q045-v2 | Both supported components were present in the published text. Retained investigator assessments covered the role and the $1.4 billion contribution, but synthesis supplied no valid coverage rows. | Replaying the saved conclusions with their original findings carries both assessments forward and yields answered. |
| Multi-batch | Two comparative assessment rows used unacknowledged finding refs. The saved comparison checkpoint contains other valid comparisons. | The saved version-6 checkpoint loads and publishes its supported comparisons from the canonical corpus. Unknown refs still cannot support a comparison assessment. |

Replay used one saved state per report, validated the retained findings against their recorded
bindings where applicable, and used exact span offsets from the local corpus for the recovery and
arithmetic checks. The q034 reconstruction supplies fresh scripted assessments. It does not recover
the rejected model prose. The standard offline suite also exercises the real cached embedding model
and existing local Qdrant index.

```sh
HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 PYTHONPATH=Code/src \
  python -m pytest Code/tests/test_rlm*.py -q
```

New provider behavior, live answer rates, citation recall and independent semantic verification
quality remain unmeasured. Alternative reads and repairs still compete for existing calls,
packet space and deadlines. Coverage remains open when the model materially rewrites a claim
without a valid assessment, or when the exact passages required for support cannot be captured.
Numeric differences currently handle two compatible literal values from different issuers or filing
years. Currency amounts, rates and explicitly labeled counts are supported. Arbitrary table
arithmetic and unit conversion still require additional evidence or a different calculation.

### Hybrid discovery checkpoint validation after 2063756

The three experiment reports under `.rlm-runs/reliability-2063756-20261130-001349/`
were written before checkpoint creation failed with
`Checkpoint discovery cache has an invalid candidate inventory.`
The validator bounded the entire shortlist by `matched_chunks`, the number of chunks
matched by the lexical scan. Hybrid discovery can add candidates without a lexical phrase
match. For example, q029-v2 retained 15 candidates in a section with 2 lexical matches.

For a checkpoint recorded in hybrid mode, the lexical match count now bounds only the
non-semantic candidates. The total shortlist is still bounded by the canonical section
inventory and the configured per-section candidate cap. The validator still checks unique
chunk IDs, canonical chunk membership, exact span IDs, and the original discovery scope
and policy. Lexical checkpoints and older checkpoints without retrieval metadata keep the
original lexical bound. Checkpoint schema and retrieval behavior are unchanged.

Offline replay reconstructed the checkpoint payloads from q029-v2, q042, and q045-v2
and successfully validated, saved, and reloaded each one against the local corpus. A
synthetic regression also discovers a phrase-free semantic candidate, saves and reloads
the checkpoint, and resumes from the cached shortlist to produce a cited answer. It
covers lexical compatibility and rejects duplicate candidates, invalid spans,
out-of-scope chunks, and an exceeded candidate cap. The replay used saved reports
and the regression used scripted decisions. Both ran without provider calls.

```sh
HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 PYTHONPATH=Code/src \
  python -m pytest Code/tests/test_rlm_checkpoint.py Code/tests/test_rlm_discovery.py \
  Code/tests/test_rlm_hybrid_retrieval.py -q
```

## Local cross-encoder measurements

The comparison loaded the cached BGE embedding model, the full-v1 Qdrant index,
and `BAAI/bge-reranker-base` on a four-vCPU AMD EPYC 7R32 host. It made zero
provider calls. The two labeled checks below use hand-inspected supporting chunks
from the local filings. Recall counts the fraction of labeled evidence groups
represented in the delivered top results. These checks are scoped retrieval
measurements with a local discovery and recovery probe.

### Reproduce

Cache both public models before running offline. Use an environment with the
dependencies in `Code/requirements.txt`. The commands use the same corpus and
index for lexical, hybrid and reranked comparisons.

```bash
python - <<'PY'
from huggingface_hub import snapshot_download

assets = ["*.json", "*.model", "*.txt", "model.safetensors"]
snapshot_download("BAAI/bge-small-en-v1.5", allow_patterns=assets)
snapshot_download("BAAI/bge-reranker-base", revision="2cfc18c9415c912f9d8155881c133215df768a70",
                  allow_patterns=assets)
PY

cat > /tmp/rlm-rerank-gold.csv <<'CSV'
question_id,relevance,evidence_group,chunk_ids
q029,supporting,FY2023 Gaming revenue and reason,b1264f20bfdf71052fa53895
q029,supporting,FY2024 Gaming revenue and reason,57aa606c8bd45c12183c644d;acc709e2dd2c5c9220c5faad
q042,supporting,NVIDIA outside foundry use,c3eb6d21b4968a58906efbc2
q042,supporting,Intel outside foundry use,0eef30bc9bb14c06d6831160;205effb198029760aa42733e;c91420b80d99be4b31256fbb
CSV

export HF_HUB_OFFLINE=1 OMP_NUM_THREADS=4 MKL_NUM_THREADS=4
python Code/examples/run_rlm_experiment.py compare-retrieval --rerank \
  --reranker-device cpu --question-id q029 --ticker AMD \
  --fiscal-year 2023 --fiscal-year 2024 --section item_7 \
  --candidate-k 16 --top-k 10 --gold /tmp/rlm-rerank-gold.csv > /tmp/rlm-q029.json
python Code/examples/run_rlm_experiment.py compare-retrieval --rerank \
  --reranker-device cpu --question-id q042 --ticker NVDA --ticker INTC \
  --fiscal-year 2024 --section item_1 --section item_1a \
  --top-k 10 --gold /tmp/rlm-rerank-gold.csv > /tmp/rlm-q042.json
PYTHONPATH=Code/src python -m pytest -q Code/tests/test_rlm*.py
```

### Ranking and latency

| Question and pool depth | Mode | Evidence-group recall@2 | Evidence-group recall@10 | Search time |
| --- | --- | ---: | ---: | ---: |
| q029, 16 | Lexical | 1/2 | 2/2 | 0.071 s |
| q029, 16 | Hybrid | 1/2 | 2/2 | 1.038 s |
| q029, 16 | Hybrid + cross-encoder | 2/2 | 2/2 | 27.149 s |
| q042, 50 | Lexical | 0/2 | 1/2 | 0.039 s |
| q042, 50 | Hybrid | 0/2 | 1/2 | 0.843 s |
| q042, 50 | Hybrid + cross-encoder, initial trial | 1/2 | 1/2 | 48.240 s |

- In q029, the 2023 results passage `b1264f20bfdf71052fa53895` moved from
  delivered rank 4 to 2. It has the revenue and the reason in consecutive
  spans. The 2023 overview `3d8f0c21add8b9d8de891059` moved from 2 to 4.
  The 2024 results passage `57aa606c8bd45c12183c644d` stayed at rank 1 and
  remained first in the FY2024 discovery shortlist. The cross-encoder scored
  the 2023 results chunk 0.319 and the 2024 results chunk 0.998. The first page
  still represented both fiscal years.
- In q042, Intel's explicit outside-foundry passage
  `0eef30bc9bb14c06d6831160` moved from delivered rank 4 to 1, with
  BM25 rank 4, dense rank 8, per-filing RRF rank 2, and cross-encoder score
  0.852. NVIDIA continued to have a position in the first two results, but
  its labeled supporting chunk `c3eb6d21b4968a58906efbc2` was 42nd in its
  filing's RRF list and outside the 50-pair interleaved pool. The first
  NVIDIA result was about workforce practices. Coverage of a filing and
  recall of responsive evidence are distinct measures.
- The q029 depth-16 reranked execution spent 13.82 s preparing hybrid
  retrieval and 3.98 s loading the cross-encoder. The measured search spent
  1.143 s in first-stage retrieval and 26.006 s scoring 16 pairs in two
  batches. The repeat returned the same results in 0.67 ms, with 16 score-cache
  hits and zero new pairs. Across the search and local evidence probe, the
  model evaluated 40 unique pairs in five batches, with 24 score-cache hits
  and 59.63 s in scoring.
- The initial q042 trial spent 8.95 s preparing hybrid retrieval, 2.78 s
  loading the cross-encoder, 0.721 s on first-stage search and 47.517 s
  scoring 50 pairs. The repeat took 1.51 ms with 50 cache hits and zero
  new pairs. An in-flight call overran the 30 s discovery deadline. The
  implementation now checks the deadline between batches of eight misses
  and retains completed scores for later use. The q029 depth-16 probe
  reached the deadline after 34.82 s, including its final in-flight batch.
  Its hybrid-only discovery and recovery took 2.48 s. CPU demand and local
  index initialization varied across these runs.

- At depth 4, q029 retained the same first four results and ranked both
  filings' supporting evidence in the first two. The cold reranked search
  took 5.20 s, including 4.45 s of scoring. The broad question probe
  completed in 23.03 s, including 16.38 s for discovery and 6.65 s for
  recovery. Its generic recovery query selected a Client segment window.
  A separate recovery probe using an explicit explanation requirement
  completed in 5.46 s with four chunk pairs scored. It returned
  `acc709e2dd2c5c9220c5faad` with the Gaming amount in span `927:1036`
  and the immediately following cause in `1037:1120`. Both excerpts
  matched the canonical section offsets byte for byte.

Use the q029 command above with `--candidate-k 4 --top-k 4` for the depth-4
comparison. To reproduce the requirement-specific read:

```bash
PYTHONPATH=Code/src python - <<'PY'
from time import perf_counter
from evidenceroute.research.rlm import CorpusEnvironment
from evidenceroute.research.rlm.coverage import SectionTarget
from evidenceroute.research.rlm.evidence_recovery import focused_semantic_read
from evidenceroute.research.rlm.obligations import InformationSlot
from evidenceroute.research.rlm.planning import InformationRequirement
from evidenceroute.research.rlm.retrieval_runtime import RetrievalConfiguration
from evidenceroute.research.rlm.tools import CorpusToolDispatcher

corpus = CorpusEnvironment(retrieval=RetrievalConfiguration(
    mode="hybrid", rerank=True, candidate_k=4, reranker_device="cpu",
))
corpus.prepare_retrieval()
chunk = corpus.get_chunk("57aa606c8bd45c12183c644d")
pair = SectionTarget(chunk.document_id, chunk.section_id)
requirement = InformationRequirement(kind="explanation", subject="Gaming segment revenue")
started = perf_counter()
read = focused_semantic_read(corpus, (InformationSlot(requirement, (pair,)),),
                             (pair,), {}, expired=lambda: perf_counter() >= started + 30)
print(perf_counter() - started, corpus.reranking_telemetry)
assert read is not None
dispatcher = CorpusToolDispatcher(corpus, max_response_bytes=4000, include_spans=True)
print(dispatcher.dispatch(read.tool, read.arguments).content)
corpus._prepared_retriever.retrievers["dense"].close()
PY
```

The offline RLM suite passed all 546 tests. The scripted tests exercise ranking through discovery, adaptive scope,
recovery and scoped investigator search. They verify reserved lexical evidence,
fair source delivery, checkpoint round-trip and resume, canonical citation
offsets, overlapping-filter and repeated-query cache reuse, scoring failure,
deadline handling between batches, and ordering with reranking disabled.

These measurements leave corpus-wide recall, live research latency, and final
answer quality unmeasured. The model sees only the bounded pool and uses a
512-token input limit. Cross-encoder scores can favor an incidental passage or
differ across query formulations. On CPU, the default 50-pair pool can consume
most of a short investigation deadline even with batched inference. Reducing
depth reduces scoring cost and also changes the first-stage retrieval pool.

## Systemic research reliability repair

Baseline `70819492144ce275b09d15b47e0b0eb5b66670c4` on `feat/recursive-corpus-research`. This entry describes the current coordinated execution path and supersedes the capture, discovery-accounting, and checkpoint guidance in earlier entries.

### Saved execution audit

Both archives are present under `.rlm-runs/`. The audit read their JSON reports and checkpoints, matched candidate and delivery IDs to the local corpus snapshot, and reconstructed the acknowledged text from saved span boundaries.

| Evidence | Reconstructed result |
| --- | --- |
| Full-corpus assignments and publication | 25 companies completed the scheduled assignment. All 50 required filing sections had partial investigator evidence coverage. Six companies produced ten findings. Six acknowledged synthesis packets selected nine findings and produced eight comparison records across six companies. The comparison records were one comparable across periods, five possible changes, and two insufficient. |
| Capture submissions | 66 of 75 were successful tool submissions of an empty list. Sixty-five followed at least one newly acknowledged span and one repeated the prior capture context without a new acknowledged span. The three rejected records comprised two `cross_year_claim` issues and one `unsupported_assertion` issue. The three issues occurred outside the 66 empties. |
| Discovery and budgets | The reported 328 discovery pages combined 219 canonical pages and 109 scoped searches. Canonical pages covered 2,092 of 3,038 chunks. Twenty sections were fully scanned and 30 were partially scanned. The run recorded 20 investigator `tool_call_limit` skips, 14 searches and six span reads. There was no child-level `budget_stop` or recorded packet-delivery error. |
| AMD ablation | Lexical delivered only the FY2024 reason to publication and remained partial. Hybrid published both reasons and the reported change and was answered. The reranked run published the same essential content but still required the FY2023 finding to prove the entire two-period change. Its old `per_source` slot was the remaining gap. |

Representative paths from candidate selection to synthesis:

- Apple’s first windows described an earlier general operational power-shortage risk and a later AI feature safety risk. Its next two reads delivered the same component-supply wording from different filings. All three captures were empty and Apple supplied no synthesis finding. The reviewed passages support general risks and counterevidence, with the requested AI infrastructure relationship unresolved.
- NVIDIA’s first windows described an earlier operational disruption and data-center exposure and a later export-control excerpt that ended mid-clause. Later reads concerned responsible-use liability and regulation. Three empty captures left no synthesis finding, despite an earlier source-local observation that could have been retained with a qualification.
- Cisco’s third capture followed its second capture with the same source and no intervening span delivery. Both were empty. The next recovery reached the later filing but still yielded no finding.
- AMD’s comparison child retained a FY2023 data-center power and water constraint from `043757f52188a8c6fb2a2857` and FY2024 accelerator demand from `e7fbf3d91de1c9c912d9ab11`. Two separate drafts failed the old cross-year claim guard. Synthesis produced possible-change and insufficient outcomes. The disclosures concern different propositions. The saved packet cannot establish novelty.

The saved traces establish the forced capture timing, submitted outcome, delivery acknowledgements, span IDs, and validation codes. They omit the provider’s raw empty submissions, rejected wording, complete host packets, reasoning, and full retrieval event history. This prevents assigning a unique semantic cause to each empty submission, checking which earlier context was actually recalled into each fresh packet, or attributing any empty capture to packet omission or budget exhaustion. Nonresponsive passages, a truncated context window, repeated wording, and a repeated capture opportunity are observable in the examples above. The source code independently confirms that packet metadata previously came after evidence and could be omitted at the byte limit.

### Execution and evidence contracts

- [Investigator](../src/evidenceroute/research/rlm/investigator.py) runs bounded investigation with scoped span reads, candidate searches, batched window assessments, and optional early capture. The final slot protects capture or a company relationship report. Exact acknowledged spans remain the source of citations. Packets identify authorized sections and active criteria before packing evidence. They recall acknowledged adjacent context, and report a packet limit when mandatory information cannot fit. Empty reasons and receipt statuses are recorded separately from schema, scope, and grounding errors.
- [Recovery and capture state](../src/evidenceroute/research/rlm/recursive.py) keep empty results unresolved. The investigator can retain only the useful observations from a batch and revisit an older passage when additional context arrives. Matching previously acknowledged context can be recalled without a redundant read. [Budget accounting](../src/evidenceroute/research/rlm/budget.py) counts evidence operations and finding submissions separately under the same combined hard ceiling. Provider attempts, deadlines, and sibling allowances still apply.
- [Planning and obligations](../src/evidenceroute/research/rlm/obligations.py) compile source-local observations, cross-source relationships, derived quantities and corpus criteria. A relationship can depend on several local observations. Each observation can be supported from its own source. An explicit comparison quoted in one source can establish a cross-period result when its cited spans support both periods. [Typed differences](../src/evidenceroute/research/rlm/synthesis.py) bind exact measurement literals and compatible units to acknowledged findings. A calculated amount is stored with its operands, separate from the quoted statement.
- [Discovery](../src/evidenceroute/research/rlm/discovery.py) tracks canonical inventory and each section’s cursor. It interleaves companies and periods and continues unfinished canonical work. Semantic questions have a separate query limit and share the scan deadline. By default that query limit uses the prior one-third allowance without subtracting it from canonical pages. Lexical, hybrid, and optional cross-encoder retrieval keep candidate depth unchanged. Exact query deduplication preserves different needs with overlapping vocabulary. Candidate rows preserve query, criterion, rank and window provenance. Candidate relevance is an ordering signal.
- [Company comparison](../src/evidenceroute/research/rlm/comparison.py) runs in the investigator subtree and reports semantic relationship outcomes with cited findings. Novelty requires later support plus either a direct history statement or criterion-specific negative assessments covering the entire relevant earlier canonical span inventory. Lexical or semantic retrieval misses establish no absence. A source-local observation can be preserved alongside an unresolved comparison. The old AI-specific comparison contract remains readable for historical checkpoints and the legacy scripted entry points.
- [Synthesis](../src/evidenceroute/research/rlm/coordination.py) takes company outcomes and groups open general requirements into packets. Its capacity follows the outstanding groups and overall provider allowance. Empty groups are recorded without spending a synthesis request. [Publication](../src/evidenceroute/research/rlm/publication.py) checks supported criteria and cited components across the combined answer. A completed assignment or visited source alone cannot settle a semantic gap.

### Checkpoint compatibility and offline replay

Version 8 stores information semantics version 3, company assessments, criterion-linked review locators, candidate query provenance and partial canonical scan cursors. Versions 1–7 remain readable against the same corpus. A continued coordinated run writes version 8 and preserves historical records. A legacy hybrid cache lacks query progress, so continuation can reuse its canonical inventory and rerun the applicable query schedule. An old relationship record remains historical. A legacy review assessment is rebound only when its exact answer component and cited evidence satisfy the normalized requirement. Incompatible or unassessed dependencies remain open.

Offline replay loaded the full-corpus v6 and all three ablation v7 checkpoints. Lexical stayed partial, hybrid stayed answered, and the reranked checkpoint changed from partial to answered with its two original canonical citations. The replay made no replacement investigator or synthesis decisions. It cannot predict how often the current model finds, captures, or compares responsive evidence. Independent semantic verification of the new company relationship records remains separate from the model-reported assessments.

The offline RLM suite passed 555 tests, including the cached local SentenceTransformer and Qdrant index test. Run it from the repository root.

```bash
PYTHONPATH=Code/src HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 \
  python -m pytest -q Code/tests/test_rlm*.py
```

### Bounded live gate for the repository owner

The follow-up below records the failed gate and the current validation order.

## Targeted repair after the failed bounded live gate

### Saved results

Artifacts are in `.rlm-runs/reliability-repair-20261130-044145/`. The audit used the implementation patch, baseline and configuration, report and run summary, AMD checkpoint, decision diagnostics, and both terminal logs. The comparative terminal log is empty. Its JSON report records the failure.

| Experiment | Observed result |
| --- | --- |
| AMD `q029-v2`, hybrid with cross-encoder | **Failed.** Seven provider attempts, 29,640 reported tokens and 45.52 seconds of research. The response was partial and cited only a FY2023 passage describing the FY2022-to-FY2023 Gaming revenue decline and its reported reason. The harness exited 1. |
| Three-company period comparison | **Failed before planning.** Two provider attempts, 8,840 reported tokens and 8.46 seconds. Interpretation returned `operands_not_allowed`, then `correction_changed_scope`, both at `requirements.required_operands`. No corpus operations ran. |

### Confirmed causes and targeted changes

- The AMD interpreter inferred two eligible sections per filing and produced a derived change and a source-local reason. Planning put both FY2023 locations first. Discovery scanned all 146 chunks in the four locations, but early scheduling and final admission sliced the location list in order. The investigator was authorized for FY2023 Items 1 and 7 only. [Corpus admission](../src/evidenceroute/research/rlm/corpus_research.py)
- The AMD ledger treated inferred comparison sections as four required sources and expanded the two criteria into nine slots. The corrected compiler uses filing-level obligations for inferred alternatives and makes one explanation and one value dependency per relevant filing. Explicit section criteria stay independent. Candidate-backed ordering at admission preserves distinct filings and dependencies before redundant locations. A genuinely unassigned dependency produces `scope_not_admitted` and appears in the answer. [Obligations](../src/evidenceroute/research/rlm/obligations.py) · [Publication](../src/evidenceroute/research/rlm/publication.py)
- The comparative schema and host allow `required_operands` only in `generic_synthesis`. Correction extracted those operands even from a mode that forbids them. The retry was then rejected for removing them. Preservation now uses the same mode restriction. The prompt and correction instructions explain where to preserve company, period, and section scope. The artifact omits raw provider replies. The offline Converse fixture reconstructs the recorded error path with synthetic inputs. [Interpretation](../src/evidenceroute/research/rlm/interpretation.py)
- AMD spent two of eight charged corpus operations on exact span repeats. Both returned acknowledgment receipts without new evidence. The next recovery read delivered FY2023 company-wide revenue. Both later searches ranked the dedicated FY2023 segment passage `b1264f20bfdf71052fa53895` first. Candidate IDs reached the investigator, but the trace shows no subsequent evidence read before capture. The capture retained one finding and rejected one claim as `unsupported_assertion`. The rejected wording and exact rationale are unavailable. Confirmed no-op span requests now reuse acknowledged evidence without spending a corpus operation or local tool slot. Explicit requests for a previously unseen adjacent span still consume an operation. Primer and recovery prefer windows that cover more unresolved requirements. A retained finding can leave capture unsettled. [Investigator](../src/evidenceroute/research/rlm/investigator.py) · [Recovery](../src/evidenceroute/research/rlm/evidence_recovery.py)
- Derived comparisons continue to require exact compatible typed operands. The host checks which requested period each literal supports and excludes company-wide amounts from a derived segment measurement when the cited amount lacks the requested segment context. Finding acceptance and requirement satisfaction remain separate. [Synthesis](../src/evidenceroute/research/rlm/synthesis.py) · [Requirement bindings](../src/evidenceroute/research/rlm/obligations.py)

### Offline evidence and compatibility

Replaying selection over the saved AMD candidate inventory with the original two-partition allowance selected Item 7 from each filing. The deterministic primer selected FY2023 chunk `b1264f20bfdf71052fa53895` and FY2024 chunk `acc709e2dd2c5c9220c5faad`. Their windows contain the $6.2 billion and $2.6 billion levels and their adjacent reported reasons. This replay exercises host selection and reading from the saved inventory. No new model decision was made.

Scripted Converse tests exercise the natural-language entry point through interpretation, scheduling, authorization, capture, and publication. The numeric case uses a synthetic storage segment, two eligible sections per filing, and the two-partition cap. It produces an answered comparison with a typed $9 million change, two cited sources, and three charged corpus operations despite a batch of two duplicate reads. A one-partition variant surfaces the unadmitted dependency and leaves capture unsettled despite an accepted finding. Other regressions cover independently requested sections, adjacent-context expansion, incompatible aggregate or wrong-period operands, and corrected comparison interpretation through actual investigation. Corrections that change a requested company, fiscal year, or explicit section remain rejected.

The container schema stays at checkpoint v8. New coordinated records use `information_version: 4`. Validation replays older source and information semantics according to each saved record. The live AMD v8/version 3 checkpoint still loads and publishes its historical partial result. The earlier full-corpus v6 and all three ablation v7 checkpoints also load. The older reranked ablation still replays as answered under its existing migration. New v8/version 4 complete and incomplete cases round-trip in the regression suite. Live quality, resource savings, and how often the model chooses the correct candidates remain to be measured.

The complete offline RLM suite passed 564 tests with three dependency warnings. `git diff --check` passed.

### Owner validation, AMD first

Execute only this AMD command for the next paid experiment. It uses the archived `q029-v2` profile with its two-partition allowance, 14 provider attempts including interpretation, and the same retrieval depth.

```bash
cd /home/ubuntu/EvidenceRoute
source /home/ubuntu/dl-venv/bin/activate
export PYTHONPATH=Code/src
export AWS_REGION=us-east-1
export BEDROCK_MODEL_ID=us.anthropic.claude-sonnet-4-5-20250929-v1:0
export CLAUDE_MAX_OUTPUT_TOKENS=1024 CLAUDE_TIMEOUT_SECONDS=20 CLAUDE_MAX_RETRIES=0
export EVIDENCEROUTE_RETRIEVAL_MODE=hybrid EVIDENCEROUTE_RERANK=1
export EVIDENCEROUTE_INDEX_PATH=/home/ubuntu/EvidenceRoute/data/indexes/full-v1
export EVIDENCEROUTE_CANDIDATE_K=50
validation_dir="$(mktemp -d /tmp/evidenceroute-rlm-followup.XXXXXX)"

timeout 230s python Code/examples/run_rlm_experiment.py run q029-v2 \
  --live --retrieval hybrid --rerank --candidate-k 50 \
  --output-dir "$validation_dir/amd-reranked"
printf '%s\n' "$validation_dir"
```

AMD passes when the saved batch and investigator scope contain FY2023 Item 7 and FY2024 Item 7 in exactly two assignments, the answer disposition is `answered`, and the canonical citations support both levels, the FY2023-to-FY2024 change, and the reason given in each report. The published operands must refer to Gaming segment revenue and their requested periods. Check that exact repeats carry reuse receipts without being charged and that all configured ceilings hold.

### Three-company gate after AMD passes

Execute this separate command only after reviewing the AMD report against the criteria above. Reuse the AMD shell environment and `validation_dir`. This command uses the unchanged comparative allowance from the failed experiment. Together the two commands have a ceiling of 38 provider attempts including interpretation.

```bash
compare_limits=".rlm-runs/reliability-repair-20261130-044145/compare-limits.json"
timeout 270s python Code/examples/demo_rlm_question.py --live --trace \
  --profile full-corpus-quality --limits-file "$compare_limits" \
  "Which of Apple, AMD, and NVIDIA introduced a new AI-related infrastructure risk in FY2024 that was absent in FY2023? Review Item 1A of both annual filings for each company." \
  > "$validation_dir/comparative-reranked.json"
```

The comparative gate requires a ready interpretation, actual investigation in both periods for each company, and a supported relationship or explicit unresolved outcome for each company. Require at least three distinct supported observations including earlier evidence or counterevidence, at most half of captures empty with recorded reasons, and zero unsupported novelty claims, invalid citations, or budget overruns. Review each published relationship against its cited spans. This follow-up used offline validation only. The full-corpus gate remains pending.

## Evidence-first coordinated investigation

This entry continues the reliability repair above. It replaces the model-driven child lifecycle described in that entry. Historical checkpoint and live-run notes stay as recorded.

The full-corpus artifact `.rlm-runs/full-corpus-repaired-20261130-051844/` investigated 25 companies, admitted 50 filing sections, and scanned 3,038 canonical chunks. It also spent 171 provider attempts and about 798,827 reported tokens, kept 4 findings from 25 captures (21 empty), published no validated comparison, and never attempted final synthesis. A Microsoft FY2024 claim cited FY2023 evidence, and nonresponsive Pfizer observations were published. Hybrid retrieval and reranking were working: known Amazon and Alphabet passages were ranked and then not delivered to the investigators. The failure was the investigation lifecycle, not the index.

### Architecture

Python resolves the required companies, filings, and periods, then delivers canonical passage text. The model analyzes that text. The coordinated child no longer chooses routine reads, window assessments, or relationship reports as separate provider turns.

1. Planning compiles source-local observations, cross-source relationships, derived quantities, and their dependencies. Requirement-aware admission still assigns every required company, filing, and period before redundant sections.
2. Existing scoped hybrid retrieval and the BAAI/bge-reranker-base rankings stay in discovery. BM25, BAAI/bge-small-en-v1.5, the local Qdrant index, and reciprocal rank fusion are unchanged. The corpus and vector index are not rebuilt.
3. `evidence_actions` round-robins `get_spans` across assigned sections. Ranked matching spans and one adjacent span come first. The rest of that retrieved chunk follows, so an oversized passage splits across later packets instead of being dropped. Windows contain at most four spans. An empty discovery result queues one `read_chunks` page and stays unresolved. It is not evidence of absence.
4. Each child provider turn receives the original passage text, immutable span identifiers, filing metadata, and the unresolved requirement aliases. The only offered tool is `submit_findings`. One response may contain multiple source-local findings and optional window assessments (`nonresponsive`, `missing_context`, or `unresolved`).
5. Packets that exceed `RootLimits.max_response_bytes`, after the provider's output reservation, keep the overflow for the next iteration. Bedrock packet sizing uses the configured output cap. It does not read a Claude-only `max_tokens` field.
6. The host aggregates accepted findings on the shared ledger. A rejected amount or assertion is queued for one repair. If those spans were already delivered, the next packet recalls them without another read.
7. When a submission says `needs_evidence` and tool slots remain, recovery uses the existing scoped retrieval path. If ranked candidates miss the requirement, the host scores the first unread page of that section by requirement rank and reads the best chunk. A sufficient empty submission does not invent a recovery.
8. The root `synthesize_research` call performs relationship analysis and final synthesis, including a year-over-year question whose children were only expected to supply local findings. A relationship-only packet carries no finding identifiers and is recorded as not acknowledged, which checkpoint validation already allows from information version 3 upward.
9. `no_qualifying_evidence` is accepted only when the model assessed the delivered windows as nonresponsive and those assessments cover every canonical span of every required location. The reviewed locators are stored on the child trace. Any other relationship status is rejected if it carries review proof. A search miss or a finished lexical scan cannot establish novelty or historical absence.
10. Publication checks stated fiscal years against the quote and the filing year. `FY2024` and `CY2024` count as stated years. A claim that merely repeats its quote is allowed. Unresolved requirements stay in the answer.

### Removed child stages

On the coordinated path, separate `get_spans`, `assess_evidence`, `report_relationships`, and `yield_research` turns are gone. The host performs the reads. Window assessments travel inside `submit_findings`. Company relationships are returned by root synthesis. The older AI-specific comparison schema remains readable for historical checkpoints and legacy scripted entry points that still call the previous controller directly.

### Retrieval integration

Discovery still owns query provenance, candidate rank, and section cursors. The investigator consumes that ranking. It does not issue its own semantic search during ordinary extraction. Targeted recovery can call the existing hybrid search when a requirement remains open after capture. Requirement-ranked unread recovery is a fallback for the first page of a section (`MAX_CHUNK_ROWS`, 10 chunks), not a full-section scan.

### Checkpoint compatibility

New coordinated records remain checkpoint version 8 and use `information_version` 4. Versions 1 through 7 still load against the same corpus. A relationship-only synthesis packet has an empty finding list and `acknowledged: false`. Reviewed nonresponsive spans on a child must be a subset of the spans that child was actually shown.

### Offline regression

`Code/tests/test_rlm_evidence_first.py` uses unrelated port and dock filings. It checks multi-company extraction, recursive subdivision that still covers both periods, root synthesis without a child relationship turn, rejection of an unsupported novelty status, rejection of a fiscal year the quote and the filing do not support, and resource exhaustion that stays unanswered with an explicit gap.

The broader suite keeps the AMD quantitative cross-period case, both-period numeric admission, claim repair against an already delivered span, empty nonresponsive capture, a museum novelty review with no findings, and historical checkpoint round-trips. One milestone expectation changed with the contract: a single-filing claim that names both FY2023 and FY2024 is now `unsupported_assertion`. It was `cross_year_claim` only on the old compact path that had no ledger. The finding is still rejected, and the two in-scope findings are still kept.

From the repository root, after `source /home/ubuntu/dl-venv/bin/activate`:

```bash
export PYTHONPATH=Code/src:Code/examples
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
python -m pytest -q Code/tests/test_rlm*.py
git diff --check
```

That command passed **570 tests** with three dependency warnings. `git diff --check` passed. The previous reliability-repair baseline was 564. No Bedrock request was made.

### Remaining limitations

- There is still no wired adaptive application entrypoint. `schemas.py` names the `rag`, `agentic_rag`, and `rlm` strategies, and the RLM question and router baselines exist, but nothing in the application selects a strategy and runs it for an end user. That integration is outstanding. This repair does not add a frontend or a router.
- Live answer quality is unmeasured. The commands below are for the repository owner. Do not treat the offline suite as a substitute.
- A model that does not assess delivered windows cannot settle `no_qualifying_evidence`. Partial window coverage stays unresolved.
- Unread requirement recovery inspects only the first chunk page of a section.
- A child that reports `needs_evidence` can spend one more corpus read after an otherwise successful extraction.
- Complete canonical scanning still does not establish complete semantic coverage.

### Owner-operated live validation

Do not run these in an unattended or offline session. They call Amazon Bedrock. Run AMD first. Start the bounded development questions only after that report meets the criteria already stated above. Keep the three-company comparative command until AMD and these smaller questions pass.

Shared environment:

```bash
cd /home/ubuntu/EvidenceRoute
source /home/ubuntu/dl-venv/bin/activate
export PYTHONPATH=Code/src
export AWS_REGION=us-east-1
export BEDROCK_MODEL_ID=us.anthropic.claude-sonnet-4-5-20250929-v1:0
export CLAUDE_MAX_OUTPUT_TOKENS=1024 CLAUDE_TIMEOUT_SECONDS=20 CLAUDE_MAX_RETRIES=0
export EVIDENCEROUTE_RETRIEVAL_MODE=hybrid EVIDENCEROUTE_RERANK=1
export EVIDENCEROUTE_INDEX_PATH=/home/ubuntu/EvidenceRoute/data/indexes/full-v1
export EVIDENCEROUTE_CANDIDATE_K=50
validation_dir="$(mktemp -d /tmp/evidenceroute-rlm-evidence-first.XXXXXX)"
```

AMD quantitative cross-period gate, unchanged from the reliability repair. Ceiling: 14 provider attempts including interpretation, two partitions, 150 seconds.

```bash
timeout 230s python Code/examples/run_rlm_experiment.py run q029-v2 \
  --live --retrieval hybrid --rerank --candidate-k 50 \
  --output-dir "$validation_dir/amd-reranked"
```

Pass when FY2023 Item 7 and FY2024 Item 7 are the two assignments, disposition is `answered`, and the citations support both Gaming revenue levels, the change, and each year's stated reason.

Bounded development limits. One company uses one delegation and two partitions. Two companies use two delegations and four partitions. Write the file once and edit only `max_delegations` and `max_partitions` between the one-company and two-company commands.

```bash
cat > "$validation_dir/dev-limits.json" <<'EOF'
{
  "max_batches": 1,
  "max_provider_attempts": 10,
  "max_reported_tokens": 50000,
  "max_corpus_attempts": 8,
  "max_delegations": 1,
  "max_partitions": 2,
  "deadline_seconds": 120,
  "max_scan_chunks": 240,
  "max_scan_pages": 30,
  "max_semantic_queries": 8,
  "scan_deadline_seconds": 30
}
EOF
```

Extraction, one filing. Expect source-local findings whose quotes contain the stated risks, with FY2024 Item 1A citations only.

```bash
timeout 150s python Code/examples/demo_rlm_question.py --live --trace \
  --profile full-corpus-quality --limits-file "$validation_dir/dev-limits.json" \
  "What infrastructure supply risks does Amazon disclose in its FY2024 Form 10-K Item 1A?" \
  > "$validation_dir/amazon-extraction.json"
```

Qualitative cross-period comparison, one company and both filings. Set `max_partitions` to 2. Expect a relationship or an explicit unresolved dependency, and citations from both FY2023 and FY2024. A FY2024 claim that cites only the FY2023 filing must be absent.

```bash
timeout 150s python Code/examples/demo_rlm_question.py --live --trace \
  --profile full-corpus-quality --limits-file "$validation_dir/dev-limits.json" \
  "How did Alphabet describe its infrastructure supply dependencies in FY2024 compared with FY2023? Use Item 1A of both annual filings." \
  > "$validation_dir/alphabet-qualitative.json"
```

Two-company synthesis. Set `max_delegations` to 2 and `max_partitions` to 4, and raise `max_provider_attempts` to 14 and `deadline_seconds` to 180. Expect findings or an explicit gap for each company, then a root synthesis. Do not accept an answer that omits one company without saying so.

```bash
timeout 210s python Code/examples/demo_rlm_question.py --live --trace \
  --profile full-corpus-quality --limits-file "$validation_dir/dev-limits.json" \
  "Compare the infrastructure supply risks disclosed by Amazon and Alphabet in FY2024 Item 1A." \
  > "$validation_dir/amazon-alphabet-synthesis.json"
```

Novelty. Use the same two-company ceilings and four partitions, because each company has two filings. A confirmed novelty needs a later analyzed finding plus either a direct history statement or a complete nonresponsive review of the earlier filing. Anything short of that must remain unresolved. Reject a novelty claim that cites only the later filing.

```bash
timeout 210s python Code/examples/demo_rlm_question.py --live --trace \
  --profile full-corpus-quality --limits-file "$validation_dir/dev-limits.json" \
  "Did Amazon disclose a semiconductor supply risk in FY2024 Item 1A that its FY2023 Item 1A did not state?" \
  > "$validation_dir/amazon-novelty.json"
```

For each saved report, check `answer_disposition`, cited chunk identifiers against the canonical corpus, provider and corpus ceilings, and that unresolved requirements are printed rather than filled in. The three-company command in the previous section remains the later gate. The full-corpus gate remains pending.

## AMD evidence-scheduling failure

Artifacts are in `.rlm-runs/evidence-first-20261130-064751/`. The q029-v2 hybrid reranked run admitted both Item 7 sections, scanned 146 of 146 canonical chunks, ran 20 hybrid searches, and scored 957 cross-encoder pairs. Research used 5 provider attempts, 21,341 reported tokens, and 41.87 seconds. The child then spent all 8 local operations on six reads of two chunks and two submissions. The answer was partial and cited only FY2024 chunk `57aa606c8bd45c12183c644d`. Five findings were retained and two records were rejected. The raw rejected wording was not saved.

`evidence_actions` queued every remaining span of a chunk before the next candidate in that filing. Round-robin across the two filings did not reach a lower-ranked chunk. FY2023 chunk `b1264f20bfdf71052fa53895` was discovered, ranked first for one focused query, second for the explanation query, and third in the combined inventory, and was never delivered. The published answer repeated the same FY2024 revenue sentences. Two retained findings were company-wide revenue that the investigator had marked `does_not_support`. The derived change stayed `semantic_match_unresolved` because the conclusions restated the numbers without a typed difference, and the FY2023 segment measurement was not in the packet. The grounding rule was not loosened: a sentence that places 2023 next to both amounts cannot supply two period-local operands, and a segment amount still has to come from a clause about that segment.

### Correction

The host now rotates through requirement-specific query ranks. Each candidate contributes one window: its matching spans for the requirement that selected it, plus the following adjacent span, at most four spans. A chunk that already fits in that window is delivered whole, so short passages keep their neighbors. Leftover spans of a long chunk are not queued. They are read only after a `missing_context` assessment, a claim repair, or targeted recovery. The initial queue leaves two local operations for a submission and a recovery read whenever the allowance is larger than the number of assigned sections. A finding marked `does_not_support` for a requirement is not treated as validated for that requirement and sorts after findings that can support it. Two conclusions that cite the same findings, state the same quantities, and restate one another are kept once.

### Replay under the unchanged eight-operation allowance

The replay uses the saved Item 7 candidate inventory and the local corpus. It does not call Bedrock. Six breadth reads are queued. The other two operations stay available for submission and recovery. These are the original passages in that order:

1. FY2023 `3d8f0c21add8b9d8de891059`, the first explanation hit, which also states the company total: "Against the backdrop of a mixed demand environment, net revenue for 2023 was $22.7 billion, a decrease of 4% compared to 2022 net revenue of $23.6 billion." "The decrease in net revenue was primarily due to a 25% decrease in Client segment revenue primarily due to lower processor sales and a 9% decrease in Gaming segment revenue primarily due to lower semi-custom product sales." "This decrease was partially offset by a 17% increase in Embedded segment revenue primarily due to the inclusion of embedded product revenue from Xilinx, Inc."
2. FY2024 `57aa606c8bd45c12183c644d`: "Client segment net revenue of $7.1 billion in 2024 increased by 52% compared to $4.7 billion in 2023, primarily due to higher sales of our AMD Ryzen™ mobile and desktop processors." "The increase in annual net revenue was partially offset by a decrease in net revenue in our Gaming and Embedded segments." "Gaming net revenue of $2.6 billion decreased by 58% compared to $6.2 billion in 2023." "The decrease in net revenue was primarily due to lower semi-custom product revenue."
3. FY2023 `b1264f20bfdf71052fa53895`: "Gaming" "Gaming net revenue of $6.2 billion in 2023 decreased by 9%, compared to net revenue of $6.8 billion in 2022." "The decrease in net revenue was primarily due to lower semi-custom product revenue." "Gaming operating income was $971 million in 2023, compared to operating income of $953 million in 2022."
4. FY2024 `acc709e2dd2c5c9220c5faad`: "Gaming" "Gaming net revenue of $2.6 billion in 2024 decreased by 58%, compared to net revenue of $6.2 billion in 2023." "The decrease in net revenue was primarily due to lower semi-custom product revenue." "Gaming operating income was $290 million in 2024, compared to operating income of $971 million in 2023."
5. FY2023 `65fbb95f352b1c2398953b7c`, the next change-query hit: other income, the 2023 and 2022 tax benefit, and the heading "Global Minimum Tax".
6. FY2024 `96b4b72963b530344b1b9b6b`, the next unused explanation hit: a fragment ending "lower semi-custom product revenue.", Embedded revenue of $3.6 billion, Data Center accelerator demand, and the Gaming segment's Sony partnership.

Reads 2, 3, and 4 are the segment passages from both annual reports, including each year's stated reason. Read 4 names both 2024 and 2023 beside the segment amounts, which is the shape a typed difference can bind. Reads 5 and 6 are the next ranked candidates, not leftover sentences from the first chunks.

The offline suite passed **573 tests** with the same three dependency warnings. `git diff --check` passed. No Bedrock request was made for this correction. The next paid check is the same AMD command in the previous section. Do not run the three-company comparison until that report cites both Item 7 filings for the segment amounts and the stated reasons.

## Production-path repair (requirement semantics and passage delivery)

The breadth run `evidence-breadth-20261130-070938` still returned a partial FY2024-only answer. The earlier replay above queued the right Item 7 sentences when it walked the saved inventory in retrieval order. Live scheduling did not. A broad-topic query for the same chunk stored a different window, and global deduplication by chunk id delivered that window instead of the requirement window. The interpreter also kept the derived 2023-to-2024 change and a source-local explanation for 2024 only, so the FY2023 explanation was never a slot.

The host now normalizes explicit question structure before discovery and again when information slots are compiled at version 5. A fact requested from each filing becomes one source-local requirement per named filing year. A fact restricted to one named report is not copied onto other years. Alternative sections stay one obligation with shared locations. Generated value dependencies remain dependencies of a derived change. They do not replace a source-local explanation.

Retrieval queries are built from that normalized plan. Sections whose filing year cannot satisfy a source-local period are not searched for that query, and queries take turns so the first requirement cannot spend the semantic allowance alone. Cross-encoder scores are still used only to order hits inside one query.

Passage scheduling keeps distinct non-overlapping windows from the same chunk. A broad-topic window does not replace a requirement window. When the recorded spans are only a prefix of a long chunk, the host selects the short passage window inside that already retrieved chunk that the requirement rank marks as responsive. Omitted observations are not marked capture-seen. A submission is refused when the local tool ceiling is already spent or the packet has no new evidence and no rejected claim to repair. Unread recovery scores passage windows from the current page cursor and advances one page at a time.

An explanation slot at version 5 is supported only when the cited text states the requested causal relationship. A supports label, a shared topic, or a gross-margin sentence that mentions the segment is not enough. A directly reported change can answer a derived change slot without a second host-calculated difference. An invalid difference is recorded as `invalid_difference` and does not erase the cited observations. Company-split synthesis adds one cross-company aggregation packet when the question needs a cross-source or corpus conclusion. A root with a missing original dependency can spend at most two leftover corpus operations on one focused recovery, and only when that recovery was reserved from the existing overall allowance. Confirmed novelty requires the cited history to be about the same criterion, and an earlier finding that already states that criterion blocks novelty. Publication at version 5 does not use a supports label on a different requirement to fill another company's gap.

Set `EVIDENCEROUTE_RLM_TRACE=1` to append a local JSONL trace under `.rlm-traces/` (or `EVIDENCEROUTE_RLM_TRACE_DIR`). The trace is off by default, gitignored, and omits credentials, headers, and hidden provider reasoning. It records normalized requirements, the retrieval schedule, evidence packets, provider stop reason, output allowance and usage, accepted or rejected structured output, recovery decisions, validation results, synthesis packets and conclusions, rejected claims, publication, and checkpoint generation. Every event carries the invocation or run it belongs to. Malformed provider output is not stored as structured findings.

These offline checks do not establish that a live model will answer correctly. They establish that the deterministic path can preserve the requested parts, deliver the responsive sentences, reject nonresponsive findings, and publish only claims tied to those parts. Routed end-to-end product demonstration is still open: `RouterResult.scope` does not select `rag`, `agentic_rag`, or `rlm`, and no application entrypoint runs that choice through `ResearchResponse`.

## Live truncation, recovery selection, and checkpoint accounting

The next live run is `.rlm-runs/comprehensive-repair-20261130-081801/`. It used the unchanged `q029-v2` limits. The process exited 2 after 27.92 seconds. Overall usage was 3 provider attempts, 12,135 reported tokens, and 6 corpus operations. The answer disposition was `insufficient_evidence`, with no retained findings and no published citations. The terminal error was `Checkpoint batch usage differs from run usage.` No checkpoint file was written.

The trace has four events: `retrieval_schedule`, two `evidence_packet` events, and `publication`. Interpretation kept both source-local explanations and compiled the five logical slots. The first serialized packet already contained the responsive Item 7 sentences:

- FY2023 `b1264f20bfdf71052fa53895` `1062:1170`: Gaming net revenue of $6.2 billion in 2023 decreased by 9%, compared to net revenue of $6.8 billion in 2022.
- FY2023 `b1264f20bfdf71052fa53895` `1171:1254`: The decrease in net revenue was primarily due to lower semi-custom product revenue.
- FY2024 `acc709e2dd2c5c9220c5faad` `927:1036`: Gaming net revenue of $2.6 billion in 2024 decreased by 58%, compared to net revenue of $6.2 billion in 2023.
- FY2024 `acc709e2dd2c5c9220c5faad` `1037:1120`: The decrease in net revenue was primarily due to lower semi-custom product revenue.

The same packet also contained the FY2024 wording on `57aa606c8bd45c12183c644d` (`882:967` and `968:1051`). That delivery behavior is unchanged.

The first investigator reply stopped at `max_tokens` with `output_cap` 1024, `output_tokens` 1024, and `input_tokens` 3858. The adapter recorded `truncated_response`. The investigator then stored `model_error` and did not retry. Decode rejects the partial tool call before the assistant turn is stored, so the incomplete JSON was not accepted as findings and the evidence was not marked semantically reviewed. The four admitted sections were scanned completely: 51, 27, 43, and 25 chunks, 146 in total. The scan records 20 semantic queries and rerank scores on the retained candidates. It does not store a separate cross-encoder pair total.

Root recovery then ran because the slots still had no findings. `_reinvestigate_slot` started at `slot.locations[0]` and, after the filing-year filter, read FY2023 Item 1 `768c5de83a66f83c2dbbd296`. That packet is customer concentration. It does not contain the revenue figures or the stated reason. The recovery trace was discarded, so `synthesis_diagnostics` is empty.

Research usage was 2 provider attempts, 7,703 reported tokens, 6 corpus operations, and 0 finding submissions. Collection was 1 attempt, 4,882 tokens, 4 corpus operations, and 0 submissions. Synthesis was 1 attempt, 2,821 tokens, 2 corpus operations, and 1 submission. Provider, token, and corpus totals already added up. `finding_submission_attempts` on the research total omitted the synthesis submission, so checkpoint validation rejected the run. The validator was right.

### Corrections

A truncated investigator reply stays `truncated_response`. It is not rewritten as `model_error`. The partial tool call is not validated and is not retained. Provider acknowledgement of the packet is recorded separately from completed analysis and from accepted findings. `prepare_request_replay` is not used for this case: the assistant turn was never stored, and arming a replay would reject the smaller host packet as `invalid_truncation_recovery`. The next request is a fresh user turn. If the failed batch had more than one window, the next request is half that batch, and the reduced limit sticks so the same packet is not sent again. A single window that still truncates is retried once with the window-assessment array removed and at most two findings. A second truncation of that window is recorded and not retried. Already read spans are not read again for that retry. Cached responsive text is replayed on root recovery without another corpus read.

The output cap stays 1024. Two windows are the initial batch under that cap because the live failure was a four-window reply that filled the allowance. A larger capture-phase cap is not applied. Finalization already has its own 2,048-token allowance, and raising the investigator cap would increase every attempt's reserved output against the same 85,000-token ceiling. The q029-v2 limits are unchanged.

Root recovery scores admitted sections by requirement rank of text that was already delivered, then text that was only retrieved. A previously delivered responsive passage outranks an unread alternative such as Item 1. The recovery child is a real descendant of the collection child, so its findings, spans, and usage can be checkpointed. Its steps are included in `synthesis_diagnostics`. Research `finding_submission_attempts` now adds the synthesis count to the batch counts. The same addition was already done for provider attempts, tokens, and corpus operations. Checkpoint validation is unchanged. Group access records are refreshed after the recovery child is added so the checkpoint matches the coverage it stores. An incomplete run is still saved when the recorded state is valid. A successful answer is not required.

### Offline replay

`Code/tests/test_rlm_truncation_recovery.py` drives `BedrockRootClient` with a fake Converse transport. The first analysis response has `stopReason` `max_tokens` and `outputTokens` 1024. A later response is a normal tool call whose claims are copied from the packet. The suite checks both filing windows, the truncated classification, the absence of an immediate `model_error`, a smaller follow-up request, findings from both years, synthesis, citations, one charge per transport request, the local eight-operation ceiling, the provider, token, corpus, and deadline ceilings, and a checkpoint that reloads. A second fixture keeps Item 1 in the plan and truncates every collection reply; recovery then requests the delivered Item 7 passage rather than the customer-concentration passage, and the checkpoint's finding-submission total equals the batch total plus the synthesis total. An exhausted transport produces `insufficient_evidence` or another non-answered disposition, `execution_status` `incomplete`, and a reloadable checkpoint. A separate two-company harbor-fee fixture truncates once and then retains both companies' sentences. The version-5 requirement, evidence-selection, and grounding tests remain in place.

The complete offline RLM suite, including the Claude and Bedrock adapter tests, passed 588 tests, with 0 failed and 0 skipped. Three warnings were reported: the pytest `CallSpec2` rename notice, and two Qdrant local-mode notices while the hybrid index test opened the existing full-v1 collection. `git diff --check` passed. No Bedrock request was made for this repair.

### Budget reconciliation

For a run that reaches synthesis, each of `provider_attempts`, `reported_tokens`, `corpus_attempts`, and `finding_submission_attempts` on the research result equals the sum of the batch counters plus `synthesis_usage`. On the live run that is 1 + 1 = 2 attempts, 4,882 + 2,821 = 7,703 tokens, 4 + 2 = 6 corpus operations, and 0 + 1 = 1 finding submission. The previous research total of 0 submissions is the value that failed validation.

### Owner validation

Do not run this until the offline suite above has been reviewed. It is the same AMD command, with the trace enabled. It does not change the q029-v2 ceilings.

```bash
cd /home/ubuntu/EvidenceRoute
source /home/ubuntu/dl-venv/bin/activate
export PYTHONPATH=Code/src
export AWS_REGION=us-east-1
export BEDROCK_MODEL_ID=us.anthropic.claude-sonnet-4-5-20250929-v1:0
export CLAUDE_MAX_OUTPUT_TOKENS=1024 CLAUDE_TIMEOUT_SECONDS=20 CLAUDE_MAX_RETRIES=0
export EVIDENCEROUTE_RLM_TRACE=1
export EVIDENCEROUTE_RLM_TRACE_DIR=.rlm-traces
export EVIDENCEROUTE_RETRIEVAL_MODE=hybrid EVIDENCEROUTE_RERANK=1
export EVIDENCEROUTE_INDEX_PATH=/home/ubuntu/EvidenceRoute/data/indexes/full-v1
export EVIDENCEROUTE_CANDIDATE_K=50
validation_dir="$(mktemp -d /tmp/evidenceroute-rlm-truncation.XXXXXX)"

timeout 230s python Code/examples/run_rlm_experiment.py run q029-v2 \
  --live --retrieval hybrid --rerank --candidate-k 50 \
  --output-dir "$validation_dir/amd-reranked"
printf '%s\n' "$validation_dir"
```

AMD passes when the checkpoint loads, the trace contains the provider stop reason and a checkpoint event, disposition is `answered`, and the citations support both Gaming revenue levels, the change, and the reason stated in each Item 7 filing. A truncated reply must not by itself end the run as `model_error` while provider, token, and deadline room remain. Router integration is still open.
