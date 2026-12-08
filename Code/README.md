# EvidenceRoute — Quick start

One canonical corpus: **25 companies, FY2022–2024, 75 Form 10-K filings, 416 sections and 24,766 chunks**. The company registry is [`data/companies.csv`](../data/companies.csv) and the filing manifest is [`data/filings_manifest.csv`](../data/filings_manifest.csv). Processed artifacts live in `data/processed/full-v1/`.

## Setup and prerequisites

Run commands from the repository root. Use Python 3.10+ (3.11+ recommended) and an activated virtual environment. AWS CLI and normal AWS credentials or an EC2 IAM role are needed only for S3 commands. Dense semantic search needs SentenceTransformer model weights; the mock RAG demo needs no API key.

```bash
python -m pip install -r Code/requirements.txt
export PYTHONPATH=Code/src
export SEC_USER_AGENT="EvidenceRoute Academic Research your-real-email@university.edu"
```

Use your real contact address for SEC requests. For legacy Issue #5 Gemini generation, set `GEMINI_API_KEY` and optionally `GEMINI_MODEL` as described in the [Standard RAG guide](docs/standard-rag.md#gemini-configuration). Do not put credentials in source code.

## Download, process and validate

```bash
# Plan acquisition without network requests, then download all 75 original filings.
python Code/scripts/download_filings.py --dry-run
python Code/scripts/download_filings.py

# Generate the canonical sections, chunks and dataset manifest.
python Code/scripts/process_filings.py
python Code/scripts/audit_full_corpus.py
sha256sum data/processed/full-v1/{sections.parquet,chunks.parquet,dataset_manifest.json}
```

Original HTML is stored under `data/raw/sec-filings/`. The validated audit baseline is **75 PASS, 0 REVIEW, 0 FAIL**. To check regeneration without replacing existing outputs, use `python Code/scripts/process_filings.py --output-dir /tmp/evidenceroute-full-verification`. See [ingestion](docs/ingestion.md) for parsing, financial tables, Item 1C, chunking, acquisition logs and integrity checks.

## Validated hashes

| File | Expected SHA-256 |
| --- | --- |
| `sections.parquet` | `4a703731cb31a4c3a7bb4f4113b7fcd0203119fc9fd5fed072b8f6d920350b7d` |
| `chunks.parquet` | `edc98caf9600da7bebc457cbcd35f64b172027f1af0729e141b5d491b75279fc` |
| `dataset_manifest.json` | `2f8e5f3bccd1eb679446e712668d80b8f84ddad49861b3ce0c8c09d3c5199e39` |

The manifest hash only matches when you process the original frozen raw HTML. A new SEC download reproduces the two Parquet hashes, but not the manifest hash, because the SEC adds a changing script tag to each file and the manifest records raw input hashes. See [ingestion](docs/ingestion.md#reproducibility-raw-bytes-vs-processed-data).

## S3

```bash
# Publish processed artifacts after auditing and checking hashes.
python Code/scripts/process_filings.py --s3

# Or download the shared processed corpus.
aws s3 sync \
  's3://dats-nlp/syedibrahim.hamza@gwu.edu/EvidenceRoute/processed/full-v1/' \
  data/processed/full-v1/
```

Publishing reuses matching objects and refuses to overwrite different content. Optional original-HTML publication uses `python Code/scripts/download_filings.py --s3` under the allocated `raw/sec-filings/` prefix. See [S3 integrity details](docs/ingestion.md#production-workflow). Raw HTML, processed artifacts and local indexes are excluded from Git.

## Retrieval and RAG demos

```bash
python Code/scripts/demo_retrieval.py "financial results" --mode bm25
python Code/scripts/demo_retrieval.py "supply chain risks" --embedder hashing
python Code/examples/demo_standard_rag.py
```

All demos consume canonical full-v1 chunks. The hashing embedder checks the vector-search integration offline; use the default SentenceTransformer embedder for semantic search. The RAG demo uses a mock LLM. See [retrieval](docs/retrieval.md) for semantic/hybrid examples and [Standard RAG](docs/standard-rag.md) for live Gemini integration and citation behavior.

## RLM research (Claude Sonnet 4.5 on Bedrock)

RLM answers questions that span many filings by researching each company separately and combining the cited results. It makes paid AWS Bedrock calls. It needs the processed corpus, a local dense index, AWS credentials (an EC2 instance role, `aws configure` or `AWS_PROFILE`) and access to Claude Sonnet 4.5 in Bedrock. The script defaults to the `us.anthropic.claude-sonnet-4-5-20250929-v1:0` inference profile in `us-east-1`.

```bash
python Code/scripts/rlm.py check          # verify setup; no paid calls
python Code/scripts/rlm.py build-index    # one time; builds data/indexes/full-v1
python Code/scripts/rlm.py run standard q058 "Which company has the largest workforce among the fiscal 2024 filers?"
python Code/scripts/rlm.py run corpus supply-chain "Across all companies, how did supply chain risk disclosures change from FY2022 to FY2024?"
python Code/scripts/rlm.py summary q058 supply-chain
```

Presets: `standard` for a few companies or one figure across companies (about $0.60), `corpus` for one topic across all 25 companies (about $1.65), and `large` for several metrics across all companies (about $2.15). Results go to `.rlm-runs/RUN_ID/` (`report.json`, `trace.jsonl`, `console.txt`). See the [RLM guide](docs/rlm.md) for environment variables, IAM permissions, the architecture, measured results and limitations.

## Tests

```bash
python -m pytest -q
```

Real-filing regressions require original HTML; corpus integration tests require full-v1 Parquet. S3 integrity tests use a fake client, and semantic-model tests may skip when weights are unavailable. Focused test commands are in the detailed guides.

## Detailed guides

- [Agentic RAG — Issue #15](docs/agentic-rag.md): LangGraph planning, SEC tools, research loops, execution budgets and evaluation.

- [Full-corpus Standard RAG — Issue #15](docs/full-corpus-standard-rag.md): CLI, Claude integration, execution budgets and benchmarking.

- [Ingestion](docs/ingestion.md): acquisition, parsing, financial statements, Item 1C, chunking, audits, hashes and S3 integrity.
- [Hybrid retrieval — Issue #4](docs/retrieval.md): BM25, embeddings, Qdrant, RRF, filtering, reproducible indexes and tests.
- [Standard RAG — Issue #5](docs/standard-rag.md): prompts, Gemini, citations, abstention, tests and limitations.
- [RLM-inspired research — Issue #16](docs/rlm.md): how to run it, architecture, pipeline stages, budgets, outputs, measured results and limitations.
- [Question routing — Issues #6, #18, #23, #24 and #36](docs/routing.md): TF-IDF classifiers, DistilBERT router, routing dataset, training, metrics, Integrated Gradients, results, router-to-strategy integration, and the prompted Claude zero-shot/few-shot router with its frozen comparative evaluation (`Code/scripts/evaluate_llm_router.py`, results in `Code/results/routing_llm/`).
- [Evaluation — Issues #10 and #18](docs/evaluation.md): full-corpus benchmark, labeling guidelines, annotation requirements, evidence mapping, metrics, validation and limitations.
- [Claim verification — Issue #30](docs/verification.md): labeling guidelines, claim extraction, citation provenance, the verification interface and status mapping, the claim dataset tooling, the LLM claim judge, and its evaluation (`Code/scripts/evaluate_verification.py`, results in `Code/results/verification/`). The doc opens with a summary of held-out results and known weaknesses.

The reviewed full-corpus benchmark (65 questions, 142 evidence passages) is in `data/benchmark/`, and router results on it are in `Code/results/routing_full/`. Validate and train with:

```bash
PYTHONPATH=Code/src python Code/scripts/validate_benchmark.py --benchmark data/benchmark/questions.csv --gold data/benchmark/gold_evidence.csv --processed-dir data/processed/full-v1
PYTHONPATH=Code/src python Code/scripts/train_routers.py --questions data/benchmark/questions.csv --out-dir Code/results/routing_full --seed 42
```


## Ask a question (routed, Issue #24)

```bash
PYTHONPATH=Code/src python Code/scripts/ask.py --question "What was Apple's net sales in fiscal 2023?"                   # routed, mock LLM
PYTHONPATH=Code/src python Code/scripts/ask.py --provider claude --question "..."                                        # routed, live (paid)
PYTHONPATH=Code/src python Code/scripts/ask.py --strategy agentic --json --question "..."                                # forced strategy, JSON
```

The LogReg router picks the strategy (simple to Standard RAG, multi-source to Agentic RAG, corpus-wide to RLM) and the routing decision, fallbacks, latency and token usage are printed with the answer. See [routing](docs/routing.md#router-to-strategy-integration-issue-24).

## Prompted LLM router evaluation (Issue #36)

Claude Sonnet 4.5 on Bedrock classifies question scope with a zero-shot and a few-shot prompt. It is evaluated on the 21 benchmark held-out and 112 routing-test questions (266 predictions) and compared with the frozen LogReg, Naive Bayes and DistilBERT routers. The live run is done (run `20261207T012850-e4b436d7`, 266 predictions): prediction records, metrics, confusion matrices and comparison tables are in `Code/results/routing_llm/`, and the results, error analysis and limitations are in [routing](docs/routing.md#prompted-llm-router-issue-36).

```bash
S=Code/scripts/evaluate_llm_router.py; export PYTHONPATH=Code/src
python $S freeze --provider mock --out-dir /tmp/llm-router-mock && python $S run --provider mock --out-dir /tmp/llm-router-mock   # offline check, test data
python $S run --provider claude --dataset dev --cost-cap-usd 1   # optional live format check on the 44 dev questions (paid)
python $S freeze                                                 # writes Code/results/routing_llm/freeze.json + prompts.json; commit them
python $S estimate                                               # cost estimate and remaining per-run budget; no model call
python $S run --provider claude --cost-cap-usd 5                 # live test run (paid, AWS credentials for Bedrock)
python $S rescore                                                # recompute all metrics from the committed prediction CSVs; no model call
python $S rescore --from cache                                   # check the committed predictions against the response cache; no model call
```

The test run refuses to start unless `freeze.json` matches the current prompts, examples, settings, router code and data files. `--cost-cap-usd` applies to one run. Responses are cached in `~/er-llm-router-runs/` (outside Git).

## Full-corpus research workflows

New Issue #15 live workflows use Claude Sonnet 4.5.

    python Code/scripts/run_standard_rag.py --question "NVIDIA export risks" --provider mock

    python Code/scripts/run_agentic_rag.py --question "Compare NVIDIA and AMD risks" --provider mock

For live execution using AWS Bedrock, configure authorized AWS
credentials and set the following environment variables:

    export CLAUDE_PROVIDER=bedrock
    export BEDROCK_REGION=us-east-1
    export BEDROCK_MODEL_ID=us.anthropic.claude-sonnet-4-5-20250929-v1:0

Use --provider claude in the RAG CLI.
Live execution makes paid Bedrock requests.
Never commit AWS credentials.

For direct Anthropic API access, set CLAUDE_PROVIDER=anthropic
and configure ANTHROPIC_API_KEY securely.
ANTHROPIC_BASE_URL and ANTHROPIC_MODEL are optional.

See the full-corpus Standard RAG and Agentic RAG guides
for configuration, benchmarks and validation limitations.

## Research application — Issue #34

EvidenceRoute includes a FastAPI backend and Streamlit research
interface supporting automatic routing, manual strategy selection,
background research jobs, paid RLM confirmation, evidence inspection
and optional claim verification.

Offline fixture mode requires no AWS credentials or paid model calls.

See the [Research application guide](docs/research-application.md)
for installation, startup, API endpoints, configuration,
testing and limitations.

## Guardrails (Issue #42)

Off-topic, prompt-injection, investment-advice and out-of-corpus questions are refused before any retrieval or model call, and successful answers without citations are withheld. `PYTHONPATH=Code/src python Code/scripts/evaluate_guardrails.py` reproduces the evaluation: 0 false refusals on the 59 answerable benchmark and 399 routing questions, and 40 of 41 held-out adversarial questions blocked. See [guardrails](docs/routing.md#guardrails-issue-42).

## Docker deployment and CI/CD (Issue #35)

```bash
cp .env.example .env
docker compose up --build                                  # backend :8000 and frontend :8501 on 127.0.0.1
docker compose stop backend && docker compose run --rm backend sh docker/prepare-indexes.sh && docker compose start backend   # one-time indexes, no paid calls
```

Backend and frontend images keep the repository layout RLM needs; the corpus, indexes, models, RLM runs and model cache are mounted, never built in. `.github/workflows/ci-cd.yml` runs offline tests, Docker builds and fixture-mode container smoke tests on every pull request and push to `main`, and publishes the validated images to GHCR from `main` only. See the [deployment guide](docs/deployment.md) and [architecture diagrams](docs/architecture.md).
