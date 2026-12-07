# Research Application and Evidence Inspector — Issue #34

## Overview

EvidenceRoute provides a Streamlit research interface backed by FastAPI.
It integrates Standard RAG, Agentic RAG, RLM, automatic question routing,
canonical evidence inspection and optional claim verification.

Related issues: #15, #16, #24 and #30.

## Architecture

```mermaid
flowchart TD
    A[Streamlit UI] -->|HTTP JSON| B[FastAPI]
    B --> C[Job Manager]
    C --> D[Router or Manual Selection]
    D --> E[Standard RAG]
    D --> F[Agentic RAG]
    D --> G[RLM Confirmation]
    G --> H[RLM Research]
    E --> I[Cited Answer]
    F --> I
    H --> I
    I --> J[Optional Claim Verification]
    B --> K[Canonical Evidence Lookup]
```

The frontend communicates with the backend through HTTP.
Research execution and provider credentials remain server-side.

## Installation

Run from the repository root with Python 3.11 or newer.

```bash
python -m venv Code/.venv
source Code/.venv/bin/activate
python -m pip install -r Code/requirements.txt
export PYTHONPATH="$PWD/Code/src"
```

## Offline fixture mode

Fixture mode requires no AWS credentials, paid model calls,
embedding downloads or full-corpus artifacts.

The fixture contains 30 SEC evidence chunks from NVIDIA,
AMD and Microsoft FY2024 filings.

Terminal 1 — Backend:

```bash
source Code/.venv/bin/activate
export PYTHONPATH="$PWD/Code/src"
export ER_PROVIDER=mock
export ER_CORPUS_MODE=fixture
export ER_RETRIEVAL=bm25

python -m uvicorn evidenceroute.api.main:app --host 127.0.0.1 --port 8000
```

Terminal 2 — Frontend:

```bash
source Code/.venv/bin/activate
export ER_API_URL=http://127.0.0.1:8000

python -m streamlit run Code/app/streamlit_app.py --server.address 127.0.0.1 --server.port 8501 --server.headless true
```

Open http://127.0.0.1:8501 in a browser.

API documentation: http://127.0.0.1:8000/docs

For remote EC2 development, use SSH port forwarding:

```bash
ssh -N -L 8501:127.0.0.1:8501 ubuntu@EC2_PUBLIC_IP
```

Supply an SSH identity file if required.

## Canonical corpus mode

Prepare the canonical corpus using the ingestion guide.

The corpus contains 25 companies, 75 filings, 416 sections
and 24,766 chunks from FY2022–2024.

```bash
export ER_PROVIDER=mock
export ER_CORPUS_MODE=canonical
export ER_RETRIEVAL=bm25
```

Start the backend and frontend using the previous commands.
Mock answers demonstrate integration, not financial research quality.

## Live Bedrock mode

Live execution requires authorized AWS credentials, Claude Sonnet 4.5
access, canonical corpus artifacts and relevant retrieval indexes.

```bash
export ER_PROVIDER=claude
export ER_CORPUS_MODE=canonical
export ER_RETRIEVAL=hybrid-rerank
export CLAUDE_PROVIDER=bedrock
export BEDROCK_REGION=us-east-1
export BEDROCK_MODEL_ID=us.anthropic.claude-sonnet-4-5-20250929-v1:0
```

Prepare and validate the RLM index using the existing retrieval and RLM guides.

```bash
python Code/scripts/rlm.py check
python Code/scripts/rlm.py build-index
```

Standard RAG and Agentic RAG use a separate dense index.
`rlm.py build-index` writes its index directly to `data/indexes/full-v1`,
while the research application stores its index in an embedder-specific
subfolder of that directory (for example
`data/indexes/full-v1/sentence-transformers_BAAI_bge-small-en-v1.5#prefix=…`).
Building one does not build the other.

If the application index is missing or stale, the first RAG or Agentic
request builds it inline, which can take many minutes. Pre-build it from
the repository root before starting the backend:

```bash
python - <<'PY'
from evidenceroute.research.retriever import build_research_retriever
from evidenceroute.retrieval import load_chunks

corpus = load_chunks("data/processed/full-v1/chunks.parquet")
build_research_retriever(corpus, "hybrid-rerank", index_dir="data/indexes/full-v1")
PY
```

This makes no paid model calls. It reuses an up-to-date index and rebuilds
only when the stored manifest is missing or differs. If `ER_INDEX_DIR` is
set, pass the same directory as `index_dir`.

Index preparation may require model downloads and substantial resources.
Live research and claim verification incur provider charges.
Never commit credentials.

## Configuration

| Variable | Default or purpose |
| --- | --- |
| ER_PROVIDER | mock; claude enables live execution |
| ER_CORPUS_MODE | canonical or fixture |
| ER_CHUNKS | Override corpus path |
| ER_INDEX_DIR | Override semantic index directory |
| ER_RETRIEVAL | bm25 for mock; hybrid-rerank for live |
| ER_RLM_PRESET | standard, corpus or large |
| ER_VERIFICATION_COST_CAP | 0.10 USD |
| ER_API_URL | Frontend backend URL, localhost:8000 |

Standard and Agentic RAG default to top-k 5, eight LLM calls,
32,000 total tokens and 180 seconds.

Agentic RAG additionally uses three research rounds and
a maximum of 24 tool calls.

Execution budgets do not guarantee immediate interruption
of an in-flight provider request.

## Research strategies

- Auto: LogReg scope classification.
- Standard RAG: direct retrieval and answer generation.
- Agentic RAG: planning, bounded research and synthesis.
- RLM: corpus-oriented recursive research.

Automatic routing maps simple questions to Standard RAG,
multi-source questions to Agentic RAG and corpus-wide questions to RLM.

Automatic fallback is disabled. Unavailable strategies are
reported explicitly.

## Job lifecycle

Research submission returns a query ID.
The frontend polls the backend for progress.

Job states:

- awaiting_confirmation
- pending
- running
- completed
- failed
- cancelled

Job status is separate from research outcome.
Budget exhaustion and incomplete research are not necessarily
application failures.

The backend uses one background worker and bounded in-memory
job retention. Active duplicate requests reuse an existing job.

Only unstarted jobs can be cancelled.
Jobs do not persist across backend restarts.

## Paid RLM confirmation

Automatic and manual RLM requests require explicit confirmation.

| Preset | Provider attempts | Corpus operations | Tokens | Deadline |
| --- | ---: | ---: | ---: | ---: |
| standard | 40 | 150 | 200000 | 1200s |
| corpus | 60 | 350 | 350000 | 1200s |
| large | 110 | 600 | 700000 | 1200s |

Confirmation is associated with the stored query, request and
backend configuration.

Repeated confirmation does not dispatch another run.
Refusing confirmation cancels the job without paid execution.
RLM is unavailable in mock mode.

## API endpoints

| Method | Endpoint | Purpose |
| --- | --- | --- |
| GET | /health | Process liveness |
| GET | /ready | Application readiness |
| GET | /api/v1/corpus | Corpus summary |
| POST | /api/v1/research | Submit research |
| GET | /api/v1/research/{query_id} | Poll research |
| POST | /api/v1/research/{query_id}/confirm | Confirm RLM |
| POST | /api/v1/research/{query_id}/cancel | Cancel unstarted job |
| POST | /api/v1/research/{query_id}/verify | Verify claims |
| GET | /api/v1/evidence/{chunk_id} | Inspect evidence |

Example submission:

```bash
curl -X POST http://127.0.0.1:8000/api/v1/research -H 'Content-Type: application/json' -d '{"question":"What risks did NVIDIA disclose?","strategy":"rag"}'
```

Poll using the returned query ID:

```bash
curl http://127.0.0.1:8000/api/v1/research/QUERY_ID
```

## Evidence and execution inspector

Citations preserve original chunk identifiers and SEC source URLs.

The evidence inspector displays company, ticker, fiscal year,
filing, section and original evidence text.

Execution metadata includes:

- Requested and selected strategy.
- Routing scope and confidence.
- Retrieval settings and execution limits.
- Retrieved and cited evidence identifiers.
- Standard RAG retrieval and timing metrics.
- Agentic research plans, task completion and tool calls.
- Agentic execution traces.
- RLM coverage and inspected evidence when reported.
- Termination status, latency, model calls and token usage.
- Estimated provider cost when available.

Unavailable values remain null rather than being reported as zero.

## Claim verification

Verification is explicitly requested after research completes.
It uses the existing Issue #30 verification interface.

The original answer is preserved.

Reports include claim-level verdicts, citation provenance,
coverage, unsupported rate, generation-context status and
separate verification usage.

Mock mode does not initialize a paid claim judge.
Claim support remains not_checked.

Live verification uses Claude Sonnet 4.5 on Bedrock with
a configurable cost cap.

Retrieved evidence is not assumed to be identical to the
final generation context. Context verification remains
not_checked when reliable context is unavailable.

## Example questions

- What risks did NVIDIA disclose?
- Compare NVIDIA and AMD supply chain risks.
- Across all companies, how did supply chain risks change between
  FY2022 and FY2024? (Live RLM; confirmation required.)

## Testing

```bash
python -m pytest Code/tests/test_research_api.py Code/tests/test_research_jobs.py -v
```

Development validation:

- 17 application-specific automated tests passed.
- Focused regression suite: 510 passed, 9 skipped.
- Standard and Agentic RAG execution metadata tests passed.
- Environment-based fixture startup passed.
- Canonical mock API and Streamlit browser smoke tests passed.

Live Bedrock validation (Claude Sonnet 4.5, canonical corpus):

- Passed: Standard RAG, Agentic RAG, RLM and claim verification.
- Passed at the API level: cancellation, and repeated confirmation
  not dispatching another run.
- Not tested: automatic routing to RLM and the Streamlit
  cancel button.
- Claim verification coverage was partial because the $0.10
  verification cost cap was reached.

## Limitations

- Jobs and chat history are not durable across restarts.
- Chat history is not conversational research memory.
- Running provider requests cannot be cancelled immediately.
- Mock answers do not measure financial research quality.
- Semantic index integrity and model availability require
  separate validation.
- Generation-context capture is not fully implemented.
- Automatic routing to RLM and the Streamlit cancel button have not
  been validated against live Bedrock.
- Under the default $0.10 cost cap, live claim verification may cover
  only part of an answer's claims.
- The focused regression suite is not the entire repository suite.
- Deployment, authentication and production infrastructure
  are outside this application implementation.

## Opt-in live validation procedure

Run only with authorized AWS credentials and approval for provider costs.

1. Configure live Bedrock mode as documented above.
2. Run python Code/scripts/rlm.py check.
3. Resolve missing credentials or stale indexes before execution.
4. Start the FastAPI backend and Streamlit frontend.
5. Check /health and /ready.
6. Select Standard RAG and submit a NVIDIA risk question.
7. Inspect the answer, citations, evidence and execution metrics.
8. Select Agentic RAG and compare NVIDIA and AMD supply chain risks.
9. Inspect research tasks, tool calls, citations and execution metrics.
10. Request claim verification and inspect verdicts and separate usage.
11. Select RLM and submit a corpus-wide research question.
12. Confirm that execution waits for explicit authorization.
13. Cancel the first request and confirm no paid execution occurs.
14. Submit another RLM request and confirm only with cost approval.
15. Poll until completion and inspect coverage, termination and metrics.
16. Check that repeated confirmation does not initiate another run.

This procedure was run on Bedrock; see Testing for which steps passed
and which were not covered. Cancellation and repeated confirmation
were validated through the API, not the Streamlit cancel button.

RLM inspected evidence is distinct from confirmed final-generation
context and must not be represented as equivalent.
