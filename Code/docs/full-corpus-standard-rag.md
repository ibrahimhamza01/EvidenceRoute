# Full-Corpus Standard RAG — Issue #15

## Overview

Standard RAG retrieves SEC filing passages and generates
grounded answers with citations linked to original chunk IDs.

The full-v1 corpus contains:
- 25 companies
- Fiscal years 2022–2024
- 75 Form 10-K filings
- 416 sections
- 24,766 chunks

## Setup

From the repository root:

    source Code/.venv/bin/activate
    export PYTHONPATH=Code/src

## Offline execution

    python Code/scripts/run_standard_rag.py \
      --question "What export control risks does NVIDIA disclose?" \
      --ticker NVDA --year 2024 \
      --retrieval bm25 --provider mock --top-k 5

Mock mode validates retrieval, citation handling and pipeline
integration without contacting an LLM service.

## Retrieval methods

Supported methods:
- bm25: lexical retrieval.
- hybrid: BM25 and dense retrieval with reciprocal rank fusion.
- hybrid-rerank: hybrid retrieval followed by cross-encoder reranking.

Offline hybrid integration:

    python Code/scripts/run_standard_rag.py \
      --question "What export control risks does NVIDIA disclose?" \
      --retrieval hybrid --embedder hashing --provider mock

The hashing embedder is an integration-testing substitute,
not a semantic embedding model.

Semantic retrieval uses BAAI/bge-small-en-v1.5 by default.
Indexes are stored locally and excluded from Git.

## Claude Sonnet 4.5

New live research workflows use Claude Sonnet 4.5.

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


Never commit API credentials.

    python Code/scripts/run_standard_rag.py \
      --question "What export control risks does NVIDIA disclose?" \
      --ticker NVDA --year 2024 \
      --retrieval bm25 --provider claude

Live requests may incur API charges.

## Python integration

    from evidenceroute.research.pipeline import run_standard_rag

    response = run_standard_rag(
        question=question,
        retriever=retriever,
        llm_client=llm_client,
        top_k=5,
        filters=filters,
    )

The existing generate_rag_answer interface remains available.

ResearchResponse preserves answer text, strategy, citations
and verification status.

## Observability and execution limits

The CLI reports retrieval and generation latency, request
status, evidence counts, citation counts, model name,
available token usage and logical LLM calls.

Default execution limits:
- 8 logical LLM calls
- 32,000 reported cumulative tokens
- 180 seconds execution budget
- 60 seconds LLM request timeout
- 2,048 maximum output tokens per request
- 1 SDK retry

Limits are configurable through CLI arguments.

Token and elapsed-time checks prevent subsequent calls
after exhaustion; they do not forcibly interrupt active
operations or guarantee a hard total-token ceiling.

## Reviewed benchmark

The benchmark reuses:
- data/benchmark/questions.csv
- data/benchmark/gold_evidence.csv
- Shared evidence-group evaluation metrics

    python Code/scripts/benchmark_standard_rag.py \
      --split dev --retrieval bm25 --top-k 5 \
      --output /tmp/rag_dev_results.json

Development results using 41 reviewed questions:

| Metric | Result |
| --- | ---: |
| Recall@5 | 0.4382 |
| Precision@5 | 0.1463 |
| MRR@5 | 0.3707 |
| Full evidence coverage | 0.3415 |
| Mean retrieval latency | 134.11 ms |

Overlapping gold chunks are treated as alternative evidence
within the same evidence group.

These results measure retrieval, not factual answer quality.

## Agentic RAG

The LangGraph research workflow reuses the corpus, retrieval
interfaces, citation validation, abstention and execution
budget components.

See [Agentic RAG](agentic-rag.md).

## Validation status and limitations

- BM25 full-corpus integration validated.
- Hashing-based hybrid integration validated.
- Claude client validated using mocked SDK responses.
- Live Claude Sonnet 4.5 execution validated using AWS Bedrock.
- Full semantic indexing and reranking validation remain pending.
- Valid citation IDs do not establish factual entailment.
- Local corpus checksum regression failures remain unresolved.
- Mock responses do not establish answer correctness.
