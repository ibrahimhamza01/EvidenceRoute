# Agentic RAG — Issue #15

## Overview

Agentic RAG implements bounded, multi-step SEC research
using LangGraph and the shared full-v1 filing corpus.

The workflow decomposes research questions into focused
tasks, retrieves evidence, accumulates unique passages,
retries missing research tasks and synthesizes a cited answer.

## Architecture

    Research question
          |
          v
    Research planner
          |
          v
    Typed SEC research tools
          |
          v
    Shared evidence accumulation
          |
          v
    Missing research tasks?
       |             |
      Yes            No
       |             |
    Retry within     |
    execution limits |
       |             |
       +-------------+
              |
              v
    Evidence-grounded synthesis
              |
              v
    Citation validation
              |
              v
    ResearchResponse

## Components

| Module | Responsibility |
| --- | --- |
| state.py | Typed research tasks, plans and shared state |
| planner.py | Structured research planning and fallback |
| tools.py | Read-only SEC research tools |
| workflow.py | Iterative research and synthesis graph |
| offline.py | Deterministic offline testing client |
| config.py | Validated execution configuration |
| budget.py | Execution limits and usage tracking |

Agentic modules are located under
Code/src/evidenceroute/research/agentic/.

## SEC research tools

The five read-only tools are:

1. get_filings: discover filings by ticker and fiscal year.
2. search_chunks: retrieve ranked evidence passages.
3. search_sections: discover relevant filing sections.
4. retrieve_section: retrieve passages from a specific section.
5. get_document_metadata: return original filing metadata.

All five tools were smoke-tested against the actual corpus.

The current graph primarily uses chunk search and invokes
filing and section discovery when initial retrieval fails.

## Offline CLI

From the repository root:

    source Code/.venv/bin/activate
    export PYTHONPATH=Code/src

    python Code/scripts/run_agentic_rag.py \
      --question "Compare NVIDIA and AMD export control risks across FY2022-2024." \
      --ticker NVDA --ticker AMD \
      --year 2022 --year 2023 --year 2024 \
      --retrieval bm25 --provider mock \
      --top-k 5 \
      --output /tmp/agentic_comparison.json

The offline client creates deterministic company-year tasks
when explicit ticker and year arguments are supplied.

Mock synthesis is a pipeline test, not a financial answer.

## Hybrid retrieval

    python Code/scripts/run_agentic_rag.py \
      --question "What export control risks did NVIDIA disclose in FY2024?" \
      --retrieval hybrid --embedder hashing \
      --provider mock

The CLI supports bm25, hybrid and hybrid-rerank.

Explicit ticker/year CLI filters currently require BM25
because filtered corpora must not reuse incompatible
full-corpus dense indexes.

Live planning can generate task-level metadata filters
when using full-corpus hybrid retrieval.

## Live Claude execution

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

The default model is claude-sonnet-4-5.

    python Code/scripts/run_agentic_rag.py \
      --question "Compare NVIDIA and AMD export control risks across FY2022-2024." \
      --retrieval bm25 --provider claude \
      --max-rounds 3 \
      --max-tool-calls 24 \
      --max-llm-calls 8 \
      --output /tmp/agentic_live.json

Live validation requires authorized provider access.

## Execution controls

Defaults:
- Maximum 6 planned research tasks.
- 5 retrieved passages per initial task.
- Maximum 3 research rounds.
- Maximum 24 research tool calls.
- Maximum 8 logical LLM calls.
- 32,000 reported cumulative tokens.
- 180-second execution budget.

The workflow deduplicates evidence using original chunk IDs.

Missing tasks can be retried with increased retrieval depth
and section discovery.

The current workflow executes research sequentially.

LangGraph InMemorySaver checkpoints intermediate state
during execution. Checkpoints are not persisted across
process restarts.

## Structured output

The CLI returns JSON containing:
- ResearchResponse with strategy agentic_rag.
- Research plan and completed/missing task indices.
- Evidence counts and retrieved chunk IDs.
- Original citation metadata and SEC source URLs.
- Research rounds and tool calls.
- Execution errors and status.
- Budget usage and node/tool execution traces.

Missing evidence and invalid citations are handled through
abstention or partial-evidence reporting.

Citation validation checks identifiers, not claim entailment.

## Full-corpus integration results

A controlled offline comparison of NVIDIA and AMD across
FY2022–2024 produced:

| Metric | Result |
| --- | ---: |
| Full corpus chunks | 24,766 |
| Planned tasks | 6 |
| Completed tasks | 6 |
| Missing tasks | 0 |
| Research rounds | 1 |
| Tool calls | 6 |
| Unique evidence passages | 30 |
| Valid citation IDs | 30 |
| Mock LLM calls | 2 |
| Execution errors | 0 |

The separate explicitly filtered CLI test searched 1,490
chunks and also completed all six tasks.

A full-corpus hashing-hybrid smoke test returned five
evidence passages and five valid citation IDs.

## Benchmark evaluation

    python Code/scripts/benchmark_agentic_rag.py \
      --split dev --retrieval bm25 \
      --provider mock --top-k 5 \
      --output /tmp/agentic_dev_results.json

Results across 41 reviewed development questions:

| Metric | Standard RAG | Agentic RAG mock |
| --- | ---: | ---: |
| Evidence recall | 0.4382 | 0.4382 |
| Full evidence coverage | 0.3415 | 0.3415 |
| Mean measured latency (ms) | 134.11 | 165.78 |

Agentic mean evidence count: 5.
Agentic mean tool calls: 1.
Agentic mean mock LLM calls: 2.

The offline benchmark planner generates one task per
question when explicit scope is not supplied. Therefore,
identical retrieval coverage is expected.

Standard latency measures retrieval; Agentic latency
includes graph execution and mock generation. These are
not equivalent end-to-end latency measurements.

Agentic evidence recall is measured over accumulated
evidence rather than a fixed global retrieval depth.

These results do not demonstrate a live agentic reasoning
advantage or factual answer accuracy.

Live benchmark execution requires an explicit question limit:

    python Code/scripts/benchmark_agentic_rag.py \
      --split dev --provider claude \
      --retrieval bm25 --limit 3

## Tests

    python -m pytest -q \
      Code/tests/test_agentic_*.py \
      Code/tests/test_rag_*.py \
      Code/tests/test_standard_rag.py \
      Code/tests/test_research_retriever.py \
      Code/tests/test_claude_client.py

The focused regression suite passed all 136 tests.

## Known limitations and outstanding validation

- Live Claude Sonnet 4.5 execution validated using AWS Bedrock.
- Full semantic index construction was interrupted.
- Semantic hybrid and cross-encoder reranking still require
  end-to-end validation.
- Research retries primarily increase retrieval depth;
  they do not implement sophisticated query reformulation.
- Task completion indicates retrieved evidence, not
  verified factual sufficiency.
- Checkpoints are in-memory rather than durable.
- Execution budgets are cooperative, not hard cancellation.
- Two pre-existing canonical corpus checksum tests fail
  in the local environment. Expected hashes were not changed.
- The installed PyArrow version differs from the pinned
  requirements; its relationship to checksum failures is
  not established.

## Live validation

The BM25 agentic workflow was validated with Claude Sonnet 4.5
on AWS Bedrock against the full 24,766-chunk SEC corpus.

- All four research tasks completed.
- Retrieved 15 unique evidence chunks.
- Returned 14 citations covering NVIDIA and AMD for FY2022-2024.
- Completed using two LLM calls without reported errors.
- Used --max-output-tokens 4096 for complete synthesis.

Planner section identifiers are normalized to canonical corpus IDs.
Retrieval retries relax section filters while retaining company
and fiscal-year constraints.

Citation ID validation does not establish factual entailment.
Semantic retrieval and reranking validation remain pending.
