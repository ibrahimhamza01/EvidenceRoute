"""Tests for the complete agentic research workflow."""

import json
from unittest.mock import Mock

from evidenceroute.schemas import Chunk, RetrievalResult
from evidenceroute.research.llm_client import LLMResult
from evidenceroute.research.budget import ExecutionLimits
from evidenceroute.research.agentic.workflow import (
    run_agentic_rag,
)


PLAN = json.dumps({
    "tasks": [
        {
            "query": "NVIDIA export controls",
            "tickers": ["NVDA"],
            "fiscal_years": [2024],
        }
    ]
})


def result(text):
    return LLMResult(
        text=text,
        model_name="mock",
        latency_seconds=0.01,
        input_tokens=100,
        output_tokens=30,
    )


def make_evidence():
    return RetrievalResult(
        chunk=Chunk(
            chunk_id="nvda-1",
            document_id="nvda-2024",
            company_name="NVIDIA",
            ticker="NVDA",
            fiscal_year=2024,
            section_id="item1a",
            section_name="Risk Factors",
            chunk_index=0,
            text="Export controls may restrict sales.",
            char_start=0,
            char_end=35,
            source_url="https://www.sec.gov/example",
        ),
        score=1.0,
    )


def make_client(answer=None):
    client = Mock()

    client.generate.side_effect = [
        result(PLAN),
        result(
            answer or
            "Export controls may restrict sales. [chunk:nvda-1]"
        ),
    ]

    return client


def make_tools():
    tools = Mock()
    tools.search_chunks.return_value = [make_evidence()]
    tools.get_filings.return_value = []
    tools.search_sections.return_value = []

    return tools


def test_complete_workflow():
    state = run_agentic_rag(
        "What risks did NVIDIA disclose?",
        make_tools(),
        make_client(),
    )

    assert state["status"] == "success"
    assert state["response"]["strategy"] == "agentic_rag"
    assert len(state["response"]["citations"]) == 1
    assert state["iteration"] == 1
    assert state["budget"]["llm_calls"] == 2
    assert state["budget"]["total_tokens"] == 260


def test_retry_recovers_missing_evidence():
    tools = make_tools()

    tools.search_chunks.side_effect = [
        [],
        [make_evidence()],
    ]

    state = run_agentic_rag(
        "NVIDIA risks",
        tools,
        make_client(),
    )

    assert state["iteration"] == 2
    assert state["status"] == "success"
    assert state["task_attempts"][0] == 2


def test_research_round_limit():
    tools = make_tools()
    tools.search_chunks.return_value = []

    state = run_agentic_rag(
        "NVIDIA risks",
        tools,
        make_client(),
        max_rounds=2,
    )

    assert state["iteration"] == 2
    assert state["status"] == "no_evidence"
    assert state["response"]["citations"] == []
    assert state["missing_tasks"] == [0]


def test_invalid_citations_rejected():
    state = run_agentic_rag(
        "NVIDIA risks",
        make_tools(),
        make_client("Unsupported answer [chunk:fake]"),
    )

    assert state["status"] == "abstained"
    assert state["response"]["citations"] == []


def test_budget_exhaustion():
    state = run_agentic_rag(
        "NVIDIA risks",
        make_tools(),
        make_client(),
        limits=ExecutionLimits(max_llm_calls=1),
    )

    assert state["status"] == "budget_exhausted"
    assert state["budget"]["llm_calls"] == 1


def test_tool_failure_recovery():
    tools = make_tools()

    tools.search_chunks.side_effect = [
        RuntimeError("Temporary failure"),
        [make_evidence()],
    ]

    state = run_agentic_rag(
        "NVIDIA risks",
        tools,
        make_client(),
    )

    assert state["status"] == "success"
    assert len(state["errors"]) == 1
    assert state["iteration"] == 2


def test_evidence_deduplication():
    tools = make_tools()

    tools.search_chunks.return_value = [
        make_evidence(),
        make_evidence(),
    ]

    state = run_agentic_rag(
        "NVIDIA risks",
        tools,
        make_client(),
    )

    assert len(state["evidence"]) == 1


def test_execution_trace():
    state = run_agentic_rag(
        "NVIDIA risks",
        make_tools(),
        make_client(),
    )

    nodes = [
        event["node"]
        for event in state["trace"]
    ]

    assert "planner" in nodes
    assert "tool" in nodes
    assert "research" in nodes
    assert "synthesis" in nodes


def test_tool_call_limit():
    tools = make_tools()
    tools.search_chunks.return_value = []

    state = run_agentic_rag(
        "NVIDIA risks",
        tools,
        make_client(),
        max_tool_calls=1,
    )

    assert state["tool_calls"] == 1
    assert tools.search_chunks.call_count == 1
    assert state["status"] == "no_evidence"
