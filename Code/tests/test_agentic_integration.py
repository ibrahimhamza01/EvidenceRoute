"""Integration tests for agentic configuration and offline execution."""

import json

import pytest

from evidenceroute.research.config import AgenticRAGConfig
from evidenceroute.research.agentic.offline import OfflineAgentLLM
from evidenceroute.research.agentic.planner import (
    create_research_plan,
)


def test_agentic_config_defaults():
    config = AgenticRAGConfig()

    assert config.max_rounds == 3
    assert config.max_tool_calls == 24
    assert config.top_k == 5


@pytest.mark.parametrize("rounds", [0, 6])
def test_invalid_rounds(rounds):
    with pytest.raises(ValueError):
        AgenticRAGConfig(max_rounds=rounds)


def test_invalid_tool_limit():
    with pytest.raises(ValueError):
        AgenticRAGConfig(max_tool_calls=0)


def test_invalid_top_k():
    with pytest.raises(ValueError):
        AgenticRAGConfig(top_k=21)


def test_offline_company_year_decomposition():
    client = OfflineAgentLLM(
        "Compare export control risks",
        ["NVDA", "AMD"],
        [2022, 2023, 2024],
    )

    plan = create_research_plan(
        "Compare export control risks",
        client,
    )

    assert len(plan.tasks) == 6

    assert plan.tasks[0].tickers == ["NVDA"]
    assert plan.tasks[-1].fiscal_years == [2024]


def test_offline_plan_limit():
    client = OfflineAgentLLM(
        "Compare risks",
        ["NVDA", "AMD", "AAPL"],
        [2022, 2023, 2024],
    )

    plan = create_research_plan("Compare risks", client)

    assert len(plan.tasks) <= 6


def test_offline_synthesis():
    client = OfflineAgentLLM("Test question")

    result = client.generate(
        "Chunk ID: abc\n"
        "Chunk ID: def\n"
        "Chunk ID: abc\n"
    )

    assert "[chunk:abc]" in result.text
    assert "[chunk:def]" in result.text
    assert result.text.count("[chunk:abc]") == 1


def test_offline_abstention():
    client = OfflineAgentLLM("Test question")

    result = client.generate("No evidence supplied.")

    assert "Insufficient evidence" in result.text


def test_offline_usage_is_unknown():
    client = OfflineAgentLLM("Test question")

    result = client.generate("JSON schema:")

    assert result.input_tokens is None
    assert result.output_tokens is None

    assert json.loads(result.text)["tasks"]
