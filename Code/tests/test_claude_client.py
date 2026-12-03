"""Offline tests for Claude integration."""

from types import SimpleNamespace
from unittest.mock import patch

import pytest

from evidenceroute.research.claude_client import ClaudeClient
from evidenceroute.research.llm_client import LLMClientError


def test_missing_api_key(monkeypatch):
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)

    with pytest.raises(ValueError, match="ANTHROPIC_API_KEY"):
        ClaudeClient()


@patch("anthropic.Anthropic")
def test_empty_prompt(mock_sdk):
    client = ClaudeClient(api_key="test-key")

    with pytest.raises(ValueError, match="Prompt cannot be empty"):
        client.generate("   ")

    mock_sdk.return_value.messages.create.assert_not_called()


@patch("anthropic.Anthropic")
def test_claude_generation(mock_sdk):
    mock_sdk.return_value.messages.create.return_value = (
        SimpleNamespace(
            model="claude-sonnet-4-5",
            content=[
                SimpleNamespace(
                    type="text",
                    text="Supported SEC answer [chunk:a1].",
                )
            ],
            usage=SimpleNamespace(
                input_tokens=100,
                output_tokens=25,
            ),
        )
    )

    client = ClaudeClient(
        api_key="test-key",
        model_name="claude-sonnet-4-5",
        max_tokens=512,
    )

    result = client.generate("Analyze SEC evidence.")

    assert result.text == "Supported SEC answer [chunk:a1]."
    assert result.model_name == "claude-sonnet-4-5"
    assert result.input_tokens == 100
    assert result.output_tokens == 25
    assert result.latency_seconds >= 0

    request = mock_sdk.return_value.messages.create.call_args.kwargs

    assert request["max_tokens"] == 512
    assert request["model"] == "claude-sonnet-4-5"


@patch("anthropic.Anthropic")
def test_api_failure(mock_sdk):
    mock_sdk.return_value.messages.create.side_effect = (
        RuntimeError("Simulated API failure")
    )

    client = ClaudeClient(api_key="test-key")

    with pytest.raises(LLMClientError):
        client.generate("Analyze SEC evidence.")


@patch("anthropic.Anthropic")
def test_custom_endpoint(mock_sdk):
    ClaudeClient(
        api_key="test-key",
        base_url="https://example.com",
        timeout_seconds=30,
        max_retries=0,
    )

    options = mock_sdk.call_args.kwargs

    assert options["base_url"] == "https://example.com"
    assert options["timeout"] == 30
    assert options["max_retries"] == 0


@patch("boto3.client")
def test_bedrock_generation(mock_sdk):
    mock_sdk.return_value.converse.return_value = {
        "output": {
            "message": {
                "content": [
                    {"text": "Supported SEC answer [chunk:a1]."}
                ]
            }
        },
        "usage": {
            "inputTokens": 100,
            "outputTokens": 25,
        },
    }

    client = ClaudeClient(
        provider="bedrock",
        model_name="us.anthropic.claude-sonnet-4-5-20250929-v1:0",
        max_tokens=512,
    )

    result = client.generate("Analyze SEC evidence.")

    assert result.text == "Supported SEC answer [chunk:a1]."
    assert result.input_tokens == 100
    assert result.output_tokens == 25
    assert result.latency_seconds >= 0

    request = mock_sdk.return_value.converse.call_args.kwargs

    assert request["modelId"] == client.model_name
    assert request["inferenceConfig"]["maxTokens"] == 512


@patch("boto3.client")
def test_bedrock_failure(mock_sdk):
    mock_sdk.return_value.converse.side_effect = RuntimeError(
        "Simulated Bedrock failure"
    )

    client = ClaudeClient(provider="bedrock")

    with pytest.raises(LLMClientError):
        client.generate("Analyze SEC evidence.")


@patch("boto3.client")
def test_bedrock_empty_prompt(mock_sdk):
    client = ClaudeClient(provider="bedrock")

    with pytest.raises(ValueError, match="Prompt cannot be empty"):
        client.generate("   ")

    mock_sdk.return_value.converse.assert_not_called()


@patch("boto3.client")
def test_bedrock_truncated_response(mock_sdk):
    mock_sdk.return_value.converse.return_value = {
        "stopReason": "max_tokens",
        "output": {
            "message": {
                "content": [{"text": "Incomplete answer"}]
            }
        },
        "usage": {
            "inputTokens": 100,
            "outputTokens": 32,
        },
    }

    client = ClaudeClient(
        provider="bedrock",
        max_tokens=32,
    )

    with pytest.raises(LLMClientError):
        client.generate("Analyze SEC evidence.")
