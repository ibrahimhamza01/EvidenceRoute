"""Claude integration for SEC research workflows."""

import os
import time

from evidenceroute.research.llm_client import (
    LLMResult,
    LLMClientError,
)


class ClaudeClient:
    """Claude client supporting Anthropic API and Amazon Bedrock."""

    def __init__(
        self,
        api_key=None,
        model_name=None,
        base_url=None,
        timeout_seconds=60.0,
        max_tokens=2048,
        max_retries=1,
        provider=None,
    ):
        if max_tokens < 1:
            raise ValueError("max_tokens must be positive")

        if timeout_seconds <= 0:
            raise ValueError("Timeout must be positive")

        if max_retries < 0:
            raise ValueError("max_retries cannot be negative")

        self.max_tokens = max_tokens

        self.provider = (
            provider
            or os.getenv("CLAUDE_PROVIDER")
            or "anthropic"
        ).lower()

        if self.provider == "bedrock":
            import boto3
            from botocore.config import Config

            self.model_name = (
                model_name
                or os.getenv("BEDROCK_MODEL_ID")
                or "us.anthropic.claude-sonnet-4-5-20250929-v1:0"
            )

            region = (
                os.getenv("BEDROCK_REGION")
                or os.getenv("AWS_REGION")
                or os.getenv("AWS_DEFAULT_REGION")
                or "us-east-1"
            )

            self.client = boto3.client(
                "bedrock-runtime",
                region_name=region,
                config=Config(
                    connect_timeout=timeout_seconds,
                    read_timeout=timeout_seconds,
                    retries={
                        "total_max_attempts": max_retries + 1,
                        "mode": "standard",
                    },
                ),
            )

        elif self.provider == "anthropic":
            from anthropic import Anthropic

            self.api_key = (
                api_key or os.getenv("ANTHROPIC_API_KEY")
            )

            self.model_name = (
                model_name
                or os.getenv("ANTHROPIC_MODEL")
                or "claude-sonnet-4-5"
            )

            self.base_url = (
                base_url or os.getenv("ANTHROPIC_BASE_URL")
            )

            if not self.api_key:
                raise ValueError("Missing ANTHROPIC_API_KEY")

            options = {
                "api_key": self.api_key,
                "timeout": timeout_seconds,
                "max_retries": max_retries,
            }

            if self.base_url:
                options["base_url"] = self.base_url

            self.client = Anthropic(**options)

        else:
            raise ValueError("Unsupported Claude provider")

    def generate(self, prompt: str) -> LLMResult:
        if not prompt.strip():
            raise ValueError("Prompt cannot be empty.")

        start = time.perf_counter()

        try:
            if self.provider == "bedrock":
                response = self.client.converse(
                    modelId=self.model_name,
                    messages=[
                        {
                            "role": "user",
                            "content": [{"text": prompt}],
                        }
                    ],
                    inferenceConfig={
                        "maxTokens": self.max_tokens,
                        "temperature": 0.0,
                    },
                )

                if response.get("stopReason") == "max_tokens":
                    raise LLMClientError(
                        "Claude response reached the output token limit."
                    )

                text = "\n".join(
                    block["text"]
                    for block in response["output"]["message"]["content"]
                    if "text" in block
                )

                return LLMResult(
                    text=text,
                    model_name=self.model_name,
                    latency_seconds=time.perf_counter() - start,
                    input_tokens=response["usage"]["inputTokens"],
                    output_tokens=response["usage"]["outputTokens"],
                )

            response = self.client.messages.create(
                model=self.model_name,
                max_tokens=self.max_tokens,
                temperature=0.0,
                messages=[
                    {"role": "user", "content": prompt}
                ],
            )

            if getattr(response, "stop_reason", None) == "max_tokens":
                raise LLMClientError(
                    "Claude response reached the output token limit."
                )

            text = "\n".join(
                block.text
                for block in response.content
                if block.type == "text"
            )

            return LLMResult(
                text=text,
                model_name=response.model,
                latency_seconds=time.perf_counter() - start,
                input_tokens=response.usage.input_tokens,
                output_tokens=response.usage.output_tokens,
            )

        except Exception as exc:
            raise LLMClientError(
                f"Claude generation failed: {type(exc).__name__}"
            ) from exc
