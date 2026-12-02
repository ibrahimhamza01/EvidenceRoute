"""Bounded JSON and text completions with Bedrock and scripted transports."""

from __future__ import annotations

import json
import re
import time
from collections.abc import Callable
from dataclasses import dataclass
from time import perf_counter
from typing import Any, Protocol

from evidenceroute.research.rlm.limits import Budget, BudgetExceeded


BACKOFF_SECONDS = (2.0, 6.0)


def _default_sleep(seconds: float) -> None:
    time.sleep(seconds)


class ProviderTransportError(RuntimeError):
    """A model call failed before a usable response was accepted."""

    def __init__(self, code: str, *, retryable: bool = False):
        super().__init__(code)
        self.code = code
        self.retryable = retryable


class Transport(Protocol):
    def send(self, payload: dict, *, timeout_seconds: float) -> dict: ...


def text_response(
    text: str,
    *,
    stop: str = "end_turn",
    input_tokens: int = 10,
    output_tokens: int = 5,
    model: str = "fake-claude",
) -> dict:
    """Bedrock-shaped response for offline tests."""

    return {
        "model": model,
        "stopReason": stop,
        "output": {"message": {"role": "assistant", "content": [{"text": text}]}},
        "usage": {"inputTokens": input_tokens, "outputTokens": output_tokens},
    }


class ScriptedTransport:
    """Replay canned responses. Raises ``ProviderTransportError`` when the script is empty."""

    def __init__(self, items: list, on_send=None):
        self.items = list(items)
        self.payloads: list[dict] = []
        self.timeouts: list[float] = []
        self.on_send = on_send

    def send(self, payload: dict, *, timeout_seconds: float) -> dict:
        self.payloads.append(payload)
        self.timeouts.append(timeout_seconds)
        if self.on_send is not None:
            self.on_send(payload)
        if not self.items:
            raise ProviderTransportError("script_exhausted")
        item = self.items.pop(0)
        if isinstance(item, ProviderTransportError):
            raise item
        if isinstance(item, Exception):
            raise ProviderTransportError("provider_failed") from item
        if isinstance(item, tuple):
            text = item[0]
            stop = item[1] if len(item) > 1 else "end_turn"
            incoming = item[2] if len(item) > 2 else 10
            outgoing = item[3] if len(item) > 3 else 5
            return text_response(text, stop=stop, input_tokens=incoming, output_tokens=outgoing)
        if isinstance(item, str):
            return text_response(item)
        if isinstance(item, dict) and "stopReason" in item:
            return item
        return text_response(json.dumps(item))


def _payload(model_name: str, system: str, user: str, max_output_tokens: int) -> dict:
    return {
        "modelId": model_name,
        "system": [{"text": system}],
        "messages": [{"role": "user", "content": [{"text": user}]}],
        "inferenceConfig": {"maxTokens": max_output_tokens, "temperature": 0},
    }


_REASONING_KEYS = {"reasoningcontent", "reasoning", "thinking", "redactedthinking"}
_SECRET_RE = re.compile(
    r"(?i)(?:authorization\s*:\s*[^\n]+|bearer\s+\S+"
    r"|aws_secret_access_key\s*[:=]\s*\S+|aws_access_key_id\s*[:=]\s*\S+"
    r"|x-amz-security-token\s*[:=]\s*\S+)"
)


def estimate_input_tokens(system: str, user: str) -> int:
    """Conservative input estimate. Characters divided by three overstates a typical tokenizer."""

    return 32 + (len(system.encode("utf-8")) + len(user.encode("utf-8")) + 2) // 3


def sanitize_trace_text(text: str) -> str:
    """Remove credentials and authorization material from diagnostic text."""

    return _SECRET_RE.sub("[redacted]", text)


def _message_text(response: dict) -> tuple[str, str]:
    output = response.get("output") if isinstance(response, dict) else None
    message = output.get("message") if isinstance(output, dict) else None
    content = message.get("content") if isinstance(message, dict) else None
    parts: list[str] = []
    if isinstance(content, list):
        for block in content:
            if not isinstance(block, dict):
                continue
            if any(key.lower() in _REASONING_KEYS for key in block):
                continue
            if isinstance(block.get("text"), str):
                parts.append(block["text"])
    stop = response.get("stopReason") if isinstance(response, dict) else None
    return "".join(parts), stop if isinstance(stop, str) else "end_turn"


def _usage(response: dict) -> tuple[int, int] | None:
    usage = response.get("usage") if isinstance(response, dict) else None
    if isinstance(usage, dict):
        incoming = usage.get("inputTokens", usage.get("input_tokens"))
        outgoing = usage.get("outputTokens", usage.get("output_tokens"))
        if type(incoming) is int and type(outgoing) is int and incoming >= 0 and outgoing >= 0:
            return incoming, outgoing
    return None


def parse_json_object(text: str) -> dict:
    """Parse a complete JSON object, allowing a surrounding code fence."""

    cleaned = re.sub(r"^```(?:json)?\s*", "", text.strip())
    cleaned = re.sub(r"\s*```$", "", cleaned)
    value = json.loads(cleaned)
    if not isinstance(value, dict):
        raise ValueError("model output is not a JSON object")
    return value


@dataclass(frozen=True)
class TextCompletion:
    text: str
    truncated: bool = False


class JsonClient:
    """Share budget, retry and trace handling between JSON and text stages."""

    def __init__(self, transport: Transport, model_name: str, sleep: Callable[[float], None] | None = None):
        self.transport = transport
        self.model_name = model_name
        self.sleep = sleep

    def complete_json(self, **kwargs) -> dict | None:
        return self._complete(as_json=True, **kwargs)

    def complete_text(self, **kwargs) -> TextCompletion | None:
        return self._complete(as_json=False, **kwargs)

    def _complete(
        self,
        *,
        stage: str,
        system: str,
        user: str,
        budget: Budget,
        trace: list[dict],
        task_id: str | None,
        max_output_tokens: int,
        as_json: bool,
        timeout_cap: float | None = None,
        retries: int | None = None,
        retry_prompt: tuple[str, str] | None = None,
        hold=None,
    ) -> dict | TextCompletion | None:
        retries_left = budget.limits.max_retries if retries is None else min(retries, budget.limits.max_retries)
        current_user = user
        partial: TextCompletion | None = None
        transport_retries = 0
        while True:
            estimated_input = estimate_input_tokens(system, current_user)
            try:
                timeout = budget.begin_provider_attempt(
                    estimated_input, max_output_tokens, timeout_cap=timeout_cap, hold=hold,
                )
                hold = None
            except BudgetExceeded as exc:
                hold = None  # begin_provider_attempt released it
                if partial is not None:
                    budget.errors.append(exc.code)
                    return partial
                raise
            started = perf_counter()
            clock_started = budget.clock()
            request = _trace_request(self.model_name, system, current_user, max_output_tokens)
            try:
                response = self.transport.send(
                    _payload(self.model_name, system, current_user, max_output_tokens),
                    timeout_seconds=timeout,
                )
            except BaseException as exc:
                if not isinstance(exc, ProviderTransportError):
                    budget.end_attempt(estimated_input, max_output_tokens)
                    raise
                budget.add_unknown_usage(estimated_input, max_output_tokens)
                trace.append({
                    "event": "provider",
                    "stage": stage,
                    "task_id": task_id,
                    "accepted": False,
                    "error": exc.code,
                    "retryable": exc.retryable,
                    "usage_unknown": True,
                    "request": request,
                    "estimated_input_tokens": estimated_input,
                    "reserved_output_tokens": max_output_tokens,
                    "latency_seconds": round(perf_counter() - started, 6),
                })
                if exc.retryable and retries_left > 0:
                    retries_left -= 1
                    # Back off before asking a throttled or timed-out service again, within the deadline.
                    delay = BACKOFF_SECONDS[min(transport_retries, len(BACKOFF_SECONDS) - 1)]
                    transport_retries += 1
                    delay = min(delay, max(0.0, budget.deadline - budget.clock() - 1.0))
                    if delay > 0:
                        (self.sleep or _default_sleep)(delay)
                    if retry_prompt is not None:
                        system, current_user = retry_prompt
                    elif as_json and exc.code == "aws_timeout":
                        # Ask for a smaller reply on the retry of a timed-out analysis call.
                        max_output_tokens = max(512, max_output_tokens // 2)
                        current_user = user + "\n\nThe previous request timed out. Return fewer findings with shorter claims."
                    continue
                budget.errors.append(exc.code)
                return partial
            text, stop = _message_text(response if isinstance(response, dict) else {})
            usage = _usage(response)
            if usage is None:
                budget.add_unknown_usage(estimated_input, max_output_tokens)
            else:
                overrun = budget.add_usage(*usage, estimated_input=estimated_input, reserved_output=max_output_tokens)
                budget.record_call(usage[1], budget.clock() - clock_started)
            if as_json:
                try:
                    parsed = parse_json_object(text) if stop == "end_turn" else None
                    if parsed is not None and stage in {"investigate", "aggregate"} and not isinstance(parsed.get("findings"), list):
                        parsed = None
                except ValueError:
                    parsed = None
            else:
                parsed = TextCompletion(text.strip()) if text.strip() and stop == "end_turn" else None
                if stop == "max_tokens" and text.strip() and (partial is None or len(text.strip()) > len(partial.text)):
                    partial = TextCompletion(text.strip(), truncated=True)
            accepted = parsed is not None
            trace.append({
                "event": "provider",
                "stage": stage,
                "task_id": task_id,
                "accepted": accepted,
                "stop_reason": stop,
                "input_tokens": usage[0] if usage is not None else None,
                "output_tokens": usage[1] if usage is not None else None,
                "usage_unknown": usage is None,
                "estimated_input_tokens": estimated_input,
                "reserved_output_tokens": max_output_tokens,
                **(overrun if usage is not None else {}),
                "request": request,
                "response_text": sanitize_trace_text(text),
                "latency_seconds": round(perf_counter() - started, 6),
            })
            if accepted:
                return parsed
            if retries_left > 0:
                retries_left -= 1
                if retry_prompt is not None:
                    system, current_user = retry_prompt
                    continue
                if not as_json:
                    note = "Rewrite a complete answer within this output limit. Prioritize the direct comparison and representative cited examples. Use shorter bullets."
                elif stop == "max_tokens":
                    note = "The previous response was cut off. Return one complete JSON object. Use fewer findings, shorter claims, and only one essential follow-up."
                else:
                    note = "The previous response was not a JSON object. Return one JSON object and nothing else."
                current_user = user + "\n\n" + note
                continue
            error = "invalid_model_json" if as_json else "empty_model_text"
            budget.errors.append("truncated_model_output" if stop == "max_tokens" else error)
            return partial


def _trace_request(model_name: str, system: str, user: str, max_output_tokens: int) -> dict:
    return {
        "model": model_name,
        "system": sanitize_trace_text(system),
        "user": sanitize_trace_text(user),
        "max_tokens": max_output_tokens,
        "temperature": 0,
    }


def _transport_error(error: Any) -> ProviderTransportError:
    code = ""
    response = getattr(error, "response", None)
    if isinstance(response, dict):
        code = str(response.get("Error", {}).get("Code") or "")
    if code in {"ThrottlingException", "TooManyRequestsException", "ServiceUnavailableException",
                "InternalServerException", "ModelNotReadyException"}:
        return ProviderTransportError("aws_throttled" if "Throttl" in code or "TooMany" in code else "aws_unavailable",
                                      retryable=True)
    if code in {"ExpiredToken", "ExpiredTokenException", "UnrecognizedClientException",
                "InvalidClientTokenId", "AccessDeniedException", "UnauthorizedException"}:
        return ProviderTransportError("aws_authentication")
    if code in {"ValidationException", "ResourceNotFoundException"}:
        return ProviderTransportError("aws_configuration")
    if code in {"ModelTimeoutException", "RequestTimeout", "RequestTimeoutException"}:
        return ProviderTransportError("aws_timeout", retryable=True)
    return ProviderTransportError("aws_request_failed")


class BedrockConverseTransport:
    """Claude Sonnet on Amazon Bedrock Converse. Constructing it does not send a request."""

    def __init__(self, session: Any, region: str, model_id: str):
        self._session = session
        self._region = region
        self.model_id = model_id

    @classmethod
    def from_env(cls, model_id: str | None = None, region: str | None = None) -> BedrockConverseTransport:
        import os

        import boto3
        from botocore.exceptions import BotoCoreError

        model_id = model_id or os.getenv("BEDROCK_MODEL_ID")
        if not model_id:
            raise ValueError("Set BEDROCK_MODEL_ID to a Claude Sonnet 4.5 model or inference profile.")
        try:
            session = boto3.Session()
        except BotoCoreError as exc:
            raise ValueError("Could not load AWS configuration.") from exc
        region = (
            region
            or os.getenv("BEDROCK_REGION")
            or os.getenv("AWS_REGION")
            or os.getenv("AWS_DEFAULT_REGION")
            or session.region_name
        )
        if not region:
            raise ValueError("Set BEDROCK_REGION or AWS_REGION.")
        return cls(session, region, model_id)

    def send(self, payload: dict, *, timeout_seconds: float) -> dict:
        from contextlib import closing

        from botocore.config import Config
        from botocore.exceptions import (
            BotoCoreError,
            ClientError,
            ConnectTimeoutError,
            NoCredentialsError,
            ReadTimeoutError,
        )

        body = dict(payload)
        body["modelId"] = self.model_id
        config = Config(
            connect_timeout=min(5.0, timeout_seconds / 4),
            read_timeout=timeout_seconds - min(5.0, timeout_seconds / 4),
            retries={"mode": "standard", "total_max_attempts": 1},
        )
        try:
            with closing(self._session.client("bedrock-runtime", region_name=self._region, config=config)) as client:
                return client.converse(**body)
        except ClientError as exc:
            raise _transport_error(exc) from None
        except NoCredentialsError:
            raise ProviderTransportError("aws_authentication") from None
        except ConnectTimeoutError:
            raise ProviderTransportError("aws_timeout", retryable=True) from None
        except ReadTimeoutError:
            raise ProviderTransportError("aws_timeout", retryable=True) from None
        except BotoCoreError:
            raise ProviderTransportError("aws_transport_failed") from None
