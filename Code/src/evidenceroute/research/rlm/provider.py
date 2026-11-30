"""Bounded JSON and text completions with Bedrock and scripted transports."""

from __future__ import annotations

import json
import re
from time import perf_counter
from typing import Any, Protocol

from evidenceroute.research.rlm.limits import Budget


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

    return max(1, (len(system) + len(user) + 2) // 3)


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


def _usage(response: dict, system: str, user: str, text: str) -> tuple[int, int, bool]:
    usage = response.get("usage") if isinstance(response, dict) else None
    if isinstance(usage, dict):
        incoming = usage.get("inputTokens", usage.get("input_tokens"))
        outgoing = usage.get("outputTokens", usage.get("output_tokens"))
        if isinstance(incoming, int) and isinstance(outgoing, int) and incoming >= 0 and outgoing >= 0:
            return incoming, outgoing, False
    return max(1, (len(system) + len(user)) // 4), max(1, len(text) // 4), True


def parse_json_object(text: str) -> dict:
    """Parse one JSON object, ignoring a surrounding fence or a short preamble."""

    cleaned = text.strip()
    cleaned = re.sub(r"^```(?:json)?\s*", "", cleaned)
    cleaned = re.sub(r"\s*```$", "", cleaned)
    try:
        value = json.loads(cleaned)
    except json.JSONDecodeError:
        start = cleaned.find("{")
        end = cleaned.rfind("}")
        if start < 0 or end <= start:
            raise ValueError("model output is not a JSON object")
        try:
            value = json.loads(cleaned[start:end + 1])
        except json.JSONDecodeError as exc:
            raise ValueError("model output is not a JSON object") from exc
    if not isinstance(value, dict):
        raise ValueError("model output is not a JSON object")
    return value


class JsonClient:
    """Share budget, retry and trace handling between JSON and text stages."""

    def __init__(self, transport: Transport, model_name: str):
        self.transport = transport
        self.model_name = model_name

    def complete_json(self, **kwargs) -> dict | None:
        return self._complete(as_json=True, **kwargs)

    def complete_text(self, **kwargs) -> str | None:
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
        reserve_final: bool = False,
    ) -> dict | str | None:
        retries_left = budget.limits.max_retries
        current_user = user
        while True:
            estimated_input = estimate_input_tokens(system, current_user)
            timeout = budget.begin_provider_attempt(
                estimated_input, max_output_tokens, reserve_final=reserve_final,
            )
            started = perf_counter()
            request = _trace_request(self.model_name, system, current_user, max_output_tokens)
            try:
                response = self.transport.send(
                    _payload(self.model_name, system, current_user, max_output_tokens),
                    timeout_seconds=timeout,
                )
            except ProviderTransportError as exc:
                trace.append({
                    "event": "provider",
                    "stage": stage,
                    "task_id": task_id,
                    "accepted": False,
                    "error": exc.code,
                    "retryable": exc.retryable,
                    "request": request,
                    "estimated_input_tokens": estimated_input,
                    "reserved_output_tokens": max_output_tokens,
                    "latency_seconds": round(perf_counter() - started, 6),
                })
                if exc.retryable and retries_left > 0:
                    retries_left -= 1
                    continue
                budget.errors.append(exc.code)
                return None
            text, stop = _message_text(response if isinstance(response, dict) else {})
            incoming, outgoing, estimated = _usage(
                response if isinstance(response, dict) else {}, system, current_user, text,
            )
            overrun = budget.add_usage(
                incoming,
                outgoing,
                estimated=estimated,
                estimated_input=estimated_input,
                reserved_output=max_output_tokens,
            )
            if as_json:
                try:
                    parsed = parse_json_object(text)
                except ValueError:
                    parsed = None
            else:
                parsed = text.strip() if text.strip() and stop != "max_tokens" else None
            accepted = parsed is not None
            trace.append({
                "event": "provider",
                "stage": stage,
                "task_id": task_id,
                "accepted": accepted,
                "stop_reason": stop,
                "input_tokens": incoming,
                "output_tokens": outgoing,
                "usage_estimated": estimated,
                "estimated_input_tokens": estimated_input,
                "reserved_output_tokens": max_output_tokens,
                "input_over_estimate": overrun["input_over_estimate"],
                "output_over_reserve": overrun["output_over_reserve"],
                "cap_overrun": overrun["cap_overrun"],
                "request": request,
                "response_text": sanitize_trace_text(text),
                "latency_seconds": round(perf_counter() - started, 6),
            })
            if accepted:
                return parsed
            if retries_left > 0:
                retries_left -= 1
                if not as_json:
                    note = "Return a short, complete, cited Markdown answer."
                elif stop == "max_tokens":
                    note = "The previous response was cut off. Return one complete JSON object only, shorter if needed."
                else:
                    note = "The previous response was not a JSON object. Return one JSON object and nothing else."
                current_user = user + "\n\n" + note
                continue
            error = "invalid_model_json" if as_json else "empty_model_text"
            budget.errors.append("truncated_model_output" if stop == "max_tokens" else error)
            return None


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
            connect_timeout=timeout_seconds,
            read_timeout=timeout_seconds,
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
