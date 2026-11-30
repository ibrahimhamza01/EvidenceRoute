"""Opt-in local trace of one research run.

Disabled unless ``EVIDENCEROUTE_RLM_TRACE`` is ``1``. Files stay under
``EVIDENCEROUTE_RLM_TRACE_DIR`` (default ``.rlm-traces``) and are gitignored.
Credentials, headers, and environment secrets are not recorded.
"""

from __future__ import annotations

import json
import os
import re
from contextvars import ContextVar
from functools import wraps
from pathlib import Path
from uuid import uuid4


_ENABLED = {"1", "true", "yes", "on"}
# Usage counters such as output_tokens must remain. Drop credential-shaped keys only.
_SECRET = re.compile(
    r"(authorization|api[_-]?key|secret|password|credential|bearer|aws_|session[_-]?token|(^|_)token$)",
    re.I,
)
_LIMIT = 2_000_000
_TEXT = 96_000
_TRUNCATED = b'{"stage":"trace_truncated","reason":"file_size_limit"}\n'
_RUN_ID: ContextVar[str | None] = ContextVar("research_trace_run_id", default=None)


def trace_run(function):
    """Keep interpretation, discovery, collection and publication in one trace namespace."""
    @wraps(function)
    def run(*args, **kwargs):
        if _RUN_ID.get() is not None:
            return function(*args, **kwargs)
        token = _RUN_ID.set(uuid4().hex)
        try:
            return function(*args, **kwargs)
        finally:
            _RUN_ID.reset(token)
    return run


def trace_run_id() -> str:
    return _RUN_ID.get() or uuid4().hex


def enabled() -> bool:
    return os.environ.get("EVIDENCEROUTE_RLM_TRACE", "").strip().lower() in _ENABLED


def _directory() -> Path:
    return Path(os.environ.get("EVIDENCEROUTE_RLM_TRACE_DIR", ".rlm-traces"))


def _scrub(value, depth: int = 0):
    if depth > 8:
        return None
    if isinstance(value, str):
        return value if len(value) <= _TEXT else value[:_TEXT] + "\n[trace text truncated]"
    if isinstance(value, (int, float, bool)) or value is None:
        return value
    if isinstance(value, dict):
        cleaned = {}
        for key, item in list(value.items())[:80]:
            if _SECRET.search(str(key)):
                continue
            cleaned[str(key)[:120]] = _scrub(item, depth + 1)
        return cleaned
    if isinstance(value, (list, tuple)):
        return [_scrub(item, depth + 1) for item in value[:256]] + (
            [{"trace_items_omitted": len(value) - 256}] if len(value) > 256 else [])
    return str(value)[:_TEXT]


def trace_event(stage: str, payload: dict) -> None:
    """Append one JSON object. Failures are ignored so research can continue."""
    if not enabled():
        return
    try:
        directory = _directory()
        directory.mkdir(parents=True, exist_ok=True)
        path = directory / "research-trace.jsonl"
        record = {"stage": stage, "run_id": _RUN_ID.get(), **_scrub(payload)}
        encoded = (json.dumps(record, default=str) + "\n").encode("utf-8")
        size = path.stat().st_size if path.exists() else 0
        if size >= len(_TRUNCATED):
            with path.open("rb") as handle:
                handle.seek(-len(_TRUNCATED), os.SEEK_END)
                if handle.read() == _TRUNCATED:
                    return
        with path.open("ab") as handle:
            handle.write(encoded if size + len(encoded) + len(_TRUNCATED) <= _LIMIT else _TRUNCATED)
    except Exception:
        return
