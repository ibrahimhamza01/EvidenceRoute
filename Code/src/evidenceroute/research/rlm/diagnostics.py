"""Opt-in local trace of one research run.

Disabled unless ``EVIDENCEROUTE_RLM_TRACE`` is ``1``. Files stay under
``EVIDENCEROUTE_RLM_TRACE_DIR`` (default ``.rlm-traces``) and are gitignored.
Credentials, headers, and environment secrets are not recorded.
"""

from __future__ import annotations

import json
import os
import re
from pathlib import Path


_ENABLED = {"1", "true", "yes", "on"}
# Usage counters such as output_tokens must remain. Drop credential-shaped keys only.
_SECRET = re.compile(
    r"(authorization|api[_-]?key|secret|password|credential|bearer|aws_|session[_-]?token|(^|_)token$)",
    re.I,
)
_LIMIT = 2_000_000
_TEXT = 8_000


def enabled() -> bool:
    return os.environ.get("EVIDENCEROUTE_RLM_TRACE", "").strip().lower() in _ENABLED


def _directory() -> Path:
    return Path(os.environ.get("EVIDENCEROUTE_RLM_TRACE_DIR", ".rlm-traces"))


def _scrub(value, depth: int = 0):
    if depth > 8:
        return None
    if isinstance(value, str):
        return value[:_TEXT]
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
        return [_scrub(item, depth + 1) for item in list(value)[:40]]
    return str(value)[:_TEXT]


def trace_event(stage: str, payload: dict) -> None:
    """Append one JSON object. Failures are ignored so research can continue."""
    if not enabled():
        return
    try:
        directory = _directory()
        directory.mkdir(parents=True, exist_ok=True)
        path = directory / "research-trace.jsonl"
        if path.exists() and path.stat().st_size > _LIMIT:
            return
        record = {"stage": stage, **_scrub(payload)}
        with path.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(record, default=str) + "\n")
    except Exception:
        return
