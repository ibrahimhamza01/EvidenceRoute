"""Write a JSON report and a JSONL trace without losing an in-memory result."""

from __future__ import annotations

import json
from pathlib import Path


def write_json(path: str | Path, payload: dict) -> str | None:
    """Return an error string when the file cannot be written."""

    return _write(Path(path), json.dumps(payload, indent=2, ensure_ascii=False) + "\n")


def write_jsonl(path: str | Path, events: list[dict]) -> str | None:
    lines = [json.dumps(event, ensure_ascii=False) for event in events]
    return _write(Path(path), "\n".join(lines) + ("\n" if lines else ""))


def _write(path: Path, text: str) -> str | None:
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        temporary = path.with_suffix(path.suffix + ".tmp")
        temporary.write_text(text, encoding="utf-8")
        temporary.replace(path)
    except OSError as exc:
        return f"{type(exc).__name__}: {exc}"
    return None
