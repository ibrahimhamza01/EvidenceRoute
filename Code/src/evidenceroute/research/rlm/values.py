"""Host validation and ordering of reported figures for ranking and threshold questions.

The model may attach a ``value`` to a finding. The host accepts it only when the quote appears in the cited
passage and the number agrees with the quote. The host then orders the validated values itself.
"""

from __future__ import annotations

import re
from collections.abc import Sequence

from evidenceroute.research.rlm.findings import number_in_text, resolve_evidence_id
from evidenceroute.schemas import Chunk, Filing

SCALES = {"thousand": 1e3, "million": 1e6, "billion": 1e9}
_LITERAL = re.compile(r"(?<![\w.])(\d+(?:,\d{3})*(?:\.\d+)?)(?:\s*(thousand|million|billion)s?\b)?", re.IGNORECASE)
_ASCENDING = re.compile(r"\b(?:lowest|smallest|fewest|least|minimum|fewer|smaller)\b", re.IGNORECASE)


def _squash(text: str) -> str:
    return " ".join(str(text).split())


def _as_number(raw) -> float | None:
    if isinstance(raw, bool):
        return None
    if isinstance(raw, (int, float)):
        return float(raw)
    if isinstance(raw, str):
        try:
            return float(raw.replace(",", "").strip())
        except ValueError:
            return None
    return None


def _unit_scale(unit: str) -> float:
    for word in re.findall(r"[a-z]+", unit.lower()):
        for name, factor in SCALES.items():
            if word in (name, name + "s"):
                return factor
    return 1.0


def validate_value(raw: dict, allowed: dict[str, Chunk], aliases: dict[str, str] | None) -> tuple[dict | None, str]:
    """Return the checked value record, or None with the reason it was dropped."""

    number = _as_number(raw.get("number"))
    quote = _squash(raw.get("quote") or "")
    unit = _squash(raw.get("unit") or "")
    chunk = allowed.get(resolve_evidence_id(raw.get("evidence_id"), aliases))
    if number is None or not quote:
        return None, "missing_number_or_quote"
    if chunk is None:
        return None, "evidence_not_delivered"
    declared = _unit_scale(unit)

    def find(text: str) -> tuple[float, str] | str:
        """The figure in ``text`` that equals ``number`` at the declared scale, or the reason it is not there."""

        reason = "number_not_in_quote"
        for match in _LITERAL.finditer(text):
            literal = float(match[1].replace(",", ""))
            scale = SCALES[match[2].lower()] if match[2] else 1.0
            if number_in_text(number, match[1]) or abs(number - literal) <= 1e-9 * max(1.0, abs(literal)):
                if declared not in (1.0, scale):
                    reason = "scale_mismatch"  # the unit claims a scale the text does not state
                    continue
                return literal * scale, match[0].strip()
            if scale > 1 and abs(number - literal * scale) <= 1e-9 * abs(number) and declared in (1.0, scale):
                return number, match[0].strip()  # the model wrote the number out in full
        return reason

    found = find(quote)
    if isinstance(found, str):
        return None, found
    normalized, shown = found
    # A quote the model spliced across a chunk boundary is not a substring. The figure it names must then be in
    # the cited chunk with the same scale.
    mismatch = quote not in _squash(chunk.text)
    if mismatch and isinstance(find(_squash(chunk.text)), str):
        return None, "quote_not_in_passage"
    return {
        "metric": _squash(raw.get("metric") or "")[:120], "number": number, "unit": unit[:60],
        "as_of": _squash(raw.get("as_of") or "")[:40], "quote": quote[:300], "evidence_id": chunk.chunk_id,
        "quote_mismatch": mismatch, "value": normalized, "display": _display(shown, unit), "ticker": chunk.ticker, "company_name": chunk.company_name,
        "fiscal_year": chunk.fiscal_year,
    }, "ok"


def _display(shown: str, unit: str) -> str:
    """The figure as the quote writes it, followed by the unit without its scale word."""

    words = [word for word in unit.split() if word.lower().rstrip("s") not in SCALES]
    return " ".join([shown, *words]).strip()


def ordered_rows(values: Sequence[dict], question: str) -> list[dict]:
    """One row per company (its latest period), sorted by normalized value."""

    best: dict[str, dict] = {}
    for row in values:
        current = best.get(row["ticker"])
        if current is None or row["fiscal_year"] > current["fiscal_year"]:
            best[row["ticker"]] = row
    return sorted(best.values(), key=lambda row: row["value"], reverse=not _ASCENDING.search(question))


def missing_companies(rows: Sequence[dict], filings: Sequence[Filing]) -> list[str]:
    found = {row["ticker"] for row in rows}
    names = {filing.ticker: filing.company_name for filing in filings}
    return [names[ticker] for ticker in sorted(names) if ticker not in found]


def table_markdown(rows: Sequence[dict], missing: Sequence[str], metric: str | None) -> str:
    if not rows:
        return ""
    lines = [
        f"**Host-verified values{f' ({metric})' if metric else ''}, sorted by value**", "",
        "| Company | Value | As of | Source |", "|---|---|---|---|",
    ]
    for row in rows:
        as_of = row["as_of"] or f"FY{row['fiscal_year']}"
        lines.append(f"| {row['company_name']} | {row['display']} | {as_of} | [chunk:{row['evidence_id']}] |")
    if missing:
        lines += ["", "No validated value found for: " + ", ".join(missing) + "."]
    return "\n".join(lines)


def prompt_block(rows: Sequence[dict], missing: Sequence[str]) -> str:
    """The validated ordering as plain lines for the synthesis prompt."""

    if not rows:
        return ""
    lines = [f"{index}. {row['company_name']}: {row['display']} ({row['as_of'] or 'FY' + str(row['fiscal_year'])})"
             for index, row in enumerate(rows, 1)]
    if missing:
        lines.append("No validated value: " + ", ".join(missing))
    return "\n".join(lines)
