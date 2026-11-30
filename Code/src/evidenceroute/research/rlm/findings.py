"""Findings, provenance copies, and checked arithmetic.

Provenance is taken from the chunk record. The model supplies a claim and
chunk ids only.
"""

from __future__ import annotations

import math
import re
from dataclasses import dataclass

from evidenceroute.schemas import Chunk

_OPS = {"add", "subtract", "multiply", "divide"}


@dataclass(frozen=True)
class Finding:
    claim: str
    evidence: tuple[Chunk, ...]
    uncertainty: str | None = None

    def key(self) -> tuple:
        claim = " ".join(self.claim.lower().split())
        return claim, tuple(sorted(chunk.chunk_id for chunk in self.evidence))


@dataclass(frozen=True)
class ModelPayload:
    findings: list
    follow_ups: list
    unresolved: tuple[str, ...]
    calculations: list
    answer: str | None


def parse_payload(data: dict | None) -> ModelPayload:
    source = data if isinstance(data, dict) else {}
    unresolved = []
    raw_unresolved = source.get("unresolved")
    if isinstance(raw_unresolved, list):
        for item in raw_unresolved:
            text = " ".join(str(item).split())
            if text:
                unresolved.append(text)
    answer = source.get("answer")
    answer_text = answer.strip() if isinstance(answer, str) and answer.strip() else None
    return ModelPayload(
        findings=source.get("findings") if isinstance(source.get("findings"), list) else [],
        follow_ups=source.get("follow_ups") if isinstance(source.get("follow_ups"), list) else [],
        unresolved=tuple(unresolved),
        calculations=source.get("calculations") if isinstance(source.get("calculations"), list) else [],
        answer=answer_text,
    )


def findings_from_payload(payload: ModelPayload, allowed: dict[str, Chunk]) -> tuple[list[Finding], list[str]]:
    """Accept claims whose evidence was delivered. Invalid references are reported, not silently dropped."""

    findings = []
    problems = []
    for item in payload.findings:
        if not isinstance(item, dict):
            continue
        claim = " ".join(str(item.get("claim") or "").split())
        raw_uncertainty = item.get("uncertainty")
        uncertainty = " ".join(str(raw_uncertainty).split()) if raw_uncertainty else None
        evidence: list[Chunk] = []
        invalid: list[str] = []
        raw_ids = item.get("evidence_ids")
        if isinstance(raw_ids, list):
            for raw in raw_ids:
                ident = str(raw).strip()
                if not ident:
                    continue
                chunk = allowed.get(ident)
                if chunk is not None and all(existing.chunk_id != ident for existing in evidence):
                    evidence.append(chunk)
                elif ident not in invalid:
                    invalid.append(ident)
        if not claim:
            continue
        if not evidence:
            if invalid:
                problems.append(f"Omitted a finding whose evidence was not delivered: {claim[:160]}")
            continue
        if invalid:
            note = "Some cited evidence was not in the delivered passages."
            uncertainty = f"{uncertainty} {note}".strip() if uncertainty else note
            problems.append("Qualified a finding after removing unavailable evidence ids: " + ", ".join(invalid))
        findings.append(Finding(claim, tuple(evidence), uncertainty or None))
    return dedupe(findings), problems


def dedupe(findings: list[Finding]) -> list[Finding]:
    """Collapse the same claim with the same chunk ids. Distinct filings stay distinct."""

    seen = set()
    kept = []
    for finding in findings:
        marker = finding.key()
        if marker in seen:
            continue
        seen.add(marker)
        kept.append(finding)
    return kept


def finding_record(finding: Finding) -> dict:
    return {
        "claim": finding.claim,
        "uncertainty": finding.uncertainty,
        "evidence": [evidence_record(chunk) for chunk in finding.evidence],
    }


def evidence_record(chunk: Chunk) -> dict:
    return {
        "chunk_id": chunk.chunk_id,
        "document_id": chunk.document_id,
        "section_id": chunk.section_id,
        "section_name": chunk.section_name,
        "company_name": chunk.company_name,
        "ticker": chunk.ticker,
        "fiscal_year": chunk.fiscal_year,
        "source_url": chunk.source_url,
        "char_start": chunk.char_start,
        "char_end": chunk.char_end,
    }


def excerpt(text: str, limit: int = 320) -> str:
    collapsed = " ".join(text.split())
    if len(collapsed) <= limit:
        return collapsed
    return collapsed[:limit].rstrip() + "..."


def check_calculation(raw: dict, chunks: dict[str, Chunk]) -> tuple[bool, str]:
    """Accept a calculation whose operands appear in the cited chunks and whose arithmetic holds."""

    if not isinstance(raw, dict):
        return False, "malformed"
    op = str(raw.get("op") or "").strip().lower()
    if op not in _OPS:
        return False, "unknown_operation"
    operands = raw.get("operands")
    if not isinstance(operands, list) or len(operands) < 2:
        return False, "operands"
    if op in {"subtract", "divide"} and len(operands) != 2:
        return False, "operands"
    parsed = []
    for operand in operands:
        if not isinstance(operand, dict):
            return False, "operands"
        value = _number(operand.get("value"))
        ident = str(operand.get("evidence_id") or "").strip()
        unit = " ".join(str(operand.get("unit") or "").split())
        chunk = chunks.get(ident)
        if value is None or chunk is None or not unit:
            return False, "operand"
        if not number_in_text(value, chunk.text):
            return False, "operand_not_in_passage"
        parsed.append((value, unit, ident))
    result = _number(raw.get("result"))
    result_unit = " ".join(str(raw.get("result_unit") or "").split())
    if result is None or not result_unit:
        return False, "result"
    if op in {"add", "subtract"}:
        units = {_unit(unit) for _, unit, _ in parsed}
        if len(units) != 1 or _unit(result_unit) not in units:
            return False, "unit"
    try:
        expected = _apply(op, [value for value, _, _ in parsed])
    except ZeroDivisionError:
        return False, "divide_by_zero"
    if not _close(expected, result):
        return False, "arithmetic"
    return True, "ok"


def number_in_text(value: float, text: str) -> bool:
    forms = set()
    if abs(value - round(value)) < 1e-6:
        whole = int(round(value))
        forms.add(str(whole))
        forms.add(f"{whole:,}")
    else:
        raw = f"{value:.6f}".rstrip("0").rstrip(".")
        forms.add(raw)
        if "." in raw:
            whole, fraction = raw.split(".", 1)
            forms.add(f"{int(whole):,}.{fraction}")
    for form in forms:
        # A sentence period may follow the number. A decimal point may not.
        pattern = rf"(?<![\d.]){re.escape(form)}(?![\d.])|(?<![\d.]){re.escape(form)}(?=\.(?!\d))"
        if re.search(pattern, text):
            return True
    return False


def _number(value):
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    if isinstance(value, float) and not math.isfinite(value):
        return None
    return float(value)


def _unit(value: str) -> str:
    return re.sub(r"\s+", " ", value.strip().lower())


def _apply(op: str, values: list[float]) -> float:
    if op == "add":
        return float(sum(values))
    if op == "subtract":
        return values[0] - values[1]
    if op == "multiply":
        product = 1.0
        for value in values:
            product *= value
        return product
    if values[1] == 0:
        raise ZeroDivisionError
    return values[0] / values[1]


def _close(left: float, right: float) -> bool:
    scale = max(abs(left), abs(right), 1.0)
    return abs(left - right) <= max(1e-6, 1e-4 * scale)
