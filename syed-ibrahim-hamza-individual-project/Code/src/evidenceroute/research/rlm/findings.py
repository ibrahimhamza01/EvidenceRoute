"""Findings, provenance copies, and checked arithmetic.

Provenance is taken from the chunk record. The model supplies a claim,
chunk IDs and any arithmetic needed to support the claim.
"""

from __future__ import annotations

import math
import re
from collections.abc import Iterable
from dataclasses import dataclass

from evidenceroute.schemas import Chunk

_OPS = {"add", "subtract", "multiply", "divide"}
_EVIDENCE_ID = re.compile(r"(?:\[chunk:([^\[\]\s]+)\]|chunk:([^\[\]\s]+)|([^\[\]\s:]+))", re.IGNORECASE)
_ALIAS_MENTION = re.compile(r"\[(?:chunk:)?(E\d+)\]|\b(E\d+)\b")
REJECTED_CALCULATION = "Omitted a finding with a rejected calculation"


def normalize_evidence_id(raw: object) -> str:
    match = _EVIDENCE_ID.fullmatch(raw.strip()) if isinstance(raw, str) else None
    return next(ident for ident in match.groups() if ident is not None) if match else ""


def evidence_aliases(chunk_ids: Iterable[str]) -> dict[str, str]:
    """Assign short references in the evidence order for this call only."""

    return {f"E{index}": ident for index, ident in enumerate(dict.fromkeys(chunk_ids), 1)}


def resolve_evidence_id(raw: object, aliases: dict[str, str] | None) -> str:
    ident = normalize_evidence_id(raw)
    return aliases.get(ident, ident) if aliases else ident


@dataclass(frozen=True)
class Finding:
    claim: str
    evidence: tuple[Chunk, ...]
    uncertainty: str | None = None
    calculation: dict | None = None
    note: str | None = None
    value: dict | None = None

    def key(self) -> tuple:
        claim = " ".join(self.claim.lower().split())
        return claim, tuple(sorted(chunk.chunk_id for chunk in self.evidence))


@dataclass(frozen=True)
class ModelPayload:
    findings: list
    follow_ups: list
    unresolved: tuple[str, ...]


def parse_payload(data: dict | None) -> ModelPayload:
    source = data if isinstance(data, dict) else {}
    unresolved = []
    raw_unresolved = source.get("unresolved")
    if isinstance(raw_unresolved, list):
        for item in raw_unresolved:
            text = " ".join(str(item).split())
            if text:
                unresolved.append(text)
    return ModelPayload(
        findings=source.get("findings") if isinstance(source.get("findings"), list) else [],
        follow_ups=source.get("follow_ups") if isinstance(source.get("follow_ups"), list) else [],
        unresolved=tuple(unresolved),
    )


def findings_from_payload(
    payload: ModelPayload, allowed: dict[str, Chunk], *,
    aliases: dict[str, str] | None = None,
    rejected_results: dict[str, set[float]] | None = None,
    corrections: dict[str, list[set[str]]] | None = None,
) -> tuple[list[Finding], list[str]]:
    """Accept claims whose evidence was delivered. Invalid references are reported, not silently dropped."""

    findings = []
    problems = []
    for item in payload.findings:
        if not isinstance(item, dict):
            continue
        claim = " ".join(str(item.get("claim") or "").split())
        raw_uncertainty = item.get("uncertainty")
        uncertainty = (" ".join(str(raw_uncertainty).split()) or None) if raw_uncertainty else None
        if uncertainty and aliases:
            uncertainty = _label_uncertainty_sources(uncertainty, aliases, allowed)
        evidence: dict[str, Chunk] = {}
        invalid: list[str] = []
        raw_ids = item.get("evidence_ids")
        if isinstance(raw_ids, list):
            for raw in raw_ids:
                ident = resolve_evidence_id(raw, aliases)
                chunk = allowed.get(ident)
                if chunk is not None:
                    evidence[ident] = chunk
                elif raw and str(raw) not in invalid:
                    invalid.append(str(raw))
        if not claim:
            continue
        calculation = item.get("calculation")
        if calculation is not None:
            ok, reason = check_calculation(calculation, allowed, aliases=aliases)
            if ok and (uncertainty or invalid):
                ok, reason = False, "uncertain_evidence"
            if not ok:
                problems.append(f"{REJECTED_CALCULATION} ({reason}): {claim[:160]}")
                value = _number(calculation.get("result")) if isinstance(calculation, dict) else None
                if value is not None and rejected_results is not None:
                    operands = calculation.get("operands")
                    ids = set(evidence)
                    if isinstance(operands, list):
                        ids.update(resolve_evidence_id(op.get("evidence_id"), aliases) for op in operands if isinstance(op, dict))
                    for ident in ids & allowed.keys():
                        rejected_results.setdefault(ident, set()).add(value)
                continue
            calculation = {
                **calculation,
                "op": calculation["op"].strip().lower(),
                "operands": [
                    {**operand, "evidence_id": resolve_evidence_id(operand["evidence_id"], aliases)}
                    for operand in calculation["operands"]
                ],
            }
            for operand in calculation["operands"]:
                ident = operand["evidence_id"]
                evidence[ident] = allowed[ident]
        if invalid:
            problems.append("Omitted a claim citing unavailable evidence: " + ", ".join(invalid))
            continue
        if not evidence:
            problems.append(f"Omitted an uncited claim: {claim[:160]}")
            continue
        findings.append(Finding(claim, tuple(evidence.values()), uncertainty or None, calculation,
                                value=sanitize_value(item.get("value"))))
        replacements = item.get("replaces")
        if corrections is not None and not uncertainty and isinstance(replacements, list):
            for ref in replacements:
                if isinstance(ref, str):
                    corrections.setdefault(ref, []).append(set(evidence))
    return dedupe(findings), problems


def sanitize_value(raw) -> dict | None:
    """Keep the documented fields of a model-supplied value. The host validates them later."""

    if not isinstance(raw, dict):
        return None
    return {key: raw.get(key) for key in ("metric", "number", "unit", "as_of", "quote", "evidence_id")}


def _label_uncertainty_sources(note: str, aliases: dict[str, str], allowed: dict[str, Chunk]) -> str:
    def label(match: re.Match) -> str:
        chunk = allowed.get(aliases.get(match[1] or match[2], ""))
        if chunk is None:
            return match[0]
        return f"the {chunk.ticker} FY{chunk.fiscal_year} {chunk.section_id} excerpt"

    return _ALIAS_MENTION.sub(label, note)


def working_text(finding: Finding) -> str:
    """Carry a flagged uncertainty forward without passing along the draft assertion."""

    return f"Evidence limitation (draft claim withheld): {finding.uncertainty}" if finding.uncertainty else finding.claim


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
    record = {
        "claim": finding.claim,
        "uncertainty": finding.uncertainty,
        "evidence": [evidence_record(chunk) for chunk in finding.evidence],
    }
    if finding.note:
        record["note"] = finding.note
    if finding.calculation is not None:
        record["calculation"] = finding.calculation
    return record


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


def check_calculation(
    raw: dict, chunks: dict[str, Chunk], *, aliases: dict[str, str] | None = None,
) -> tuple[bool, str]:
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
        ident = resolve_evidence_id(operand.get("evidence_id"), aliases)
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
        pattern = rf"(?<![\d.])(?<!\d,){re.escape(form)}(?!\d|[.,]\d)"
        if re.search(pattern, text):
            return True
    return False


def _number(value):
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    try:
        number = float(value)
    except OverflowError:
        return None
    return number if math.isfinite(number) else None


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
    if not math.isfinite(left):
        return False
    scale = max(abs(left), abs(right), 1.0)
    return abs(left - right) <= max(1e-6, 1e-4 * scale)
