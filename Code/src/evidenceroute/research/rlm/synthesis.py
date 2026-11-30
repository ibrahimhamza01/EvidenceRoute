"""Bound generic root conclusions to selected, single-section findings."""

from __future__ import annotations

import re
from collections.abc import Iterable, Mapping, Sequence
from decimal import Decimal
from typing import Annotated, Literal

from pydantic import ConfigDict, Field, ValidationError

from evidenceroute.research.rlm.coverage import CoverageReport, SectionTarget
from evidenceroute.research.rlm.findings import (
    BoundRequirementAssessment,
    Finding, FindingValidationIssue, _MONEY_SCALE, evidence_passages, finding_schema_issues, present_supported_text, quantities,
    unsupported_amount, unsupported_assertion,
)
from evidenceroute.research.rlm.tools import FiscalYear, Identifier, StrictInput

AnswerDisposition = Literal["answered", "partial", "insufficient_evidence"]
Note = Annotated[str, Field(min_length=1, max_length=400)]
ABSTENTION = "The reviewed evidence is insufficient to answer the question."


class SourceOperand(StrictInput):
    model_config = ConfigDict(frozen=True)
    ticker: Identifier
    filing_year: FiscalYear
    section_id: Identifier | None = Field(description="Null allows any authorized section in this filing.")
    period_text: Note | None = Field(
        default=None,
        description="Leave null unless the question names this period and the bound finding contains that exact text.",
    )


class DraftBinding(SourceOperand):
    section_id: Identifier
    ref: str = Field(
        pattern=r"^(s[1-8]|d[1-9][0-9]{0,8})$",
        description="Acknowledged alias dN or sN from the delivered finding. Do not send finding_id.",
    )


class BoundOperand(SourceOperand):
    section_id: Identifier
    finding_id: Identifier


class Assessment(StrictInput):
    model_config = ConfigDict(frozen=True)
    statement: str = Field(
        min_length=1, max_length=1200,
        description="Answer directly in a few short sentences, at most 1200 characters. Avoid repeating findings.",
    )
    disposition: AnswerDisposition = Field(description="Investigator assessment of the requested answer within this root's scope.")
    qualification: str | None = Field(
        default=None, min_length=1, max_length=600,
        description="Optional caveat in at most 600 characters. Omit it when the statement is enough.",
    )


class ConclusionDraft(Assessment):
    bindings: list[DraftBinding] = Field(
        max_length=8,
        description="Bind each required source to a different acknowledged finding. Use one binding for a single-source "
                    "answer. With insufficient_evidence, cite any useful reviewed passages or leave bindings empty.",
    )


class DifferenceValue(StrictInput):
    finding_id: Identifier
    value: Annotated[str, Field(min_length=1, max_length=100)]
    period: str | None = Field(default=None, min_length=1, max_length=60)


class BoundDifference(StrictInput):
    left: DifferenceValue
    right: DifferenceValue


def measurement_matches(value: str, excerpt: str):
    """Find an exact measurement literal without accepting a truncated number or unit."""
    pattern = (r"(?<![\w.,$+(−-])(?P<approx>(?:approximately|about|roughly)\s+)?"
               + re.escape(value) + r"(?![\w]|[.,]\d|\s+(?:thousand|million|billion|trillion)\b)")
    return (match for match in re.finditer(pattern, excerpt, re.I) if match[0].endswith(value))



def difference_statement(difference: BoundDifference, available: Mapping[str, Finding]) -> str:
    """Subtract two explicitly cited, compatible measurements using Decimal."""
    def measurement(operand: DifferenceValue):
        finding = available.get(operand.finding_id)
        if (not finding or finding.analysis_status != "analyzed" or finding.conflict
                or not finding.evidence or any(not item.span_id for item in finding.evidence)):
            raise ValueError("invalid_difference")
        literal = operand.value
        from evidenceroute.research.rlm.obligations import text_has_period

        excerpts = (item.quote for item in finding.evidence) if operand.period else evidence_passages(finding.evidence)
        matches = [match for excerpt in excerpts
                   if operand.period is None or text_has_period(operand.period, excerpt)
                   for match in measurement_matches(literal, excerpt)]
        if not matches:
            raise ValueError("invalid_difference")
        typed = re.fullmatch(
            r"(?:US\$|\$|USD)\s*[\d,.]+(?:\s+(?:thousand|million|billion|trillion))?"
            r"|[\d,.]+\s*(?:%|percent|percentage points?)", literal, re.I,
        )
        unit = ""
        if typed:
            values = quantities(literal)
            if len(values) != 1:
                raise ValueError("invalid_difference")
            kind, value = next(iter(values))
        else:
            count = re.fullmatch(
                r"(\d[\d,]*(?:\.\d+)?) (?:(thousand|million|billion|trillion) )?([a-z][a-z -]*)",
                literal, re.I,
            )
            if not count:
                raise ValueError("invalid_difference")
            kind, unit = "count", count[3].casefold()
            value = Decimal(count[1].replace(",", "")) * _MONEY_SCALE.get((count[2] or "").casefold(), 1)
        source = finding.evidence[0].source
        return (kind, unit), value, (source.ticker, operand.period or f"FY{source.fiscal_year}"), any(
            match["approx"] for match in matches
        )

    unit, left, first, left_approx = measurement(difference.left)
    other_unit, right, second, right_approx = measurement(difference.right)
    if first == second or unit != other_unit or bool(difference.left.period) != bool(difference.right.period):
        raise ValueError("invalid_difference")
    kind, count_unit = unit
    amount = f"{abs(left - right):,f}"
    if "." in amount:
        amount = amount.rstrip("0").rstrip(".")
    label = {"currency": f"${amount}", "rate": f"{amount} percentage points",
             "points": f"{amount} percentage points", "count": f"{amount} {count_unit}"}[kind]
    higher, lower = (first, second) if left >= right else (second, first)
    approximate = left_approx or right_approx
    if left == right:
        equality = "approximately equal" if approximate else "equal"
        return f"The reported values for {first[0]} ({first[1]}) and {second[0]} ({second[1]}) were {equality}."
    prefix = "about " if approximate else ""
    return (f"The reported value for {higher[0]} ({higher[1]}) was {prefix}{label} higher "
            f"than for {lower[0]} ({lower[1]}).")


def conclusion_base_statement(record: "Conclusion", available: Mapping[str, Finding]) -> str:
    if record.difference is None:
        return record.statement
    ids = {binding.finding_id for binding in record.bindings}
    if {record.difference.left.finding_id, record.difference.right.finding_id} - ids:
        raise ValueError("invalid_difference")
    suffix = " " + difference_statement(record.difference, available)
    if not record.statement.endswith(suffix) or len(record.statement) <= len(suffix):
        raise ValueError("invalid_difference")
    return record.statement[:-len(suffix)]


class Conclusion(Assessment):
    semantic_status: Literal["unverified"] = "unverified"
    bindings: tuple[BoundOperand, ...] = Field(max_length=8)
    difference: BoundDifference | None = None
    requirement_ids: tuple[str, ...] = ()
    requirement_assessments: tuple[BoundRequirementAssessment, ...] = Field(default=(), max_length=8)


def assign_distinct_findings(
    required: Sequence[SourceOperand], matches: Mapping[SourceOperand, Iterable[str]],
) -> dict[str, SourceOperand]:
    """Find a maximum distinct assignment, respecting candidate preference order."""
    assigned: dict[str, SourceOperand] = {}
    candidates = {operand: tuple(items) for operand, items in matches.items()}

    def assign(operand: SourceOperand, seen: set[str]) -> bool:
        for fid in candidates.get(operand, ()):
            if fid in seen:
                continue
            seen.add(fid)
            if fid not in assigned or assign(assigned[fid], seen):
                assigned[fid] = operand
                return True
        return False

    for operand in required:
        assign(operand, set())
    return assigned


def distinct_operand_support(required: Sequence[SourceOperand], matches: Mapping[SourceOperand, set[str]]) -> bool:
    return len(assign_distinct_findings(required, {operand: sorted(ids) for operand, ids in matches.items()})) == len(required)


def bindings_cover(conclusions: Sequence[Conclusion], required: Sequence[SourceOperand]) -> bool:
    """Whether the conclusions together bind every required source. One conclusion need not."""
    if not required:
        return True
    matches: dict[SourceOperand, set[str]] = {}
    for operand in required:
        ids = set()
        for conclusion in conclusions:
            if conclusion.disposition == "insufficient_evidence":
                continue
            for binding in conclusion.bindings:
                if ((binding.ticker, binding.filing_year) == (operand.ticker, operand.filing_year)
                        and operand.section_id in (None, binding.section_id)
                        and (operand.period_text is None or binding.period_text == operand.period_text)):
                    ids.add(binding.finding_id)
        matches[operand] = ids
    return distinct_operand_support(required, matches)


def validate_conclusion(record: Conclusion, available: Mapping[str, Finding], required: Sequence[SourceOperand],
                        scope: Sequence[SectionTarget] | None, *, check_assertions: bool = True) -> None:
    """Check source identity and literal period anchors. Meaning remains unverified."""
    matches: dict[SourceOperand, set[str]] = {}
    evidence = []
    for binding in record.bindings:
        finding = available.get(binding.finding_id)
        if finding is None:
            raise ValueError("unknown_finding")
        if not finding.evidence:
            raise ValueError("unacknowledged_evidence")
        operand = SourceOperand(**binding.model_dump(exclude={"finding_id"}))
        for item in finding.evidence:
            source = item.source
            if ((source.ticker, source.fiscal_year, source.section_id) !=
                (operand.ticker, operand.filing_year, operand.section_id)
                or scope is not None and SectionTarget(source.document_id, source.section_id) not in scope):
                raise ValueError("wrong_source")
        from evidenceroute.research.rlm.obligations import text_has_period

        if operand.period_text and not any(text_has_period(operand.period_text, item.quote) for item in finding.evidence):
            raise ValueError("missing_period_text")
        evidence.extend(finding.evidence)
        for section in {operand.section_id, None}:
            for period in {operand.period_text, None}:
                key = operand.model_copy(update={"section_id": section, "period_text": period})
                matches.setdefault(key, set()).add(binding.finding_id)
    if record.disposition != "insufficient_evidence" and (
        not record.bindings or not distinct_operand_support(required, matches)
    ):
        raise ValueError("missing_operand")
    statement = conclusion_base_statement(record, available)
    passages = evidence_passages(evidence)
    if record.difference and any(unsupported_amount(text, passages)
                                 for text in (statement, record.qualification) if text):
        raise ValueError("unsupported_amount")
    if check_assertions and record.bindings and any(
        unsupported_assertion(text, passages, (item.source.fiscal_year for item in evidence))
        for text in (statement, record.qualification) if text
    ):
        raise ValueError("unsupported_assertion")


_CONCLUSION_CODES = frozenset({"unknown_finding", "wrong_source", "missing_period_text", "missing_operand",
                               "unacknowledged_evidence", "unsupported_assertion"})


def resolve_conclusions(proposals: object, references: Mapping[str, Finding], required: Sequence[SourceOperand],
                        scope: Sequence[SectionTarget] | None, selected: Sequence[Finding],
                        coverage: CoverageReport) -> tuple[tuple[Conclusion, ...], tuple[FindingValidationIssue, ...]]:
    """Accept supported conclusions and return sanitized reasons for the rest."""
    if proposals == []:
        return (), ()
    if not isinstance(proposals, list) or len(proposals) > 3:
        return (), (FindingValidationIssue("synthesis.conclusions", "schema", "invalid_conclusions"),)
    known = {f.finding_id: f for f in references.values()}
    visible = {source.chunk_id for source in coverage.visible_chunks}
    cited = {item.source.chunk_id for f in selected for item in f.evidence}
    inherited = {f.finding_id for ref, f in references.items() if ref.startswith("d")}
    used = {f.finding_id for f in selected}
    records = []
    rejections: list[FindingValidationIssue] = []

    def reject(issue: FindingValidationIssue) -> None:
        if len(rejections) < 4:
            rejections.append(issue)

    for index, raw in enumerate(proposals):
        path = f"synthesis.conclusions[{index}]"
        try:
            draft = ConclusionDraft.model_validate(raw)
        except ValidationError as exc:
            for issue in finding_schema_issues(exc, path) or (FindingValidationIssue(path, "schema", "invalid_conclusion"),):
                reject(issue)
            continue
        try:
            bindings = tuple(BoundOperand(**b.model_dump(exclude={"ref"}), finding_id=references[b.ref].finding_id)
                             for b in draft.bindings)
            record = Conclusion(**draft.model_dump(exclude={"bindings"}), bindings=bindings)
            validate_conclusion(record, known, required, scope)
        except KeyError:
            reject(FindingValidationIssue(f"{path}.bindings", "provenance", "unacknowledged_finding_reference"))
            continue
        except ValueError as exc:
            code = str(exc)
            if code not in _CONCLUSION_CODES:
                code = "invalid_conclusion"
            reject(FindingValidationIssue(path, "provenance" if code in _CONCLUSION_CODES else "validation", code))
            continue
        if record.disposition == "insufficient_evidence":
            record = record.model_copy(update={"statement": ABSTENTION, "qualification": None})
        ids = {b.finding_id for b in bindings}
        chunks = {item.source.chunk_id for fid in ids for item in known[fid].evidence}
        if not chunks <= visible:
            reject(FindingValidationIssue(path, "provenance", "unacknowledged_evidence"))
            continue
        if len(cited | chunks) > 50 or len((used | ids) & inherited) > 32:
            reject(FindingValidationIssue(path, "limit", "synthesis_limit"))
            continue
        records.append(record)
        used.update(ids)
        cited.update(chunks)
    return tuple(records), tuple(rejections)


def render_conclusion(record: Conclusion, known: Mapping[str, Finding]) -> str:
    if record.disposition == "insufficient_evidence":
        return f"[insufficient_evidence, unverified] {ABSTENTION}"
    findings = [known[b.finding_id] for b in record.bindings]
    quotes = [item.quote for finding in findings for item in finding.evidence]
    notes = [note for finding in findings for note in (finding.uncertainty, finding.conflict) if note]
    if record.qualification:
        notes.append(record.qualification)
    statement, notes = present_supported_text(record.statement, notes, quotes)
    chunks = dict.fromkeys(item.source.chunk_id for finding in findings for item in finding.evidence)
    disposition = assessed_disposition(record, known)
    sources = ", ".join(dict.fromkeys(f"{b.ticker} FY{b.filing_year} {b.section_id}" for b in record.bindings))
    return " ".join((f"[{disposition}, unverified] {statement}", *notes,
                     f"Sources {sources}. Evidence chunks " + ", ".join(chunks)))


def assessed_disposition(record: Conclusion, known: Mapping[str, Finding]) -> AnswerDisposition:
    if record.disposition == "answered" and any(
        finding.analysis_status != "analyzed" or finding.conflict or finding.uncertainty
        for finding in (known[b.finding_id] for b in record.bindings)
    ):
        return "partial"
    return record.disposition
