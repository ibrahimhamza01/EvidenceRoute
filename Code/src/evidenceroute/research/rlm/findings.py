"""Finding drafts from the model and findings resolved against SEC evidence."""

import re
from collections.abc import Iterable
from dataclasses import dataclass
from decimal import Decimal
from typing import Annotated, Literal

from pydantic import Field, StringConstraints, ValidationError

from evidenceroute.research.rlm.coverage import CoverageReport, SectionTarget
from evidenceroute.research.rlm.tools import EvidenceRef, Identifier, StrictInput

AnalysisStatus = Literal["analyzed", "incomplete", "conflicting"]
CoverageStatus = Literal["complete", "partial", "missing"]
MAX_FINDINGS = 8
MAX_FINDINGS_PER_SUBMISSION = 4

_NONDISCLOSURE = re.compile(
    r"\b(?:does|did|do|is|are|was|were|has|have|had)(?:\s+not|n['’]t)\s+"
    r"(?:\w+\s+){0,4}(?:disclos\w*|report\w*|provid\w*|contain\w*|mention\w*|includ\w*)\b"
    r"|\b(?:never\s+(?:disclos\w*|report\w*|provid\w*)|"
    r"no (?:mention|disclosure|data|information|evidence)\b|undisclosed|unreported|nowhere)\b"
    r"|\bno (?:\w+ ){1,6}(?:was|were|is|are) (?:reported|disclosed|provided)\b"
    r"|\b(?:filings?|reports?) (?:lacks?|omits?|fails? to (?:disclose|report|provide))\b"
    r"|\babsent from\b"
    r"|\b(?:only|solely)\s+(?:reports?|discloses?|provides?|includes?)\b",
    re.I,
)
_PASSAGE_LIMIT = re.compile(
    r"\b(?:reviewed|retrieved|examined|cited|available|supplied|delivered)\s+"
    r"(?:\w+\s+){0,2}(?:passages?|excerpts?|chunks?|evidence)\b"
    r"|\b(?:this|these|the cited) (?:passages?|excerpts?|tables?)\b", re.I,
)
_REPORTING_HISTORY = re.compile(
    r"\b(?:ceased|stopped|discontinued|began|started|resumed|no longer)\s+"
    r"(?:\w+\s+){0,3}(?:report|disclos|provid)\w*\b", re.I,
)
# Recognize bare years and FY/CY prefixes. A word boundary does not fall between "FY" and "2024".
_YEAR = re.compile(r"(?i)(?<![A-Za-z0-9])(?:FY|CY)?\s*((?:19|20)\d{2})\b")
_RELATIVE_PERIOD = re.compile(
    r"\b(?:past|last|previous|prior|preceding) (?:\w+ ){0,2}(?:years?|quarters?|months?)\b"
    r"|\ba year earlier\b|\byear[- ]over[- ]year\b|\byoy\b",
    re.I,
)
_NEGATION_STEMS = ("disclos", "report", "provid", "contain", "mention", "includ")
_CAUSAL = re.compile(r"\b(?:because|due to|attribut\w+ to|as a result of|driven by|reflect(?:s|ed|ing)|resulted from)\b", re.I)


_MONEY = re.compile(r"(?P<currency>US\$|\$|USD)\s*(?P<number>\d[\d,]*(?:\.\d+)?)"
                    r"\s*(?P<scale>trillion|billion|million|thousand)?\b", re.IGNORECASE)
_MONEY_SCALE = {"thousand": 1_000, "million": 1_000_000, "billion": 10**9, "trillion": 10**12}
_PERCENT = re.compile(r"(?P<number>\d[\d,]*(?:\.\d+)?)\s*(?P<unit>%|percentage points?\b|percent\b)", re.I)
_NUMBER = re.compile(r"\b(?P<number>\d[\d,]*(?:\.\d+)?)(?:\s+(?P<scale>trillion|billion|million|thousand))?\b", re.I)
_NUMBER_LABEL = re.compile(
    r"\b(?:item|part|section|note|table|figure|exhibit|page)\s+\d+(?:\.\d+)*[A-Z]?\b"
    r"|\bform\s+(?:[A-Z]+[- ]?)?\d+(?:\s*-\s*[A-Z0-9]+)*\b"
    r"|\[(?:chunk:[^\]\n]+|\d+(?:\s*[,–-]\s*\d+)*)\]"
    r"|(?m:^[ \t]*(?:\(\d+\)|\d+[.)])(?=[ \t]+\S))",
    re.I,
)
_INLINE_MARKER = re.compile(r"(?<!\S)\((\d+)\)(?=[ \t]+\S)")
_COUNT_AFTER_YEAR = re.compile(
    r"\s+(?:[a-z-]+\s+){0,2}(?:employees|workers|customers|suppliers|patients|residents|facilities|"
    r"factories|incidents|stores|sites|units|vehicles|accounts|devices|shares|members|locations)\b", re.I,
)


def _without_number_labels(text: str) -> str:
    """Remove document and list labels without stripping parenthesized counts in prose."""
    markers = list(_INLINE_MARKER.finditer(text))
    numbered = []
    for left, right in zip(markers, markers[1:]):
        before = text[:left.start()].rstrip()
        if int(left[1]) + 1 == int(right[1]) and (left in numbered or not before or before[-1] in ":;.!?"):
            numbered.extend((left, right))
    for marker in numbered:
        start, end = marker.span()
        text = text[:start] + " " * (end - start) + text[end:]
    return _NUMBER_LABEL.sub(" ", text)


def quantities(text: str, *, include_counts: bool = False) -> frozenset[tuple[str, Decimal]]:
    """Normalize explicit amounts and rates. Bare reporting years are scope, not values."""
    amounts = {("currency", Decimal(match["number"].replace(",", ""))
                * _MONEY_SCALE.get((match["scale"] or "").lower(), 1)) for match in _MONEY.finditer(text)}
    amounts.update(("points" if "point" in match["unit"].lower() else "rate",
                    Decimal(match["number"].replace(",", ""))) for match in _PERCENT.finditer(text))
    if include_counts:
        remainder = _without_number_labels(_PERCENT.sub(" ", _MONEY.sub(" ", text)))
        amounts.update(("count", Decimal(match["number"].replace(",", ""))
                        * _MONEY_SCALE.get((match["scale"] or "").lower(), 1)) for match in _NUMBER.finditer(remainder)
                       if match["scale"] or not _YEAR.fullmatch(match["number"])
                       or _COUNT_AFTER_YEAR.match(remainder, match.end()))
    return frozenset(amounts)


def unsupported_amount(text: str, excerpts: Iterable[str], *, include_counts: bool = False) -> bool:
    requested = quantities(text, include_counts=include_counts)
    return bool(requested and requested - set().union(*(quantities(quote, include_counts=include_counts)
                                                       for quote in excerpts)))


def unsupported_assertion(text: str, quotes: Iterable[str], filing_years: Iterable[int] = ()) -> bool:
    """Reject common scope and historical overreach before semantic review."""
    passages = tuple(" ".join(quote.casefold().split()) for quote in quotes)
    years = set(_YEAR.findall(" ".join(passages)))
    source_years = {str(year) for year in filing_years}
    for sentence in re.split(r"(?<=[.!?])\s+|\n+", text):
        normalized = " ".join(sentence.casefold().split()).rstrip(".")
        if not normalized or any(normalized in quote for quote in passages):
            continue
        stated_years = set(_YEAR.findall(sentence))
        # A source year does not authorize an arbitrary different filing year.
        if stated_years - years - source_years:
            return True
        history = _REPORTING_HISTORY.search(normalized)
        if history and not any(history[0] in quote and stated_years <= set(_YEAR.findall(quote))
                               for quote in passages):
            return True
        relative_periods = _RELATIVE_PERIOD.findall(normalized)
        if relative_periods and not any(_RELATIVE_PERIOD.search(quote) for quote in passages):
            return True
        if _CAUSAL.search(sentence) and (stated_years or relative_periods) and (
            stated_years - years - source_years or not any(_CAUSAL.search(quote) for quote in passages)
        ):
            return True
        for match in _NONDISCLOSURE.finditer(sentence):
            clause = re.split(r"[;,]|\b(?:but|however|while)\b", sentence[max(0, match.start() - 140):match.start()])[-1]
            local = clause + sentence[match.start():].split(",", 1)[0]
            if _PASSAGE_LIMIT.search(local):
                continue
            # A negation the excerpt itself states is the source's statement, not an invented absence.
            stem = next((item for item in _NEGATION_STEMS if item in match.group(0).casefold()), None)
            if stem and any(re.search(rf"\b(?:not|n['’]t|no)\b.{{0,48}}\b{stem}", quote) for quote in passages):
                continue
            return True
    return False


def _sentences(text: str) -> list[str]:
    return [part.strip() for part in re.split(r"(?<=[.!?])\s+|\n+", text) if part.strip()]


def retain_supported_sentences(text: str, quotes: Iterable[str], filing_years: Iterable[int] = (), *,
                               include_counts: bool = False) -> str | None:
    """Keep sentences whose amounts and scope claims are in the excerpts. Drop the rest.

    Returns the original text when it is already grounded, a shorter text when only some
    sentences are, and None when nothing grounded remains.
    """
    excerpts = tuple(quotes)
    years = tuple(filing_years)
    if not text:
        return None
    if not unsupported_amount(text, excerpts, include_counts=include_counts) and not unsupported_assertion(text, excerpts, years):
        return text
    kept = [sentence for sentence in _sentences(text)
            if not unsupported_amount(sentence, excerpts, include_counts=include_counts)
            and not unsupported_assertion(sentence, excerpts, years)]
    return " ".join(kept) if kept else None


def _token_sets(text: str) -> set[str]:
    return set(re.findall(r"[a-z0-9]+", text.casefold()))


def evidence_gap_sentence(sentence: str) -> bool:
    return bool(_NONDISCLOSURE.search(sentence) or re.search(
        r"\b(?:not (?:present|included|stated|provided)|"
        r"not in the (?:reviewed|cited|retrieved|examined|available) (?:\w+\s+){0,2}(?:passages?|excerpts?|evidence|text)|"
        r"no stated|do(?:es)? not (?:state|provide|contain)|"
        r"(?:evidence|excerpts?|passages?)\b[^.!?]{0,100}\blacks? (?:the |an? )?(?:reason|explanation|value))\b",
        sentence, re.I,
    ))


def gap_contradicted(sentence: str, quotes: Iterable[str]) -> bool:
    """A missing-evidence sentence that the excerpts already state."""
    if not evidence_gap_sentence(sentence):
        return False
    excerpts = tuple(quotes)
    asked = quantities(sentence)
    if asked and asked <= set().union(*(quantities(quote) for quote in excerpts)):
        return True
    if not re.search(r"\b(?:reason|explanation|caused|because|due to)\b", sentence, re.I):
        return False
    sentence_years = set(_YEAR.findall(sentence))
    words = _token_sets(sentence)
    for quote in excerpts:
        quote_years = set(_YEAR.findall(quote))
        if sentence_years and quote_years and sentence_years.isdisjoint(quote_years):
            continue
        if _CAUSAL.search(quote) and len(words & _token_sets(quote)) >= 2:
            return True
    return False


def present_supported_text(statement: str, notes: Iterable[str], quotes: Iterable[str]) -> tuple[str, tuple[str, ...]]:
    """Drop repeated sentences and gap statements already answered by the excerpts."""
    excerpts = tuple(quotes)
    kept: list[str] = []
    for sentence in _sentences(statement):
        if gap_contradicted(sentence, excerpts) or any(normalized_claim(sentence) == normalized_claim(prior) for prior in kept):
            continue
        kept.append(sentence)
    text = " ".join(kept) if kept else statement
    surviving = []
    for note in notes:
        if not note or any(normalized_claim(note) == normalized_claim(part) for part in kept) or gap_contradicted(note, excerpts):
            continue
        if any(normalized_claim(note) == normalized_claim(prior) for prior in surviving):
            continue
        surviving.append(note)
    return text, tuple(surviving)


def evidence_passages(evidence: Iterable["FindingEvidence"]) -> tuple[str, ...]:
    """Reassemble acknowledged adjacent spans from the same canonical chunk."""
    passages = []
    previous = None
    for item in sorted(set(evidence), key=lambda item: (
        item.source.chunk_id, int(item.span_id.split(":")[0]) if item.span_id else -1,
    )):
        if (previous and item.source == previous.source and item.span_id and previous.span_id
                and 0 <= int(item.span_id.split(":")[0]) - int(previous.span_id.split(":")[1]) <= 8):
            passages[-1] += " " + item.quote
        else:
            passages.append(item.quote)
        previous = item
    return tuple(passages)


def grounded_finding(finding: "Finding") -> bool:
    return not any(unsupported_assertion(text, evidence_passages(finding.evidence),
                                         (item.source.fiscal_year for item in finding.evidence))
                   for text in (finding.claim, finding.uncertainty, finding.conflict) if text)


class EvidenceDraft(StrictInput):
    chunk_id: Identifier
    quote: Annotated[str, StringConstraints(strip_whitespace=False)] = Field(
        min_length=1, max_length=500, pattern=r"\S",
        description="Copy one short contiguous passage exactly from delivered evidence. "
                    "Keep punctuation and whitespace. Do not insert ellipses, paraphrase, or join passages.",
    )


class SpanEvidenceDraft(StrictInput):
    chunk_id: Identifier
    span_id: str = Field(pattern=r"^[0-9]{1,7}:[0-9]{1,7}$",
                         description="Select a span ID supplied with this chunk or a delivered excerpt.")


class FindingDraft(StrictInput):
    claim: str = Field(min_length=1, max_length=700)
    evidence: list[EvidenceDraft | SpanEvidenceDraft] = Field(min_length=1, max_length=3)
    analysis_status: AnalysisStatus
    uncertainty: str | None = Field(default=None, max_length=400)
    conflict: str | None = Field(default=None, max_length=400)


class RequirementAssessmentDraft(StrictInput):
    requirement_id: str = Field(min_length=1, max_length=32, description="Use the requirement alias from this packet.")
    entailment: Literal["supports", "does_not_support", "uncertain"]
    rationale: str = Field(min_length=1, max_length=250)


class RequirementAssessment(RequirementAssessmentDraft):
    requirement_id: str = Field(pattern=r"^r[0-9a-f]{10}$")


def assessment_rows(raw: object, model, aliases: dict[str, str] | None, *, issues: list | None = None):
    """Validate metadata independently and block duplicate or malformed rows for known slots."""
    if not isinstance(raw, list) or len(raw) > 8:
        if raw is not None and issues is not None:
            issues.append(FindingValidationIssue("requirement_assessments", "schema", "invalid_assessment_batch"))
        return (), set((aliases or {}).values()) if raw is not None else set()
    rows = []
    seen = set()
    invalid = set()
    for index, row in enumerate(raw):
        path = f"requirement_assessments[{index}]"
        token = row.get("requirement_id") if isinstance(row, dict) else None
        ident = (aliases.get(token) if aliases is not None else token) if isinstance(token, str) else None
        if ident is None:
            if issues is not None:
                issues.append(FindingValidationIssue(f"{path}.requirement_id", "schema", "unknown_requirement_alias"))
            continue
        if ident in seen:
            invalid.add(ident)
            if issues is not None:
                issues.append(FindingValidationIssue(f"{path}.requirement_id", "schema", "duplicate_assessment"))
            continue
        seen.add(ident)
        try:
            rows.append(model.model_validate({**row, "requirement_id": ident}))
        except ValidationError as exc:
            invalid.add(ident)
            if issues is not None:
                issues.extend(finding_schema_issues(exc, path))
    return tuple(row for row in rows if row.requirement_id not in invalid), invalid


class BoundRequirementAssessment(RequirementAssessment):
    finding_ids: tuple[Identifier, ...] = Field(min_length=1, max_length=8)
    answer: str | None = Field(default=None, min_length=1, max_length=1200)


class SpanFindingDraft(FindingDraft):
    evidence: list[SpanEvidenceDraft] = Field(min_length=1, max_length=3,
        description="Select directly acknowledged spans in one document and section.")
    requirement_ids: list[str] = Field(
        default_factory=list, max_length=8,
        description="Legacy field. Use requirement_assessments for semantic support.",
    )

    requirement_assessments: list[RequirementAssessmentDraft] = Field(
        default_factory=list, max_length=8,
        description="Assess whether the exact spans in this finding support its claim as an answer to each named requirement.",
    )


class SubmitFindings(StrictInput):
    findings: list[SpanFindingDraft] = Field(min_length=1, max_length=MAX_FINDINGS_PER_SUBMISSION)


class CaptureFindings(SubmitFindings):
    findings: list[SpanFindingDraft] = Field(max_length=MAX_FINDINGS_PER_SUBMISSION, description=(
        "Record atomic observations supported by acknowledged text from one filing and section each. "
        "Use an empty list when the excerpts support no meaningful scoped observation."
    ))


class ScopedCaptureFindings(CaptureFindings):
    sufficiency: Literal["sufficient", "needs_evidence"] | None = Field(
        default=None, description="Assess the assignment against the question using all retained findings and this "
                                  "submission. Choose sufficient when the findings answer the assigned parts, "
                                  "including the requested source, relation and period. A topical mention alone "
                                  "does not establish that relation.",
    )


EmptyCaptureReason = Literal["nonresponsive", "missing_context", "unresolved", "repeated_evidence"]


class PlannedCaptureFindings(ScopedCaptureFindings):
    empty_reason: EmptyCaptureReason | None = Field(
        default=None, description="For an empty submission, record why the delivered evidence did not yield a finding.",
    )
    sufficiency: Literal["sufficient", "needs_evidence"] = Field(
        description="Use sufficient only when retained and submitted findings answer the assigned parts. "
                    "Source representation alone is insufficient. Use needs_evidence for unresolved semantic gaps.",
    )


class ComparativeCaptureFindings(CaptureFindings):
    findings: list[SpanFindingDraft] = Field(max_length=MAX_FINDINGS_PER_SUBMISSION, description=(
        "Record an atomic observation supported by acknowledged text from one source and section. "
        "Retain relevant partial observations and counterevidence with their qualifications. "
        "Leave cross-source conclusions to the comparative assessment. "
        "Use an empty list when the excerpts support no meaningful scoped observation."
    ))


@dataclass(frozen=True)
class FindingValidationIssue:
    path: str
    category: str
    code: str


class FindingValidationError(ValueError):
    def __init__(self, path: str, category: str, code: str, message: str):
        super().__init__(message)
        self.issue = FindingValidationIssue(path, category, code)


_FINDING_FIELDS = frozenset({
    "synthesis", "new_findings", "findings", "claim", "evidence", "chunk_id", "span_id", "quote",
    "analysis_status", "uncertainty", "conflict", "used_finding_ids", "cite_refs", "cited_chunk_ids", "answer",
    "comparisons", "risk", "assessments", "ref", "context_ref", "finding_index", "ai_context_finding_index",
    "same_risk", "relevance", "entailment", "rationale", "infrastructure_connection", "ai_specificity",
    "ai_specific_connection",
    "conclusions", "statement", "qualification", "disposition", "bindings", "refs", "relationship", "risk_category",
    "ticker", "filing_year", "section_id", "period_text", "sufficiency", "requirement_ids", "requirement_assessments", "requirement_id",
})


def finding_schema_issues(error: ValidationError, prefix: str = "") -> tuple[FindingValidationIssue, ...]:
    """Use only schema fields and bounded indices, dropping unknown keys and rejected values."""
    issues = []
    for item in error.errors(include_url=False, include_context=False, include_input=False):
        path = prefix
        location = item["loc"]
        if location and location[0] in ("finish", "synthesis") and not prefix:
            location = location[1:]
        if item["type"] == "extra_forbidden":
            location = location[:-1]
        for part in location:
            if isinstance(part, int) and 0 <= part < 50:
                path += f"[{part}]"
            elif part in _FINDING_FIELDS:
                path = f"{path}.{part}" if path else part
            elif part not in ("EvidenceDraft", "SpanEvidenceDraft"):
                break
        issue = FindingValidationIssue(path or "finish", "schema", item["type"])
        if issue not in issues:
            issues.append(issue)
        if len(issues) == 4:
            break
    return tuple(issues)


@dataclass(frozen=True)
class FindingEvidence:
    source: EvidenceRef
    quote: str
    span_id: str | None = None


@dataclass(frozen=True)
class Finding:
    finding_id: str
    company_name: str
    claim: str
    evidence: tuple[FindingEvidence, ...]
    analysis_status: AnalysisStatus
    coverage_status: CoverageStatus
    uncertainty: str | None
    conflict: str | None
    requirement_ids: tuple[str, ...] = ()
    requirement_assessments: tuple[RequirementAssessment, ...] = ()


def finding_signature(finding: Finding) -> tuple:
    """Collapse repeated claims in one source while preserving different values and qualifications."""
    source = finding.evidence[0].source
    return (source.document_id, source.section_id, normalized_claim(finding.claim), normalized_claim(finding.conflict))


def normalized_claim(text: str | None) -> str:
    return " ".join((text or "").casefold().split()).rstrip(".")


@dataclass(frozen=True)
class PartitionCoverage:
    partition: SectionTarget
    status: CoverageStatus


def render_findings(findings: Iterable[Finding]) -> str:
    lines = []
    for finding in findings:
        source = finding.evidence[0].source
        citations = ", ".join(dict.fromkeys(item.source.chunk_id for item in finding.evidence))
        line = f"{source.ticker} FY{source.fiscal_year} [{finding.analysis_status}] {finding.claim} Evidence chunks {citations}"
        if finding.uncertainty:
            line += f" Uncertainty. {finding.uncertainty}"
        if finding.conflict:
            line += f" Conflict. {finding.conflict}"
        lines.append(line)
    return "\n".join(lines)


def partition_status(report: CoverageReport, partition: SectionTarget) -> CoverageStatus:
    related = [
        page for page in report.pagination
        if page.operation in {"read_chunks", "get_section"}
        and page.document_id == partition.document_id
        and page.section_id in (partition.section_id, None)
    ]
    if any(page.status == "complete" for page in related):
        return "complete"
    if any(page.ranges for page in related) or any(
        (item.document_id, item.section_id) == (partition.document_id, partition.section_id)
        for item in report.visible_chunks
    ):
        return "partial"
    return "missing"
