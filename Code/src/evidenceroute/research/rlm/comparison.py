"""Deterministic candidate scanning and bounded, evidence-linked comparison decisions."""

from __future__ import annotations

import re
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from typing import Annotated, Literal

from pydantic import Field

from evidenceroute.research.rlm.discovery import (
    Candidate as Candidate, CandidatePageRequest as CandidatePageRequest, CorpusScan as CorpusScan,
    ScannedSection as ScannedSection, scan_research_plan as scan_research_plan,
)
from evidenceroute.research.rlm.findings import Finding
from evidenceroute.research.rlm.retrieval_runtime import _cached_sentence_vectors, _cosine
from evidenceroute.research.rlm.tools import EvidenceRef, Identifier, StrictInput
from evidenceroute.retrieval.tokenization import tokenize


class EvidenceAssessment(StrictInput):
    finding_index: int = Field(ge=1, le=8, description="One-based index in this finish's findings list.")
    relevance: Literal["infrastructure", "other", "uncertain"]
    entailment: Literal["supports", "contradicts", "uncertain"]
    rationale: str = Field(min_length=1, max_length=250)
    infrastructure_connection: str | None = Field(default=None, min_length=1, max_length=250, description=(
        "For infrastructure relevance, explain how the cited span links to the specific risk mechanism. "
        "Accelerator demand alone is insufficient. Relevance without this connection is treated as uncertain."
    ))
    ai_specific_connection: str | None = Field(default=None, min_length=1, max_length=250, description=(
        "If supported by this exact source span, describe how the risk mechanism specifically affects AI infrastructure. "
        "Leave empty for general infrastructure exposure or unrelated AI demand."
    ))
    ai_specificity: Literal["explicit", "contextual"] | None = Field(
        default=None, description="Use explicit when this finding directly links the risk to AI, or contextual for a supported inference."
    )
    ai_context_finding_index: int | None = Field(
        default=None, ge=1, le=8, description="For contextual support, use a same-year finding with an exact AI span."
    )


class ComparisonDraft(StrictInput):
    risk: str = Field(min_length=1, max_length=250, description="Neutral mechanism label. Leave novelty to the structured assessment.")
    same_risk: Literal["yes", "no", "uncertain"]
    assessments: list[EvidenceAssessment] = Field(min_length=1, max_length=8)


FindingReference = Annotated[str, Field(pattern=r"^(d[1-9][0-9]{0,8}|[ns][1-8])$")]


class ReferenceAssessment(StrictInput):
    ref: FindingReference = Field(description="Accepted submission sN, delivered child finding dN, or new finding nN.")
    relevance: Literal["infrastructure", "other", "uncertain"]
    entailment: Literal["supports", "contradicts", "uncertain"]
    rationale: str = Field(min_length=1, max_length=250, description="Briefly explain relevance, entailment, and any AI connection.")
    ai_specificity: Literal["explicit", "contextual"] | None = None
    context_ref: FindingReference | None = Field(default=None, description="Optional same-company, same-year AI evidence for a contextual assessment.")

    @property
    def infrastructure_connection(self) -> str:
        return self.rationale

    @property
    def ai_specific_connection(self) -> str | None:
        return self.rationale if self.ai_specificity else None


class ReferenceComparisonDraft(StrictInput):
    risk: str = Field(min_length=1, max_length=250, description="Neutral mechanism label. Leave novelty to the assessment.")
    same_risk: Literal["yes", "no", "uncertain"]
    assessments: list[ReferenceAssessment] = Field(min_length=1, max_length=8)


RiskCategory = Literal["ai_infrastructure_dependency", "ai_enabled_threat", "general_infrastructure", "other", "uncertain"]
RiskRelationship = Literal["same", "more_specific", "different", "conflicting", "unclear"]


class CompactAssessment(StrictInput):
    ref: FindingReference = Field(description="Copy one acknowledged sN (investigator) or dN (parent) receipt alias verbatim.")
    risk_category: RiskCategory
    entailment: Literal["supports", "contradicts", "nonmention", "uncertain"] = Field(
        description="Does the passage support or explicitly oppose the underlying risk? Use nonmention for silence."
    )
    ai_specificity: Literal["explicit", "contextual"] | None = Field(
        default=None, description="Omit for general infrastructure. Use explicit only if this exact excerpt links the mechanism to AI.",
    )
    context_ref: FindingReference | None = Field(
        default=None, description="Optional acknowledged same-company, same-year exact AI evidence for contextual linkage.",
    )

    @property
    def relevance(self) -> str:
        return ("other" if self.risk_category == "other" else "uncertain" if self.risk_category == "uncertain"
                else "infrastructure")

    @property
    def infrastructure_connection(self) -> str:
        return self.risk_category

    @property
    def ai_specific_connection(self) -> str | None:
        return self.ai_specificity if self.risk_category in {"ai_infrastructure_dependency", "ai_enabled_threat"} else None


class CompactComparisonDraft(StrictInput):
    risk: str = Field(min_length=1, max_length=120, description="Short mechanism label, ideally 2–8 words and at most 120 characters. Omit claims and explanations.")
    relationship: RiskRelationship = Field(
        description="Judge whether the exact cited spans describe the same causal mechanism, including paraphrases. "
                    "Shared settings and vocabulary alone do not establish a match. Silence is nonmention.",
    )
    assessments: list[CompactAssessment] = Field(min_length=1, max_length=8)

    @property
    def same_risk(self) -> str:
        return {"same": "yes", "more_specific": "yes", "different": "no"}.get(self.relationship, "uncertain")


class ResolvedReferenceAssessment(StrictInput):
    finding_id: Identifier
    context_finding_id: Identifier | None = None
    relevance: Literal["infrastructure", "other", "uncertain"]
    entailment: Literal["supports", "contradicts", "nonmention", "uncertain"]
    rationale: str = ""
    risk_category: RiskCategory | None = None
    ai_specificity: Literal["explicit", "contextual"] | None = None


@dataclass(frozen=True)
class Comparison:
    risk: str
    ticker: str
    years: tuple[int, int]
    outcome: Literal["comparable_both_years", "possible_new_needs_review", "conflicting", "insufficient"]
    same_risk: str
    assessments: tuple[EvidenceAssessment | ResolvedReferenceAssessment, ...]
    finding_ids: tuple[str, ...]
    assessed_chunk_ids: tuple[str, ...]
    evidence_years: tuple[int, ...]
    both_years_contributed: bool
    ai_specific_years: tuple[int, ...]
    ai_contextual_years: tuple[int, ...] = ()
    relationship: RiskRelationship | None = None


_AI_TEXT = re.compile(r"\b(?:AI|artificial intelligence|machine learning)\b", re.IGNORECASE)


def resolve_comparison(draft: ComparisonDraft, findings: list[Finding], years: tuple[int, int]) -> Comparison:
    indices = [item.finding_index for item in draft.assessments]
    if len(set(indices)) != len(indices) or any(index > len(findings) for index in indices):
        raise ValueError("Comparison assessments must refer to distinct findings in this finish.")
    def context(assessment: EvidenceAssessment) -> Finding | None:
        index = assessment.ai_context_finding_index
        if index is None:
            return None
        if index > len(findings):
            raise ValueError("AI context must refer to a finding in this finish.")
        return findings[index - 1]

    return _resolve_comparison(draft, [findings[index - 1] for index in indices], context, years)


def resolve_reference_comparison(
    draft: ReferenceComparisonDraft | CompactComparisonDraft, findings: Mapping[str, Finding], years: tuple[int, int],
) -> Comparison:
    refs = [assessment.ref for assessment in draft.assessments]
    if len(set(refs)) != len(refs):
        raise ValueError("Comparison assessments must refer to distinct findings.")
    selected = []
    contexts = {}
    for assessment in draft.assessments:
        finding = findings.get(assessment.ref)
        if finding is None:
            raise ValueError(f"Unknown or unacknowledged finding reference: {assessment.ref}.")
        selected.append(finding)
        ref = assessment.context_ref
        if ref is None:
            continue
        context = findings.get(ref)
        if context is None:
            raise ValueError(f"Unknown or unacknowledged AI context reference: {ref}.")
        source = finding.evidence[0].source
        if assessment.ai_specificity != "contextual" or not _has_ai_context(context, source.ticker, source.fiscal_year):
            raise ValueError("AI context requires a same-company, same-year finding with an exact AI span.")
        contexts[assessment.ref] = context
    return _resolve_comparison(draft, selected, lambda assessment: contexts.get(assessment.ref), years)


def _has_ai_context(finding: Finding, ticker: str, year: int) -> bool:
    return any(item.span_id and item.source.fiscal_year == year and item.source.ticker == ticker
               and _AI_TEXT.search(item.quote) for item in finding.evidence)


def _resolve_comparison(draft, selected, lookup_context, years: tuple[int, int]) -> Comparison:
    if len({finding.finding_id for finding in selected}) != len(selected):
        raise ValueError("Comparison assessments must refer to distinct findings.")
    sources = [item.source for finding in selected for item in finding.evidence]
    if len({source.ticker for source in sources}) != 1 or any(source.fiscal_year not in years for source in sources):
        raise ValueError("A comparison must use evidence from one company and the requested years.")
    if any(len({(part.source.document_id, part.source.fiscal_year, part.source.section_id)
                for part in finding.evidence}) != 1 for finding in selected):
        raise ValueError("Each finding must bind one filing and section.")
    if any(not item.span_id for finding in selected for item in finding.evidence):
        raise ValueError("Comparison assessments require source-backed spans.")
    assessments = tuple(item.model_copy(update={"relevance": "uncertain"})
                        if item.relevance == "infrastructure" and not item.infrastructure_connection else item
                        for item in draft.assessments)
    supported = {finding.evidence[0].source.fiscal_year for assessment, finding in zip(assessments, selected)
                 if assessment.relevance == "infrastructure" and assessment.entailment == "supports"}
    contradicts = any(item.relevance == "infrastructure" and item.entailment == "contradicts"
                      for item in assessments)
    relationship = draft.relationship if isinstance(draft, CompactComparisonDraft) else None
    if relationship is not None:
        opposing_years = {finding.evidence[0].source.fiscal_year
                          for assessment, finding in zip(assessments, selected)
                          if assessment.relevance == "infrastructure" and assessment.entailment == "contradicts"}
        contradicts = relationship == "conflicting" and any(left != right for left in supported for right in opposing_years)
        if relationship == "conflicting" and not contradicts:
            relationship = "unclear"
        underlying = {finding.evidence[0].source.fiscal_year for assessment, finding in zip(assessments, selected)
                      if assessment.entailment == "supports"}
        if ((relationship in {"same", "more_specific"} and supported != set(years))
                or (relationship == "different" and underlying != set(years))):
            relationship = "unclear"
    if (supported and contradicts) or (isinstance(draft, ComparisonDraft)
                                        and any(f.analysis_status == "conflicting" for f in selected)):
        outcome = "conflicting"
    elif supported == set(years) and (
        relationship in {"same", "more_specific"} or relationship is None and getattr(draft, "same_risk", None) == "yes"
    ):
        outcome = "comparable_both_years"
    elif max(years) in supported:
        outcome = "possible_new_needs_review"
    else:
        outcome = "insufficient"
    evidence_years = tuple(sorted({source.fiscal_year for source in sources}))
    explicit, contextual = set(), set()
    contexts: dict[str, Finding] = {}
    resolved = []
    for assessment, finding in zip(assessments, selected):
        context_id = None
        if (assessment.relevance == "infrastructure" and assessment.entailment == "supports"
                and assessment.ai_specific_connection):
            year = finding.evidence[0].source.fiscal_year
            direct = _has_ai_context(finding, sources[0].ticker, year)
            if assessment.ai_specificity == "explicit" and direct:
                explicit.add(year)
            if assessment.ai_specificity == "contextual":
                context = lookup_context(assessment)
                anchored = context is not None and _has_ai_context(context, sources[0].ticker, year)
                if direct or anchored:
                    contextual.add(year)
                if anchored and (not direct or isinstance(assessment, (ReferenceAssessment, CompactAssessment))):
                    context_id = context.finding_id
                    contexts[context_id] = context
        if isinstance(assessment, (ReferenceAssessment, CompactAssessment)):
            resolved.append(ResolvedReferenceAssessment(finding_id=finding.finding_id, context_finding_id=context_id,
                            relevance=assessment.relevance, **assessment.model_dump(exclude={"ref", "context_ref", "relevance"})))
        else:
            resolved.append(assessment)
    referenced = {finding.finding_id: finding for finding in selected}
    referenced.update(contexts)
    same_risk = draft.same_risk if draft.same_risk != "yes" or supported == set(years) else "uncertain"
    return Comparison(draft.risk, sources[0].ticker, years, outcome, same_risk, tuple(resolved),
                      tuple(referenced),
                      tuple(sorted({item.source.chunk_id for finding in referenced.values() for item in finding.evidence})),
                      evidence_years, evidence_years == years, tuple(sorted(explicit)), tuple(sorted(contextual - explicit)), relationship)


def equivalent_comparison(left: Comparison, right: Comparison) -> bool:
    """Same evidence, issuer, years and assessment. The risk label may differ."""

    def signature(item: Comparison):
        rows = tuple(sorted(
            (getattr(assessment, "finding_id", None), assessment.entailment, assessment.relevance,
             getattr(assessment, "risk_category", None), getattr(assessment, "ai_specificity", None))
            for assessment in item.assessments
        ))
        return (item.ticker, item.years, tuple(sorted(item.finding_ids)), item.outcome, item.relationship, rows)

    return signature(left) == signature(right)


def merge_comparison(items: list[Comparison], result: Comparison) -> None:
    """Replace an equivalent comparison. Keep a disagreement or a distinct mechanism."""
    for index, old in enumerate(items):
        if equivalent_comparison(old, result):
            items[index] = result
            return
    items.append(result)


def render_comparisons(comparisons: tuple[Comparison, ...] | list[Comparison], *, public: bool = False) -> str:
    """Render conclusions from validated outcomes without adopting model-drafted prose."""
    lines = []
    for item in comparisons:
        earlier, later = (f"FY{year}" for year in item.years)
        conclusion = {
            "comparable_both_years": f"The assessed spans support the same underlying infrastructure risk in {earlier} and {later}.",
            "possible_new_needs_review": (
                f"The assessed spans support a risk in {later}. Whether it is new remains unresolved."
            ),
            "conflicting": "The assessed evidence is conflicting. Novelty remains unresolved.",
            "insufficient": ("The assessed evidence is insufficient to establish that the disclosures are the same risk. "
                             "A missing excerpt does not establish that a risk is new or absent. "
                             "Independently supported findings remain in the comparison."),
        }[item.outcome]
        if item.relationship == "more_specific" and item.outcome == "comparable_both_years":
            conclusion = f"The assessed spans describe the same underlying risk, with more specific wording in {later}."
        elif item.relationship == "different":
            conclusion = "The assessed spans describe different risks. Novelty remains unresolved."
        ai_years = ", ".join(f"FY{year}" for year in item.ai_specific_years)
        context_years = ", ".join(f"FY{year}" for year in item.ai_contextual_years)
        ai = []
        if ai_years:
            ai.append(f"The model identified an explicit AI-specific connection in {ai_years}.")
        if context_years:
            ai.append(f"The model identified a contextual AI connection in {context_years}.")
        if not ai:
            ai.append("The assessments leave an AI-specific connection unestablished.")
        risk = " ".join(item.risk.split())
        if public:
            ai_text = " ".join(ai).replace("The model identified", "The cited disclosures show")
            lines.append(f"{item.ticker} ({earlier} and {later}) — {risk}. {conclusion} {ai_text}")
        else:
            lines.append(f'{item.ticker} ({earlier} and {later}), risk label “{risk}” [{item.outcome}]. '
                         f'{conclusion} {" ".join(ai)} Evidence chunks {", ".join(item.assessed_chunk_ids)}.')
    return "\n".join(lines) if lines else "No validated structured comparison was produced."


def render_comparative_scope(
    comparisons: tuple[Comparison, ...], answer: str, *, requested: tuple[str, ...], admitted: set[str],
    incomplete: bool,
) -> str:
    comparable = {item.ticker for item in comparisons if item.outcome == "comparable_both_years"}
    inconclusive = {item.ticker for item in comparisons if item.outcome != "comparable_both_years"}
    unresolved = [ticker for ticker in requested if ticker in admitted and (ticker not in comparable or ticker in inconclusive)]
    not_admitted = [ticker for ticker in requested if ticker not in admitted]
    return "\n\n".join([
        "Research is incomplete. Conclusions apply to the assessed passages only. "
        "This result cannot establish absence of a risk or answer for the full requested scope."
        if incomplete else "Research conclusions await independent semantic verification.",
        "Supported novelty. The validated comparisons establish no novelty conclusion.",
        "Comparable existing risks. " + (", ".join(sorted(comparable)) or "None established in the assessed comparisons."),
        "Structured assessments.\n" + answer,
        "Admitted companies with unresolved assessments. " + (", ".join(unresolved) or "None identified."),
        f"Companies outside the admitted scope ({len(not_admitted)}). " + (", ".join(not_admitted) or "None."),
    ])


_GENERIC_STEMS = frozenset({
    "company", "business", "product", "products", "revenue", "sales", "income", "operating",
    "fiscal", "year", "years", "increase", "decrease", "increased", "decreased", "quarter",
    "annual", "report", "filing", "including", "related", "million", "billion", "percent",
    "compared", "primarily", "approximately", "segment", "segments", "total", "costs",
    "expenses", "results", "operations", "customers", "customer", "services", "service",
    "market", "markets", "could", "would", "there", "their", "other", "which", "these",
    "affect", "cause", "constrain", "depend", "include", "result", "during", "after",
})
_FAMILY_STEMS = frozenset({
    "center", "centers", "centre", "centres", "infrastructure", "capacity", "demand", "supply", "risk", "risks",
})


def _mechanism_stems(text: str) -> set[str]:
    stems = set()
    for token in tokenize(text):
        stem = token[:-1] if len(token) > 4 and token.endswith("s") and not token.endswith("ss") else token
        if len(stem) >= 4 and stem not in _GENERIC_STEMS:
            stems.add(stem)
    return stems


def ranked_cross_year_pairs(
    findings: tuple[Finding, ...], years: tuple[int, int], *, embedder=None,
) -> list[tuple[Finding, Finding]]:
    """Rank bounded cross-year candidates using lexical and available dense similarity."""
    by_year = {year: {} for year in years}
    for finding in findings:
        source = finding.evidence[0].source
        if source.fiscal_year not in by_year:
            continue
        bucket = by_year[source.fiscal_year]
        text = " ".join(item.quote for item in finding.evidence)
        if len(bucket) < 12:
            bucket.setdefault(text, finding)
    texts = list(dict.fromkeys(text for bucket in by_year.values() for text in bucket))
    vectors = _cached_sentence_vectors(embedder, texts) if embedder is not None and all(by_year.values()) else None
    by_text = dict(zip(texts, vectors or ()))
    earlier, later = ([(finding, _mechanism_stems(text) - _FAMILY_STEMS, by_text.get(text))
                       for text, finding in by_year[year].items()] for year in years)
    scored = []
    for left, left_words, left_vector in earlier:
        for right, right_words, right_vector in later:
            if left.evidence[0].source.ticker != right.evidence[0].source.ticker:
                continue
            common = len(left_words & right_words)
            lexical = common / (len(left_words | right_words) or 1)
            semantic = max(0.0, _cosine(left_vector, right_vector)) if by_text else 0.0
            scored.append((lexical + semantic, common, left, right))
    scored.sort(key=lambda row: (-row[0], -row[1], row[2].finding_id, row[3].finding_id))
    return [(left, right) for _, _, left, right in scored]


# The models above retain the historical comparison wire format. Coordinated
# research uses the question's criteria and the following evidence-linked record.
RelationshipStatus = Literal[
    "relationship_established", "existing_or_unchanged", "supported_change", "different_mechanisms",
    "expanded_description", "changed_qualifier", "confirmed_novelty", "possible_change",
    "no_qualifying_evidence", "conflicting", "unresolved",
]
RESOLVED_RELATIONSHIPS = frozenset({
    "relationship_established", "existing_or_unchanged", "supported_change", "different_mechanisms",
    "expanded_description", "changed_qualifier", "confirmed_novelty", "no_qualifying_evidence", "conflicting",
})


def relationship_statuses(slot, corpus) -> tuple[str, ...]:
    filings = tuple(corpus.get_filing(pair.document_id) for pair in slot.locations)
    historical = len({filing.fiscal_year for filing in filings}) > 1
    if slot.requirement.relation == "novelty":
        return ("existing_or_unchanged", "confirmed_novelty", "possible_change", "no_qualifying_evidence",
                "conflicting", "unresolved")
    comparative = ("relationship_established", "existing_or_unchanged", "different_mechanisms", "conflicting", "unresolved")
    return (*comparative, "supported_change", "expanded_description", "changed_qualifier", "possible_change") if historical else comparative


def missing_comparison_context(bound, corpus) -> bool:
    from evidenceroute.research.rlm.spans import continuation_spans, ends_sentence, passage_spans

    citations = {(part.source.chunk_id, part.span_id) for item in bound for part in item.evidence}
    for chunk_id, span in citations:
        chunk = corpus.get_chunk(chunk_id)
        spans = passage_spans(chunk.text)
        following = continuation_spans(chunk.text, span)
        if any((chunk_id, tail) not in citations for tail in following):
            return True
        last = following[-1] if following else span
        if last != next(reversed(spans)) or ends_sentence(chunk.text[slice(*spans[last])]):
            continue
        adjacent = corpus.next_chunk(chunk)
        if adjacent is None:
            continue
        absolute = chunk.char_start + spans[last][1]
        if not any(adjacent.char_start + lo <= absolute < adjacent.char_start + hi
                   and (adjacent.chunk_id, key) in citations
                   for key, (lo, hi) in passage_spans(adjacent.text).items()):
            return True
    return False


class RelationshipDraft(StrictInput):
    requirement: str = Field(description="Select a relationship criterion alias from this packet.")
    status: RelationshipStatus
    statement: str = Field(min_length=1, max_length=700)
    rationale: str = Field(min_length=1, max_length=400)
    refs: list[str] = Field(max_length=8, description="Use acknowledged source-local finding aliases.")
    direct_history_ref: str | None = Field(
        default=None, description="Use only for an exact source statement establishing the item's reporting history.",
    )
    mechanism: str | None = Field(
        default=None, max_length=100, min_length=1,
        description="Short label for the particular mechanism. Use separate records for distinct mechanisms.",
    )


@dataclass(frozen=True)
class ReviewedSpan:
    chunk_id: str
    span_id: str
    source: EvidenceRef | None = None


@dataclass(frozen=True)
class CompanyRelationship:
    company: str | None
    requirement_id: str
    status: RelationshipStatus
    statement: str
    rationale: str
    finding_ids: tuple[str, ...] = ()
    direct_history_finding_id: str | None = None
    reviewed: tuple[ReviewedSpan, ...] = ()
    mechanism: str | None = None

    @property
    def result_id(self) -> str:
        """A named mechanism has its own outcome within the compiled criterion."""
        if self.mechanism is None:
            return self.requirement_id
        import hashlib

        mechanism = " ".join(self.mechanism.casefold().split())
        return f"{self.requirement_id}.{hashlib.sha256(mechanism.encode()).hexdigest()[:12]}"


def complete_review(corpus, locations, reviewed: tuple[ReviewedSpan, ...]) -> bool:
    """Check a semantic review against the canonical span inventory for every location."""
    from evidenceroute.research.rlm.environment import MAX_CHUNK_ROWS
    from evidenceroute.research.rlm.spans import passage_spans

    if not locations or not reviewed:
        return False
    supplied = {(item.chunk_id, item.span_id): item.source for item in reviewed}
    if len(supplied) != len(reviewed):
        return False
    found = set()
    for pair in locations:
        offset = 0
        while True:
            page = corpus.read_chunks(pair.document_id, pair.section_id, offset=offset, limit=MAX_CHUNK_ROWS)
            for chunk in page.items:
                spans = {(chunk.chunk_id, span) for span in passage_spans(chunk.text)}
                if not spans <= supplied.keys() or any(
                    supplied[locator] is not None and supplied[locator] != EvidenceRef.from_chunk(chunk)
                    for locator in spans
                ):
                    return False
                found.update(spans)
            if page.next_offset is None:
                break
            offset = page.next_offset
    return bool(found) and found == supplied.keys()


def validate_company_relationship(record: CompanyRelationship, slot, findings: Mapping[str, Finding], corpus,
                                  *, eligible_ids: set[str] | None = None, dependencies=(), check_context=False) -> None:
    """Validate proof shape and provenance. The recorded semantic judgment is model-reported."""
    from evidenceroute.research.rlm.findings import (
        evidence_passages, grounded_finding, unsupported_amount, unsupported_assertion,
    )
    from evidenceroute.research.rlm.obligations import slot_id, text_has_period

    if record.company != slot.company or record.requirement_id != slot_id(slot):
        raise ValueError("wrong_relationship_scope")
    if len(set(record.finding_ids)) != len(record.finding_ids) or any(
        fid not in findings or eligible_ids is not None and fid not in eligible_ids for fid in record.finding_ids
    ):
        raise ValueError("unacknowledged_relationship_reference")
    bound = tuple(findings[fid] for fid in record.finding_ids)
    if any(not slot.in_scope(item) or not grounded_finding(item) or any(not e.span_id for e in item.evidence)
           for item in bound):
        raise ValueError("wrong_relationship_source")
    if slot.requires_relationship:
        if not record.rationale.strip() or not record.statement.strip():
            raise ValueError("missing_relationship_assessment")
        if record.mechanism is not None and (not record.mechanism.strip() or not bound):
            raise ValueError("unbound_relationship_mechanism")
        if check_context and record.status not in relationship_statuses(slot, corpus):
            raise ValueError("status_not_allowed_for_criterion")
        matches = {slot_id(dep) for dep in dependencies if any(dep.support(item) for item in bound)}
        if bound and any(not any(dep.support(item) for dep in dependencies) for item in bound):
            raise ValueError("nonresponsive_relationship_observation")
        if record.status in {"relationship_established", "existing_or_unchanged", "supported_change",
                             "different_mechanisms", "expanded_description", "changed_qualifier", "conflicting"}:
            if len(slot.dependencies) < 2 or set(slot.dependencies) != matches:
                raise ValueError("missing_relationship_dependency")
        if (record.status in {"expanded_description", "changed_qualifier"}
                or check_context and record.status in {"different_mechanisms", "supported_change", "confirmed_novelty"}) \
                and missing_comparison_context(bound, corpus):
            raise ValueError("incomplete_comparison_context")
        if record.status == "confirmed_novelty" and record.direct_history_finding_id:
            # A period mention and a provider label cannot certify explicit reporting history.
            raise ValueError("direct_history_requires_semantic_verification")
    scope_years = {corpus.get_filing(pair.document_id).fiscal_year for pair in slot.locations}
    years = {item.evidence[0].source.fiscal_year for item in bound}
    known = set(record.finding_ids)
    direct = record.direct_history_finding_id
    if direct and (record.status != "confirmed_novelty" or direct not in known):
        raise ValueError("invalid_history_reference")
    quotes = evidence_passages(part for item in bound for part in item.evidence)
    if bound and (unsupported_amount(record.statement, quotes) or unsupported_assertion(record.statement, quotes, years)):
        raise ValueError("unsupported_relationship_statement")
    if slot.requirement.relation == "novelty" and record.status in {
        "relationship_established", "supported_change", "different_mechanisms",
    }:
        raise ValueError("novelty_requires_separate_assessment")
    if record.status in {"relationship_established", "existing_or_unchanged", "supported_change",
                         "expanded_description", "changed_qualifier", "conflicting"}:
        required_years = {item.evidence[0].source.fiscal_year for item in bound
                          if item.analysis_status == "analyzed" or record.status == "conflicting"}
        if (not slot.requires_relationship or len(scope_years) > 1) and (
            len(scope_years) < 2 or not scope_years <= required_years
        ):
            raise ValueError("missing_relationship_period")
    if record.status == "possible_change" and (not scope_years or max(scope_years) not in years):
        raise ValueError("missing_later_evidence")
    if record.status == "confirmed_novelty":
        if (slot.requirement.relation != "novelty" or len(scope_years) < 2 or not any(
            finding.analysis_status == "analyzed" and finding.evidence[0].source.fiscal_year == max(scope_years)
            for finding in bound
        )):
            raise ValueError("missing_novelty_evidence")
        earlier = [pair for pair in slot.locations if corpus.get_filing(pair.document_id).fiscal_year != max(scope_years)]
        if direct:
            finding = findings[direct]
            history = " ".join(evidence.quote for evidence in finding.evidence)
            from evidenceroute.research.rlm.obligations import _words

            criterion = {word for word in _words(slot.requirement.subject) if len(word) >= 4}
            same_criterion = not criterion or bool(criterion & _words(history))
            states_history = any(
                text_has_period(str(min(scope_years)), evidence.quote)
                or re.search(r"\b(?:first-ever|for the first time ever|first introduced|did not appear|was not present)\b",
                             evidence.quote, re.I)
                for evidence in finding.evidence
            )
            if (finding.evidence[0].source.fiscal_year != max(scope_years) or not states_history or not same_criterion):
                raise ValueError("history_reference_missing_earlier_period")
            earlier_findings = [
                item for item in findings.values()
                if item.evidence and item.evidence[0].source.fiscal_year != max(scope_years)
            ]
            if any(criterion and criterion & _words(" ".join(part.quote for part in item.evidence))
                   for item in earlier_findings):
                raise ValueError("earlier_criterion_already_observed")
        elif not complete_review(corpus, earlier, record.reviewed):
            raise ValueError("incomplete_earlier_semantic_review")
        elif slot.requires_relationship and any(
            dep.source and dep.source.filing_year < max(scope_years) and dep.support(item)
            for dep in dependencies for item in findings.values()
        ):
            # Until the earlier observations have mechanism-specific adjudication, absence is unresolved.
            raise ValueError("earlier_counterevidence_unresolved")
    elif record.status == "no_qualifying_evidence":
        if len(scope_years) < 2 or not complete_review(corpus, slot.locations, record.reviewed):
            raise ValueError("incomplete_semantic_review")
    elif record.reviewed:
        raise ValueError("unexpected_review_proof")
