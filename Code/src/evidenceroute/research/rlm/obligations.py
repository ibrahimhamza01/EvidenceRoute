"""Canonical source obligations and their evidence lifecycle."""

from __future__ import annotations

from dataclasses import dataclass, field

from evidenceroute.research.rlm.coverage import SectionTarget
from evidenceroute.research.rlm.environment import CorpusEnvironment
from evidenceroute.research.rlm.findings import Finding
from evidenceroute.research.rlm.planning import ResearchPlan
from evidenceroute.research.rlm.synthesis import SourceOperand, distinct_operand_support
from evidenceroute.research.rlm.tools import EvidenceRef


@dataclass(frozen=True)
class Obligation:
    operand: SourceOperand
    locations: tuple[SectionTarget, ...]
    unavailable: str | None = None

    def accepts(self, finding: Finding) -> bool:
        source = finding.evidence[0].source
        return (SectionTarget(source.document_id, source.section_id) in self.locations
                and (self.operand.period_text is None
                     or any(self.operand.period_text in item.quote for item in finding.evidence)))


@dataclass(frozen=True)
class ObligationProgress:
    obligation: Obligation
    retrieved_chunks: tuple[str, ...] = ()
    acknowledged_chunks: tuple[str, ...] = ()
    validated_findings: tuple[str, ...] = ()
    synthesis_acknowledged: tuple[str, ...] = ()
    selected_findings: tuple[str, ...] = ()
    gap: str | None = None


def compile_obligations(plan: ResearchPlan, corpus: CorpusEnvironment) -> tuple[Obligation, ...]:
    """Resolve required operands once. Alternative sections share a source slot."""
    operands = list(plan.intent.required_operands)
    inferred = "section_ids" in plan.intent.inferred_fields and plan.intent.objective == "review"
    filings = {pair.document_id: corpus.get_filing(pair.document_id) for pair in plan.resolved_targets}
    if not operands:
        for pair in plan.required_targets:
            filing = filings[pair.document_id]
            operands.append(SourceOperand(ticker=filing.ticker, filing_year=filing.fiscal_year,
                                          section_id=None if inferred else pair.section_id))
    for item in plan.missing_requirements:
        if not plan.intent.required_operands:
            operands.append(SourceOperand(ticker=item.company, filing_year=item.fiscal_year,
                                          section_id=None if inferred else item.section_id))
    result = []
    for operand in dict.fromkeys(operands):
        sources = tuple(pair for pair in plan.resolved_targets if
                        (filings[pair.document_id].ticker, filings[pair.document_id].fiscal_year)
                        == (operand.ticker, operand.filing_year)
                        and operand.section_id in (None, pair.section_id))
        reason = next((item.reason for item in plan.missing_requirements
                       if item.company.casefold() == operand.ticker.casefold()
                       and item.fiscal_year == operand.filing_year
                       and operand.section_id in (None, item.section_id)), "unresolved_source")
        result.append(Obligation(operand, sources, None if sources else reason))
    return tuple(result)


@dataclass
class ObligationLedger:
    obligations: tuple[Obligation, ...]
    retrieved: dict[SectionTarget, set[str]] = field(default_factory=dict)
    acknowledged: dict[SectionTarget, set[str]] = field(default_factory=dict)
    findings: dict[str, Finding] = field(default_factory=dict)
    synthesis_acknowledged: set[str] = field(default_factory=set)
    selected: set[str] = field(default_factory=set)
    prior_ids: set[str] = field(default_factory=set)

    def observe(self, refs: tuple[EvidenceRef, ...], *, acknowledged: bool = False) -> None:
        store = self.acknowledged if acknowledged else self.retrieved
        for ref in refs:
            store.setdefault(SectionTarget(ref.document_id, ref.section_id), set()).add(ref.chunk_id)

    def retain(self, findings: tuple[Finding, ...], *, prior: bool = False) -> None:
        self.findings.update((item.finding_id, item) for item in findings)
        if prior:
            self.prior_ids.update(item.finding_id for item in findings)

    def for_scope(self, partitions: tuple[SectionTarget, ...]) -> tuple[Obligation, ...]:
        scope = set(partitions)
        return tuple(item for item in self.obligations if scope.intersection(item.locations))

    def represented(self, obligations: tuple[Obligation, ...], findings: tuple[Finding, ...]) -> bool:
        return bool(obligations) and distinct_operand_support(
            tuple(item.operand for item in obligations),
            {item.operand: {f.finding_id for f in findings if item.accepts(f)} for item in obligations},
        )

    def progress(self) -> tuple[ObligationProgress, ...]:
        rows = []
        for item in self.obligations:
            retrieved = tuple(sorted(set().union(*(self.retrieved.get(pair, ()) for pair in item.locations))))
            delivered = tuple(sorted(set().union(*(self.acknowledged.get(pair, ()) for pair in item.locations))))
            validated = tuple(fid for fid, finding in self.findings.items() if item.accepts(finding))
            offered = tuple(fid for fid in validated if fid in self.synthesis_acknowledged)
            selected = tuple(fid for fid in offered if fid in self.selected)
            gap = item.unavailable or (
                None if selected else "unselected" if offered else "not_delivered_to_synthesis" if validated
                else "no_validated_evidence" if delivered else "not_acknowledged" if retrieved else "not_retrieved"
            )
            rows.append(ObligationProgress(item, retrieved, delivered, validated, offered, selected, gap))
        return tuple(rows)


def required_for_answer(plan: ResearchPlan, obligations: tuple[Obligation, ...]) -> tuple[SourceOperand, ...]:
    intent = plan.intent
    multiple_explicit_sources = (
        intent.company_selection == "explicit" and len(set(plan.requested_companies)) > 1
        or "fiscal_years" not in intent.inferred_fields and len(set(intent.fiscal_years)) > 1
        or "section_ids" not in intent.inferred_fields and len(set(intent.section_ids)) > 1
    )
    if intent.comprehensive or intent.required_operands or multiple_explicit_sources:
        return tuple(item.operand for item in obligations)
    return ()
