"""Source and question-level obligations and their evidence lifecycle."""

from __future__ import annotations

import re
from dataclasses import dataclass, field

from evidenceroute.research.rlm.coverage import SectionTarget
from evidenceroute.research.rlm.discovery import _MEASURE_QUALIFIERS, _SECTION_ALIASES
from evidenceroute.research.rlm.environment import CorpusEnvironment
from evidenceroute.research.rlm.findings import Finding, _CAUSAL, finding_signature, quantities
from evidenceroute.research.rlm.planning import InformationRequirement, ResearchPlan
from evidenceroute.research.rlm.synthesis import SourceOperand, distinct_operand_support
from evidenceroute.research.rlm.tools import EvidenceRef
from evidenceroute.retrieval.tokenization import tokenize


_CHANGE = re.compile(r"\b(?:increas\w*|decreas\w*|rose|ris(?:e|ing)|fell|fall\w*|declin\w*|"
                     r"grew|grow\w*|drop\w*|down|up|flat|unchanged|compar\w*|versus|vs)\b"
                     r"|\bfrom\b.{0,90}\bto\b", re.I)
_RELATION = re.compile(r"\b(?:use[sd]?|using|rely|relies|reliance|depend\w*|suppl\w*|"
                       r"provid\w*|support\w*|includ\w*|incorporat\w*|integrat\w*|"
                       r"contribut\w*|account\w* for|acquir\w*|enabl\w*|affect\w*|"
                       r"responsib\w*|partner\w*|manufactur\w*|work\w* with|role in)\b", re.I)
_METRIC = re.compile(r"\b(?:revenue|sales|income|profit|loss|margin|cost|spending|expense|"
                     r"units?|volume|headcount|capacity|cash flow|debt|assets?|share|rate)s?\b", re.I)
_BETWEEN_YEARS = re.compile(r"\b(?:from|between)\s+((?:FY\s*)?(?:19|20)\d{2})\s+"
                            r"(?:to|and)\s+((?:FY\s*)?(?:19|20)\d{2})\b", re.I)
_STOP = frozenset({"the", "a", "an", "in", "of", "on", "and", "as", "to", "for", "by", "s", "its",
                   "segment", "role", "stated", "fiscal", "year", "report", "annual",
                   "was", "were", "is", "are", "from", "with", "that", "this"})
_CLAUSES = re.compile(r"(?<=[.!?])\s+|\n+|;\s*|\s+(?:while|whereas|but)\s+"
                      r"|\s+and\s+(?=(?:an?\s+)?\d)", re.I)
_CAUSAL_LINK = re.compile(
    _CAUSAL.pattern + r"|\b(?:cited|reasons?\b.{0,55}\b(?:was|were)|explained by)\b", re.I
)
_ANAPHORA = re.compile(r"^(?:the|this|that|these|those|it)\b", re.I)
_EXPLICIT_YEAR = re.compile(r"(?<!\d)(?:19|20)\d{2}(?!\d)")


def _words(text: str) -> frozenset[str]:
    return frozenset(word.removesuffix("s") if len(word) > 4 and not word.endswith("ss") else word
                     for word in tokenize(text) if word not in _STOP and not word.isdigit())


def _period_in(period: str, text: str) -> bool:
    year = re.fullmatch(r"(?:FY\s*|fiscal\s+)?((?:19|20)\d{2})", period, re.I)
    pattern = (r"(?<!\d)" + year[1] + r"(?!\d)" if year else
               r"\b" + r"\W+".join(map(re.escape, tokenize(period, remove_stopwords=False))) + r"\b")
    return bool(re.search(pattern, text, re.I))


def _measured_clause(clause: str, subject: frozenset[str]) -> bool:
    words = [word.removesuffix("s") if len(word) > 4 and not word.endswith("ss") else word
             for word in tokenize(clause)]
    # For a general measure, exclude components that immediately qualify it.
    # A qualified measure named by the request keeps its qualifier.
    return any(word in subject and (index == 0 or words[index - 1] not in _MEASURE_QUALIFIERS
                                    or words[index - 1] in subject or words[index - 1] == "segment")
               for index, word in enumerate(words) if _METRIC.fullmatch(word))


def _fallback_requirements(plan: ResearchPlan) -> tuple[InformationRequirement, ...]:
    """Handle explicit quantitative and multi-part requests in older intents."""
    clauses = re.split(r"\s*,?\s+and\s+(?=(?:what|why|how|whether)\b)|[;?]\s*",
                       plan.intent.question.strip(), flags=re.I)
    requirements = []
    last_metric = None
    named_sections = () if "section_ids" in plan.intent.inferred_fields else plan.intent.section_ids
    for clause in filter(None, clauses):
        section = next((sid for sid in named_sections for alias in _SECTION_ALIASES.get(sid, ())
                        if re.search(rf"\b{re.escape(alias)}\b", clause, re.I)), None)
        metric = re.search(r"\b(?:how did|how has|why did|how much (?:did|was)|what (?:was|were|is))\s+(.+?)"
                           r"(?:\s+(?:chang\w*|increas\w*|decreas\w*|declin\w*|from|between|in|during)\b|$)",
                           clause, re.I)
        periods = _BETWEEN_YEARS.search(clause)
        if metric and periods and _METRIC.search(metric[1]):
            subject = re.sub(r"^.*?['’]s\s+", "", metric[1])
            if len(subject) <= 100:
                last_metric = subject
                requirements.append(InformationRequirement(kind="change", subject=subject, periods=periods.groups(),
                                                           section_id=section))
        elif re.search(r"\b(?:why|what (?:reason|explanation|caused|drove))\b", clause, re.I) and (
            subject := last_metric or (re.sub(r"^.*?['’]s\s+", "", metric[1]) if metric and _METRIC.search(metric[1]) else "")
        ) and len(subject) <= 100:
            requirements.append(InformationRequirement(kind="explanation", subject=subject, section_id=section,
                                per_source=bool(re.search(r"\b(?:each|both|every)\b", clause, re.I))))
        elif role := re.search(r"\brole of\s+(.{1,100}?)(?:\s+in\b|$)", clause, re.I):
            if subject := role[1].strip(" .,"):
                requirements.append(InformationRequirement(kind="relationship", subject=subject, section_id=section))
        elif contribution := re.search(r"\b([\w.-]+)\s+contribut\w*\s+to\s+([\w -]{1,80})", clause, re.I):
            if _METRIC.search(contribution[2]):
                requirements.append(InformationRequirement(kind="value", subject=contribution[2].strip(),
                                                           related=contribution[1], section_id=section))
        elif metric and re.search(r"\b(?:how much|what was)\b", clause, re.I) and _METRIC.search(metric[1]):
            subject = re.sub(r"^.*?['’]s\s+", "", metric[1])
            if len(subject) <= 100:
                last_metric = subject
                reporting_period = re.search(r"\b(?:in|during|for)\s+((?:FY|fiscal )?\s*(?:19|20)\d{2})\b",
                                             clause[metric.start(1) + len(metric[1]):], re.I)
                requirements.append(InformationRequirement(kind="value", subject=subject, section_id=section,
                                                           periods=reporting_period.groups() if reporting_period else ()))
    return tuple(dict.fromkeys(requirements))


@dataclass(frozen=True)
class InformationSlot:
    requirement: InformationRequirement
    locations: tuple[SectionTarget, ...]
    source: SourceOperand | None = None

    def rank(self, text: str, filing_year: int | None = None, *, answer: bool = False) -> tuple[int, int, int]:
        """Rank local metric, relation and reporting-period signals."""
        item = self.requirement
        subject = _words(item.subject)
        related = _words(item.related or "")
        words = _words(text)
        overlap = len((subject | related) & words)
        clauses = self.responsive_clauses(text, require_change=answer or not item.periods)
        use_filing_year = filing_year is not None and (item.kind == "change" or
                                                      not any(_EXPLICIT_YEAR.search(clause) for clause in clauses))
        period_count = sum(_period_in(period, text) or use_filing_year
                           and _period_in(period, str(filing_year)) for period in item.periods)
        direct = bool(clauses)
        # A comparison may bind different filing excerpts at synthesis. A
        # single-period value must already be attached to its requested period.
        if item.kind != "change" or answer:
            direct &= period_count == len(item.periods)
        return (int(direct), period_count, overlap)

    def responsive_clauses(self, text: str, *, require_change: bool = False) -> tuple[str, ...]:
        item = self.requirement
        subject, related = _words(item.subject), _words(item.related or "")
        if not subject:
            return ()
        direct = []
        previous = ""
        for clause in filter(None, _CLAUSES.split(text)):
            words = _words(clause)
            on_subject = subject | related <= words
            if item.kind in {"value", "change"}:
                has_value = bool(quantities(clause, include_counts=True))
                qualified = not _METRIC.search(item.subject) or _measured_clause(clause, subject)
                cue = (_CHANGE.search(clause) or not require_change if item.kind == "change"
                       else not related or _RELATION.search(clause))
                if on_subject and has_value and qualified and cue:
                    direct.append(clause)
            elif item.kind == "explanation":
                for cue in _CAUSAL_LINK.finditer(clause):
                    before = clause[max(0, cue.start() - 115):cue.start()]
                    anchor = _words(before)
                    if subject | related <= anchor or (
                        subject | related <= _words(previous) and _ANAPHORA.match(before) and
                        (not _METRIC.search(before) or subject.intersection(anchor))
                    ):
                        direct.append(clause)
                        break
            elif on_subject and (item.kind == "description" or _RELATION.search(clause)):
                direct.append(clause)
            previous = clause
        return tuple(direct)

    def support(self, finding: Finding, *, analyzed_only: bool = True) -> tuple[str, ...]:
        first = finding.evidence[0].source
        if (SectionTarget(first.document_id, first.section_id) not in self.locations
                or (analyzed_only and (finding.analysis_status != "analyzed" or finding.conflict))
                or self.source and self.source.period_text
                and not any(self.source.period_text in item.quote for item in finding.evidence)):
            return ()
        # Reporting periods may be supplied by canonical filing metadata. Join
        # only adjoining spans in the same chunk to handle a split antecedent.
        passages = []
        previous = None
        for item in sorted(finding.evidence, key=lambda item: (
            item.source.chunk_id, int(item.span_id.split(":")[0]) if item.span_id else 0
        )):
            passages.append(item.quote)
            if item.span_id and previous and previous.span_id and item.source == previous.source:
                gap = int(item.span_id.split(":")[0]) - int(previous.span_id.split(":")[1])
                if 0 <= gap <= 8:
                    passages.append(previous.quote + " " + item.quote)
            previous = item
        return tuple(text for text in passages if self.rank(text, first.fiscal_year)[0]
                     and self.rank(finding.claim, first.fiscal_year)[0])

    def evidence_periods(self, findings: tuple[Finding, ...]) -> set[str]:
        return {period for finding in findings for text in self.support(finding) for period in self.requirement.periods
                if _period_in(period, text) or _period_in(period, str(finding.evidence[0].source.fiscal_year))}

    def covered(self, findings: tuple[Finding, ...], answer: str | None = None) -> bool:
        matches = [(text, finding.evidence[0].source.fiscal_year)
                   for finding in findings for text in self.support(finding)]
        if not matches:
            return False
        item = self.requirement
        if not all(any(_period_in(period, text) or _period_in(period, str(year)) for text, year in matches)
                   for period in item.periods):
            return False
        if answer is None:
            return True
        if not self.rank(answer, answer=True)[0]:
            return False
        clauses = self.responsive_clauses(answer)
        if self.source:
            if self.source.period_text and not _period_in(self.source.period_text, answer):
                return False
            clauses = tuple(clause for clause in clauses if (
                _period_in(str(self.source.filing_year), clause) or _period_in(self.source.ticker, clause)
                or re.search(r"\b(?:both|each|all)\s+(?:(?:fiscal|annual)\s+)?"
                             r"(?:years?|issuers?|companies|reports?|filings?|sections?)\b", clause, re.I)
            ))
            if not clauses:
                return False
        if item.kind in {"value", "change"}:
            values = set().union(*(quantities(clause, include_counts=True) for clause in clauses))
            evidence_values = set().union(*(quantities(clause, include_counts=True) for text, _ in matches
                                            for clause in self.responsive_clauses(text)))
            if not values & evidence_values:
                return False
            if item.kind == "change" and len(item.periods) > 1:
                # If an exact comparison gives both levels, require those
                # levels in the answer. A rate alone can support a comparison
                # when the excerpts provide no pair of levels.
                pairs = [level for text, year in matches
                         if all(_period_in(period, text) or _period_in(period, str(year)) for period in item.periods)
                         for clause in self.responsive_clauses(text)
                         for unit in ("currency", "count")
                         for level in [{value for value in quantities(clause, include_counts=True) if value[0] == unit}]
                         if len(level) == 2]
                if pairs and not any(pair <= values for pair in pairs):
                    return False
        if item.kind == "explanation":
            def reason_words(passages: tuple[str, ...]) -> set[str]:
                return set().union(*(_words(text[cue.end():]) for text in passages
                                     for cue in _CAUSAL_LINK.finditer(text)))

            reasons = reason_words(tuple(clause for text, _ in matches for clause in self.responsive_clauses(text)))
            if not (reasons - _words(item.subject)) & reason_words(clauses):
                return False
        if item.kind in {"description", "relationship"}:
            subject = _words(item.subject) | _words(item.related or "")
            evidence_words = set().union(*(_words(clause) for text, _ in matches
                                           for clause in self.responsive_clauses(text)))
            content = evidence_words - subject - {"describ", "describe", "discuss", "discus", "include", "use", "used"}
            if not content.intersection(_words(" ".join(clauses))):
                return False
        return True


@dataclass(frozen=True)
class InformationProgress:
    slot: InformationSlot
    validated_findings: tuple[str, ...] = ()
    synthesis_acknowledged: tuple[str, ...] = ()
    selected_findings: tuple[str, ...] = ()
    gap: str | None = None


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


def compile_information(plan: ResearchPlan, obligations: tuple[Obligation, ...]) -> tuple[InformationSlot, ...]:
    if plan.intent.objective != "review":
        return ()
    requirements = list(plan.intent.information_requirements)
    for explicit in _fallback_requirements(plan):
        match = next((index for index, item in enumerate(requirements)
                      if item.kind == explicit.kind and _words(item.subject) == _words(explicit.subject)
                      and (item.related is None or explicit.related is None
                           or _words(item.related) == _words(explicit.related))
                      and (item.section_id is None or explicit.section_id is None or item.section_id == explicit.section_id)),
                     None)
        if match is None:
            requirements.append(explicit)
        else:
            item = requirements[match]
            requirements[match] = item.model_copy(update={
                "periods": explicit.periods if len(explicit.periods) > len(item.periods) else item.periods,
                "section_id": explicit.section_id or item.section_id,
                "related": explicit.related or item.related,
                "per_source": explicit.per_source or item.per_source,
            })
    slots = []
    for item in requirements:
        sources = [obligation for obligation in obligations
                   if item.section_id in (None, obligation.operand.section_id)]
        if item.per_source and sources:
            slots.extend(InformationSlot(item, source.locations, source.operand) for source in sources)
        else:
            locations = tuple(dict.fromkeys(pair for source in sources for pair in source.locations))
            slots.append(InformationSlot(item, locations))
    return tuple(dict.fromkeys(slots))


@dataclass
class ObligationLedger:
    obligations: tuple[Obligation, ...]
    retrieved: dict[SectionTarget, set[str]] = field(default_factory=dict)
    acknowledged: dict[SectionTarget, set[str]] = field(default_factory=dict)
    findings: dict[str, Finding] = field(default_factory=dict)
    synthesis_acknowledged: set[str] = field(default_factory=set)
    selected: set[str] = field(default_factory=set)
    prior_ids: set[str] = field(default_factory=set)
    information: tuple[InformationSlot, ...] = ()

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

    def unresolved(self, partitions: tuple[SectionTarget, ...], findings: tuple[Finding, ...]) -> tuple[InformationSlot, ...]:
        scope = set(partitions)
        return tuple(item for item in self.information if scope.intersection(item.locations) and not item.covered(findings))

    def next_locations(self, slot: InformationSlot) -> tuple[SectionTarget, ...]:
        """For a multi-period gap, prefer the authorized filings for missing years."""
        known_periods = slot.evidence_periods(tuple(self.findings.values()))
        missing = set(slot.requirement.periods) - known_periods
        if not known_periods or not missing:
            return slot.locations
        sources = [item for item in self.obligations
                   if any(_period_in(period, str(item.operand.filing_year)) for period in missing)]
        locations = tuple(pair for pair in slot.locations if any(pair in item.locations for item in sources))
        return locations or slot.locations

    def distinct_findings(self) -> tuple[Finding, ...]:
        """Keep one representative per claim and preserve additional requirement or period support."""
        unique = {}
        for finding in sorted(self.findings.values(), key=lambda f: (f.analysis_status != "analyzed", bool(f.uncertainty))):
            key = (finding_signature(finding), tuple(item.operand for item in self.obligations if item.accepts(finding)),
                   tuple(max((slot.rank(text, finding.evidence[0].source.fiscal_year)
                              for text in slot.support(finding, analyzed_only=False)), default=(0, 0, 0))
                         for slot in self.information),
                   frozenset(quantities(" ".join(e.quote for e in finding.evidence))))
            unique.setdefault(key, finding)
        return tuple(unique.values())

    def information_progress(self, conclusions=()) -> tuple[InformationProgress, ...]:
        findings = self.distinct_findings()
        rows = []
        for slot in self.information:
            validated = tuple(f.finding_id for f in findings if slot.support(f))
            offered = tuple(fid for fid in validated if fid in self.synthesis_acknowledged)
            selected = tuple(fid for fid in offered if fid in self.selected)
            answered = any(slot.covered(tuple(self.findings[b.finding_id] for b in conclusion.bindings),
                                       conclusion.statement)
                           for conclusion in conclusions if conclusion.disposition != "insufficient_evidence")
            gap = (None if answered else "unavailable_source" if not slot.locations
                   else "no_responsive_evidence" if not slot.covered(tuple(self.findings[fid] for fid in validated))
                   else "not_delivered_to_synthesis" if not slot.covered(tuple(self.findings[fid] for fid in offered))
                   else "not_addressed_in_answer")
            rows.append(InformationProgress(slot, validated, offered, selected, gap))
        return tuple(rows)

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
