"""Source and question-level obligations and their evidence lifecycle."""

from __future__ import annotations

import hashlib
import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field, replace

from evidenceroute.research.rlm.comparison import CompanyRelationship, RESOLVED_RELATIONSHIPS

from evidenceroute.research.rlm.coverage import SectionTarget
from evidenceroute.research.rlm.discovery import CorpusScan, _MEASURE_QUALIFIERS, _SECTION_ALIASES
from evidenceroute.research.rlm.environment import CorpusEnvironment
from evidenceroute.research.rlm.findings import BoundRequirementAssessment, Finding, _CAUSAL, evidence_passages, finding_signature, normalized_claim, quantities
from evidenceroute.research.rlm.planning import InformationRequirement, ResearchIntent, ResearchPlan
from evidenceroute.research.rlm.spans import passage_spans
from evidenceroute.research.rlm.synthesis import (
    BoundDifference, SourceOperand, distinct_operand_support, measurement_matches,
)
from evidenceroute.research.rlm.tools import EvidenceRef
from evidenceroute.retrieval.tokenization import tokenize


INFORMATION_VERSION = 6

_CHANGE = re.compile(r"\b(?:increas\w*|decreas\w*|rose|ris(?:e|ing)|fell|fall\w*|declin\w*|"
                     r"grew|grow\w*|drop\w*|down|up|flat|unchanged|compar\w*|versus|vs)\b"
                     r"|\bfrom\b.{0,90}\bto\b", re.I)
_RELATION = re.compile(r"\b(?:use[sd]?|using|rely|relies|reliance|depend\w*|suppl\w*|"
                       r"provid\w*|support\w*|includ\w*|incorporat\w*|integrat\w*|"
                       r"contribut\w*|account\w* for|acquir\w*|enabl\w*|affect\w*|"
                       r"responsib\w*|partner\w*|manufactur\w*|work\w* with|role in)\b", re.I)
_METRIC = re.compile(r"\b(?:revenue|sales|income|profit|loss|margin|cost|spending|expense|"
                     r"units?|volume|headcount|capacity|cash flow|debt|assets?|share|rate)s?\b", re.I)
_QUALITATIVE = re.compile(
    r"\b(?:polic(?:y|ies)|governance|restructur\w*|(?:organizational|business|reporting|segment) structure)\b", re.I,
)
_SIZE_REQUEST = re.compile(r"\b(?:how (?:many|much)|by what (?:amount|percentage)|percentage change)\b", re.I)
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


def _stem(word: str) -> str:
    for suffix in ("ation", "tion", "ing", "ed", "es"):
        if word.endswith(suffix) and len(word) - len(suffix) >= 4:
            return word[:-len(suffix)]
    if len(word) > 4 and word.endswith("s") and not word.endswith("ss"):
        return word[:-1]
    return word


def _words(text: str) -> frozenset[str]:
    return frozenset(word.removesuffix("s") if len(word) > 4 and not word.endswith("ss") else word
                     for word in tokenize(text) if word not in _STOP and not word.isdigit())


def _covers_terms(needed: frozenset[str], text: str) -> bool:
    """Ranking-only stem match. It does not decide whether a claim is supported."""
    if not needed:
        return True
    have = [_stem(word) for word in tokenize(text) if word not in _STOP]
    for need in needed:
        stem = _stem(need)
        if any(stem == got or (len(stem) >= 5 and len(got) >= 5 and (got.startswith(stem) or stem.startswith(got)))
               for got in have):
            continue
        return False
    return True


def _term_overlap(needed: frozenset[str], text: str) -> int:
    """How many requested terms appear, counting inflections such as contributed and contribution."""
    if not needed:
        return 0
    have = [_stem(word) for word in tokenize(text) if word not in _STOP]
    count = 0
    for need in needed:
        stem = _stem(need)
        if any(stem == got or (len(stem) >= 5 and len(got) >= 5 and (got.startswith(stem) or stem.startswith(got)))
               for got in have):
            count += 1
    return count


def _period_label(period: str) -> tuple[str, str] | None:
    """Return ``(year, fiscal|calendar|unspecified)`` for an equivalent reporting-period expression."""
    text = " ".join(period.split())
    fiscal = re.fullmatch(r"(?:fy|fiscal(?:\s+year)?)\s*((?:19|20)\d{2})", text, re.I)
    if fiscal:
        return fiscal.group(1), "fiscal"
    calendar = re.fullmatch(r"calendar(?:\s+year)?\s*((?:19|20)\d{2})", text, re.I)
    if calendar:
        return calendar.group(1), "calendar"
    bare = re.fullmatch(r"((?:19|20)\d{2})", text)
    if bare:
        return bare.group(1), "unspecified"
    return None


def _year_mentions(text: str, year: str) -> list[tuple[str, bool]]:
    """Each mention is ``(fiscal|calendar|bare, comparative_only)``."""
    mentions = []
    for match in re.finditer(rf"(?<!\d){year}(?!\d)", text):
        local = text[max(0, match.start() - 24):match.end() + 16]
        pre = text[max(0, match.start() - 48):match.start()]
        kind = ("calendar" if re.search(r"\bcalendar(?:\s+year)?\b", local, re.I)
                else "fiscal" if re.search(r"\b(?:fy|fiscal)\b", local, re.I) else "bare")
        comparative = bool(re.search(
            r"(?:\bcompared (?:with|to|against)|\bversus\b|\bvs\.?|\brelative to)\s*$", pre, re.I,
        ))
        mentions.append((kind, comparative))
    return mentions


def _period_in(period: str, text: str, *, reporting_only: bool = False) -> bool:
    year_end = re.fullmatch(r"(?:at )?(?:the )?(?:end of|year[- ]end) ((?:19|20)\d{2})", period, re.I)
    if year_end:
        year = year_end[1]
        return bool(re.search(rf"\b(?:December\s+31,?\s+{year}|{year}[- ]year[- ]end|"
                              rf"year[- ]end(?: of)? {year}|end of {year})\b", text, re.I))
    label = _period_label(period)
    if label is None:
        pattern = r"\b" + r"\W+".join(map(re.escape, tokenize(period, remove_stopwords=False))) + r"\b"
        return bool(re.search(pattern, text, re.I))
    year, kind = label
    mentions = _year_mentions(text, year)
    if not mentions:
        return False

    def compatible(mention_kind: str) -> bool:
        if kind == "fiscal":
            return mention_kind != "calendar"
        if kind == "calendar":
            return mention_kind != "fiscal"
        return True

    usable = [(mention_kind, comparative) for mention_kind, comparative in mentions if compatible(mention_kind)]
    if reporting_only:
        usable = [item for item in usable if not item[1]]
    return bool(usable)


def _filing_reports(period: str, filing_year: int | None) -> bool:
    """A filing's fiscal year satisfies a fiscal or unspecified period, not a calendar period."""
    if filing_year is None:
        return False
    label = _period_label(period)
    if label is None:
        return _period_in(period, str(filing_year))
    year, kind = label
    return year == str(filing_year) and kind != "calendar"


def text_has_period(period: str | None, text: str) -> bool:
    """True when ``period`` is present, including equivalent fiscal-year wording."""
    if not period:
        return True
    if period in text:
        return True
    return _period_in(period, text)


def _content_words(text: str) -> list[str]:
    return [word.removesuffix("s") if len(word) > 4 and not word.endswith("ss") else word
            for word in tokenize(text)]


def _narrow_qualifier(word: str, subject: frozenset[str]) -> bool:
    return word in _MEASURE_QUALIFIERS and word not in subject and word != "segment"


def _measured_clause(clause: str, subject: frozenset[str]) -> bool:
    """True when the requested metric is stated, not only a component the question did not name."""
    words = _content_words(clause)
    amounts = {"million", "billion", "thousand", "percent"}
    indexes = [index for index, word in enumerate(words) if _METRIC.fullmatch(word) and word in subject]
    if not indexes:
        return False

    def narrowed(index: int) -> bool:
        if index and _narrow_qualifier(words[index - 1], subject):
            return True
        # "revenue in our security product category" names the component after the metric.
        rest = words[index + 1:]
        before_amount = next((offset for offset, word in enumerate(rest)
                               if word.isdigit() or word in amounts), len(rest))
        return any(_narrow_qualifier(word, subject) for word in rest[:before_amount][:8])

    # The first metric governs the sentence. A later component breakdown
    # ("revenue in Networking") does not turn product revenue into total revenue.
    # An explicit later total still counts.
    if not narrowed(indexes[0]):
        return True
    return any(not narrowed(index) and words[index - 1] in {"total", "overall", "consolidated"}
               for index in indexes[1:])


_COMPATIBLE_KINDS = {
    "description": frozenset({"description", "relationship"}),
    "relationship": frozenset({"description", "relationship"}),
    "value": frozenset({"value"}),
    "change": frozenset({"change"}),
    "difference": frozenset({"difference"}),
    "explanation": frozenset({"explanation"}),
}


def _same_component(existing: InformationRequirement, explicit: InformationRequirement) -> bool:
    """True when a fallback repeats a component the interpretation already covers."""
    if explicit.kind not in _COMPATIBLE_KINDS[existing.kind]:
        return False
    if existing.section_id and explicit.section_id and existing.section_id != explicit.section_id:
        return False
    left = _words(existing.subject) | _words(existing.related or "")
    right = _words(explicit.subject) | _words(explicit.related or "")
    if not left or not right:
        return False
    return right <= left or left <= right


def slot_id(slot: "InformationSlot") -> str:
    """Stable identifier for one information requirement and its source, when per-source."""
    item = slot.requirement
    source = ""
    if slot.source is not None:
        source = f"{slot.source.ticker}:{slot.source.filing_year}:{slot.source.section_id or ''}"
    raw = "|".join((
        item.kind, item.subject.casefold(), (item.related or "").casefold(),
        ",".join(item.periods), item.section_id or "", "1" if item.per_source else "0", source,
    ))
    if item.scope or item.relation or slot.company or slot.dependency_of:
        raw += "|" + "|".join((item.effective_scope, item.relation or "", slot.company or "", slot.dependency_of or ""))
    if slot.identity_version >= 6:
        raw += "|" + (item.instantiation or "") + "|" + (item.aggregation or "")
        if slot.source and slot.source.period_text:
            raw += "|" + slot.source.period_text
    return "r" + hashlib.sha256(raw.encode()).hexdigest()[:10]


def _fallback_requirements(plan: ResearchPlan, *, legacy: bool = False) -> tuple[InformationRequirement, ...]:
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
        if (metric and periods and _METRIC.search(metric[1])
                and (legacy or not (_QUALITATIVE.search(metric[1]) or re.match(r"\s*why\b", clause, re.I)))):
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


def fallback_interpreted_requirements(intent: ResearchIntent, mode: str) -> tuple[InformationRequirement, ...]:
    """Recover a single explicit topic or an older supported quantitative request."""
    question, topic = intent.question, intent.topic
    years, companies = len(set(intent.fiscal_years)), len(set(intent.companies))
    recovered = _fallback_requirements(ResearchPlan(intent, (), (), ()))
    if recovered:
        return recovered
    components = re.split(r"(?:\s*,?\s+and\s+|\?\s*)(?=(?:what|why|how|whether|which|list|compare)\b)|;",
                          question.strip().rstrip("?"), flags=re.I)
    if (len(topic) > 100 or not _words(topic).intersection(_words(question))
            or len(list(filter(str.strip, components))) > 1
            or intent.company_selection == "all" and years > 1):
        return ()
    related = mode != "review"
    instantiation = ("each_company" if related and years > 1 and companies == 1
                     else "each_source" if not related and intent.company_selection == "all" else "once")
    return (InformationRequirement(
        kind="relationship" if related else "description", subject=topic,
        scope="cross_source" if related else "source_local",
        relation=("novelty" if mode == "ai_infrastructure_comparison" else "comparison") if related else None,
        instantiation=instantiation,
    ),)


def _attachment(clause: str, subject: frozenset[str], related: frozenset[str], item: InformationRequirement) -> int:
    """Prefer a quantity on the requested entity and metric over an unrelated figure."""
    if item.kind in {"value", "change"}:
        if not quantities(clause, include_counts=True) or not _term_overlap(subject, clause):
            return 0
        if _METRIC.search(item.subject) and not _measured_clause(clause, subject):
            return 0
        if related and _covers_terms(related, clause) and _term_overlap(subject, clause):
            return 2
        return 1
    return int(bool(_term_overlap(subject | related, clause)))


@dataclass(frozen=True)
class InformationSlot:
    requirement: InformationRequirement
    locations: tuple[SectionTarget, ...]
    source: SourceOperand | None = None
    company: str | None = None
    dependency_of: str | None = None
    dependencies: tuple[str, ...] = ()
    check_measurement_scope: bool = False
    check_argument_role: bool = False
    accept_reported_change: bool = False
    identity_version: int = 5

    @property
    def requires_relationship(self) -> bool:
        return (self.identity_version >= 6 and self.requirement.effective_scope == "cross_source"
                and self.requirement.kind == "relationship")

    def packet_requirement(self) -> dict:
        row = self.requirement.model_dump(exclude_defaults=True, exclude={"per_source"})
        row["scope"] = self.requirement.effective_scope
        if self.source:
            row["source"] = self.source.model_dump(exclude_none=True)
        if self.company:
            row["company"] = self.company
        return row

    def same_local_observation(self, other: "InformationSlot") -> bool:
        """Stable slot IDs may distinguish consumers of the same assessed observation."""
        a, b = self.requirement, other.requirement
        return (self.identity_version >= 6 and other.identity_version >= 6
                and a.effective_scope == b.effective_scope == "source_local"
                and self.locations == other.locations and self.source == other.source
                and (self.company is None or other.company is None or self.company == other.company)
                and (a.kind, normalized_claim(a.subject), normalized_claim(a.related), a.periods, a.relation)
                == (b.kind, normalized_claim(b.subject), normalized_claim(b.related), b.periods, b.relation)
                and self.check_measurement_scope == other.check_measurement_scope
                and self.check_argument_role == other.check_argument_role)

    def rank(self, text: str, filing_year: int | None = None, *, answer: bool = False) -> tuple[int, int, int, int]:
        """Rank local metric, relation and reporting-period signals for retrieval ordering."""
        item = self.requirement
        subject = _words(item.subject)
        related = _words(item.related or "")
        overlap = _term_overlap(subject | related, text)
        clauses = self.responsive_clauses(text, require_change=answer or not item.periods)
        use_filing_year = filing_year is not None and (item.kind == "change" or
                                                      not any(_EXPLICIT_YEAR.search(clause) for clause in clauses))
        reporting_only = item.kind == "value"
        period_count = sum(
            _period_in(period, text, reporting_only=reporting_only)
            or (use_filing_year and _filing_reports(period, filing_year))
            for period in item.periods
        )
        direct = bool(clauses)
        # A comparison may bind different filing excerpts at synthesis. A
        # single-period value must already be attached to its requested period.
        if item.kind != "change" or answer:
            direct &= period_count == len(item.periods)
        attached = max((_attachment(clause, subject, related, item) for clause in clauses), default=0)
        return (int(direct), attached, period_count, overlap)

    def in_scope(self, finding: Finding) -> bool:
        return bool(finding.evidence) and all(
            (self.company is None or part.source.ticker == self.company)
            and SectionTarget(part.source.document_id, part.source.section_id) in self.locations
            and (self.source is None or (
                part.source.ticker == self.source.ticker and part.source.fiscal_year == self.source.filing_year
                and self.source.section_id in (None, part.source.section_id)
            ))
            for part in finding.evidence
        ) and (self.source is None or self.source.period_text is None
               or any(text_has_period(self.source.period_text, part.quote) for part in finding.evidence))

    def _measurement_passages(self, finding: Finding) -> tuple[str, ...]:
        """When a segment was named, require the amount in a clause about that segment."""
        passages = self.passages(finding)
        if self.check_measurement_scope and re.search(r"\bsegment\b", self.requirement.subject, re.I):
            subject = _words(self.requirement.subject)
            return tuple(dict.fromkeys(clause for text in passages for clause in _CLAUSES.split(text)
                                       if _covers_terms(subject, clause) and _measured_clause(clause, subject)))
        return passages

    def misattributes_segment_amount(self, text: str, findings: tuple[Finding, ...]) -> bool:
        """Reject a named segment amount when only a different measure supplies that literal."""
        if not self.check_measurement_scope or not re.search(r"\bsegment\b", self.requirement.subject, re.I):
            return False
        scoped = tuple(finding for finding in findings if self.in_scope(finding))
        if not scoped:
            return False
        subject = _words(self.requirement.subject)
        claimed = set().union(*(quantities(clause, include_counts=True) for clause in _CLAUSES.split(text)
                                if _covers_terms(subject, clause) and _measured_clause(clause, subject)))
        supported = set().union(*(quantities(passage, include_counts=True) for finding in scoped
                                  for passage in self._measurement_passages(finding)))
        return bool(claimed - supported)

    def binds_derived_operands(self, difference: BoundDifference, available: Mapping[str, Finding]) -> bool:
        """Match each exact typed operand to its requested reporting period and measure."""
        requested = self.requirement.periods
        bound_periods = set()
        for operand in (difference.left, difference.right):
            finding = available[operand.finding_id]
            if not self.in_scope(finding):
                return False
            year = finding.evidence[0].source.fiscal_year
            if operand.period is not None:
                periods = tuple(period for period in requested if text_has_period(period, operand.period))
            else:
                periods = tuple(period for period in requested if _filing_reports(period, year))
            if requested and len(periods) != 1:
                return False
            accepted = False
            for text in self._measurement_passages(finding):
                if periods and not (_period_in(periods[0], text) or (
                    not _EXPLICIT_YEAR.search(text) and _filing_reports(periods[0], year)
                )):
                    continue
                years = tuple(_EXPLICIT_YEAR.finditer(text))
                for match in measurement_matches(operand.value, text):
                    if periods and years and (label := _period_label(periods[0])) is not None:
                        closest = min(years, key=lambda token: min(abs(token.start() - match.end()),
                                                                   abs(match.start() - token.end())))
                        if closest.group() != label[0]:
                            continue
                    accepted = True
                    break
                if accepted:
                    break
            if not accepted:
                return False
            bound_periods.update(periods)
        return not requested or len(bound_periods) == 2 and bound_periods == set(requested)

    def grounded(self, finding: Finding) -> bool:
        return self.grounded_binding((finding,))

    def grounded_binding(self, findings: tuple[Finding, ...], answer: str | None = None) -> bool:
        """Check scope, reporting periods and quantities for an explicit evidence binding."""
        if not findings or any(not self.in_scope(f) or f.analysis_status != "analyzed" or f.conflict
                               or any(not part.span_id for part in f.evidence) for f in findings):
            return False
        item = self.requirement
        passages = [(text, finding.evidence[0].source.fiscal_year)
                    for finding in findings for text in self.passages(finding)]
        if item.effective_scope == "corpus":
            return False
        if self.check_argument_role and item.kind == "explanation":
            # A supports label and a shared topic are not an explanation. The claim and the
            # cited text must state the requested causal relationship, including an antecedent
            # when the reason sentence is anaphoric.
            combined = " ".join(text for text, _ in passages)
            if not self.responsive_clauses(combined):
                return False
            if answer is not None and not self.responsive_clauses(answer):
                return False
        if self.dependencies and len({(f.evidence[0].source.document_id, f.evidence[0].source.section_id)
                                      for f in findings}) < 2:
            # A source reporting both periods directly can establish a cross-period result.
            if not item.periods or not any(all(_period_in(period, text) or _filing_reports(period, year)
                                               for period in item.periods) for text, year in passages):
                return False
        if not all(any(
            _period_in(period, text, reporting_only=item.kind == "value")
            or (
                (item.kind == "change" or not _EXPLICIT_YEAR.search(text)
                 or item.kind == "explanation" and self.check_argument_role)
                and _filing_reports(period, year)
            )
            for text, year in passages
        ) for period in item.periods):
            return False
        if answer is not None and self.source and not text_has_period(self.source.period_text, answer):
            return False
        quantitative = item.kind == "value" or item.kind == "change" and (
            item.scope is None or item.effective_scope == "derived" or bool(item.periods)
        )
        if answer is None and not quantitative:
            return True
        if answer is not None:
            years = {str(year) for _, year in passages} | set(_EXPLICIT_YEAR.findall(" ".join(text for text, _ in passages)))
            if set(_EXPLICIT_YEAR.findall(answer)) - years:
                return False
        evidence_values = set().union(*(quantities(text, include_counts=True)
                                        for text in evidence_passages(part for f in findings for part in f.evidence)))
        if item.kind == "value" and self.check_measurement_scope and re.search(r"\bsegment\b", item.subject, re.I):
            scoped_values = set().union(*(quantities(text, include_counts=True)
                                          for finding in findings for text in self._measurement_passages(finding)))
            if not scoped_values:
                return False
            evidence_values = scoped_values
        if answer is None:
            return bool(evidence_values)
        values = quantities(answer, include_counts=True)
        if not values <= evidence_values:
            return False
        if quantitative and (not values or not all(_period_in(period, answer) for period in item.periods)):
            return False
        if item.kind == "change" and len(item.periods) > 1:
            pairs = []
            for text, year in passages:
                if not all(_period_in(period, text) or _filing_reports(period, year) for period in item.periods):
                    continue
                for unit in ("currency", "count"):
                    levels = {value for value in quantities(text, include_counts=True) if value[0] == unit}
                    if len(levels) == 2:
                        pairs.append(levels)
            if pairs and not any(pair <= values for pair in pairs):
                return False
        return True

    def responsive_clauses(self, text: str, *, require_change: bool = False) -> tuple[str, ...]:
        item = self.requirement
        subject, related = _words(item.subject), _words(item.related or "")
        if item.kind == "explanation":
            subject -= {"change"}
        if not subject:
            return ()
        direct = []
        previous = ""
        for clause in filter(None, _CLAUSES.split(text)):
            words = _words(clause)
            on_subject = _covers_terms(subject | related, clause)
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
                    if _covers_terms(subject | related, before) or (
                        _covers_terms(subject | related, previous) and _ANAPHORA.match(before) and
                        (not _METRIC.search(before) or subject.intersection(anchor))
                    ):
                        direct.append(clause)
                        break
            elif on_subject and (item.kind == "description" or _RELATION.search(clause)):
                direct.append(clause)
            previous = clause
        return tuple(direct)

    @staticmethod
    def passages(finding: Finding) -> tuple[str, ...]:
        """Include adjacent spans from one chunk for split periods and quantities."""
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
        return tuple(passages)

    def support(self, finding: Finding) -> bool:
        ident = slot_id(self)
        assessments = [item for item in finding.requirement_assessments if item.requirement_id == ident]
        return (len(assessments) == 1 and assessments[0].entailment == "supports"
                and bool(assessments[0].rationale.strip()) and self.grounded_binding((finding,), finding.claim))

    def reuse(self, finding: Finding, statement: str) -> BoundRequirementAssessment | None:
        """Carry an assessment only with the complete assessed wording and its original finding."""
        if self.requirement.kind == "difference" or not self.support(finding):
            return None
        candidates = [statement, *re.split(r"(?<=[.!?])\s+|\n+", statement)]
        for sentence in candidates:
            if normalized_claim(sentence) == normalized_claim(finding.claim):
                component = sentence
            else:
                # Permit a positive attribution around an otherwise verbatim claim.
                attribution = re.match(
                    r"^(?:(?:In|According to) [^,.;]+, )?(?:[\w&.-]+ ){1,6}(?:states?|reports?|said) that ",
                    sentence,
                )
                ordinal = re.match(r"^(?:First|Second|Third), ", sentence)
                prefix = attribution or ordinal
                if not prefix:
                    continue
                component = sentence[prefix.end():]
                if normalized_claim(component) != normalized_claim(finding.claim):
                    continue
            assessed = next(item for item in finding.requirement_assessments if item.requirement_id == slot_id(self))
            return BoundRequirementAssessment(**assessed.model_dump(), finding_ids=(finding.finding_id,),
                                              answer=component)
        return None

    def evidence_periods(self, findings: tuple[Finding, ...]) -> set[str]:
        """Use local ranking signals to prioritize retrieval of missing periods."""
        return {period for finding in findings if self.in_scope(finding) and finding.analysis_status == "analyzed"
                for text in self.passages(finding) if self.rank(text, finding.evidence[0].source.fiscal_year)[0]
                for period in self.requirement.periods
                if _period_in(period, text, reporting_only=self.requirement.kind == "value")
                or _filing_reports(period, finding.evidence[0].source.fiscal_year)}

    def covered(self, findings: tuple[Finding, ...], answer: str | None = None,
                assessments: Sequence[BoundRequirementAssessment] = ()) -> bool:
        if answer is None:
            return any(self.support(finding) for finding in findings)
        matches = [item for item in assessments if item.requirement_id == slot_id(self)]
        if len(matches) != 1 or matches[0].entailment != "supports" or not matches[0].rationale.strip():
            return False
        assessment = matches[0]
        component = assessment.answer or answer
        if component not in answer:
            return False
        ids = assessment.finding_ids
        bound = {finding.finding_id: finding for finding in findings}
        return (len(ids) == len(set(ids)) and all(fid in bound for fid in ids)
                and self.grounded_binding(tuple(bound[fid] for fid in ids), component))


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
                     or any(text_has_period(self.operand.period_text, item.quote) for item in finding.evidence)))


@dataclass(frozen=True)
class ObligationProgress:
    obligation: Obligation
    retrieved_chunks: tuple[str, ...] = ()
    acknowledged_chunks: tuple[str, ...] = ()
    validated_findings: tuple[str, ...] = ()
    synthesis_acknowledged: tuple[str, ...] = ()
    selected_findings: tuple[str, ...] = ()
    gap: str | None = None


def compile_obligations(plan: ResearchPlan, corpus: CorpusEnvironment, *, version: int = INFORMATION_VERSION) -> tuple[Obligation, ...]:
    """Resolve required operands once. Alternative sections share a source slot."""
    operands = list(plan.intent.required_operands)
    inferred = "section_ids" in plan.intent.inferred_fields and (version >= 4 or plan.intent.objective == "review")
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


def _interpreted_components(plan: ResearchPlan) -> list[InformationRequirement]:
    """Normalize dependencies in simple question shapes before adding fallback requirements."""
    question = plan.intent.question
    requirements = list(dict.fromkeys(plan.intent.information_requirements))
    event = re.fullmatch(r"How (?:did|has|have) (.+?) chang\w* (?:after|following|since) ([^?;]+)\?",
                         question.strip(), re.I)
    if (event and not _METRIC.search(event[1]) and not re.search(r"\bnumber of\b|\bcounts?\b", event[1], re.I)
            and not re.search(r"[,;]|\band (?:what|why|how|whether)\b", event[2], re.I)):
        contextual = _words(event[2]) | {"event", "transaction", "process"}
        main = _words(event[1])
        descriptions = [item for item in requirements if item.kind == "description"
                        and _words(item.subject).intersection(main)]
        requirements = [
            item.model_copy(update={"kind": "description"}) if item.kind == "change" else item
            for item in requirements
            if not (item.kind == "description" and _words(item.subject) <= contextual)
            and not (item.kind == "change" and any(_words(item.subject).intersection(main) and
                                                  _words(desc.subject).intersection(_words(item.subject)) - contextual
                                                  for desc in descriptions))
        ]
        if not requirements and len(event[1]) <= 100:
            requirements.append(InformationRequirement(kind="description", subject=event[1], related=event[2][:100]))
    return list(dict.fromkeys(
        item.model_copy(update={"kind": "description"})
        if item.kind == "change" and _QUALITATIVE.search(item.subject) and not _SIZE_REQUEST.search(question)
        else item for item in requirements
    ))


def _compile_legacy_information(plan: ResearchPlan, obligations: tuple[Obligation, ...], *, legacy: bool = False) -> tuple[InformationSlot, ...]:
    if plan.intent.objective != "review":
        return ()
    requirements = list(plan.intent.information_requirements) if legacy else _interpreted_components(plan)
    for explicit in _fallback_requirements(plan, legacy=legacy):
        match = next((index for index, item in enumerate(requirements) if _same_component(item, explicit)), None)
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
    if not legacy and not re.search(r"\band\s+(?:what (?:was|were)|how (?:many|much))\b|\blevels? in each\b",
                     plan.intent.question, re.I):
        changes = [item for item in requirements if item.kind == "change" and len(item.periods) > 1]
        requirements = [item for item in requirements if not (
            item.kind == "value" and any(item.section_id in (None, change.section_id)
                                         and change.related == item.related
                                         and _words(item.subject) == _words(change.subject)
                                         and (item.per_source or len(item.periods) > 1)
                                         for change in changes)
        )]
    values = [item for item in requirements if item.kind == "value" and item.per_source]
    if (not legacy and len(values) == 1 and len(obligations) > 1 and not any(item.kind == "difference" for item in requirements)
            and re.search(r"\bby (?:roughly |about |approximately )?how (?:many|much)\b", plan.intent.question, re.I)):
        requirements.append(values[0].model_copy(update={"kind": "difference", "per_source": False}))
    slots = []
    for item in requirements:
        sources = [obligation for obligation in obligations if
                   (item.section_id in (None, obligation.operand.section_id) if legacy else
                    item.section_id is None or obligation.operand.section_id in (None, item.section_id))]
        if item.per_source and sources:
            slots.extend(InformationSlot(item, tuple(pair for pair in source.locations
                                                     if item.section_id in (None, pair.section_id)), source.operand)
                         for source in sources)
        else:
            locations = tuple(dict.fromkeys(pair for source in sources for pair in source.locations
                                            if item.section_id in (None, pair.section_id)))
            slots.append(InformationSlot(item, locations))
    return tuple(dict.fromkeys(slots))


def _information_sources(sources: tuple[Obligation, ...], section_id: str | None) -> tuple[Obligation, ...]:
    """Combine eligible locations for a filing, preserving an explicit section or period anchor."""
    filings: dict[SourceOperand, list[SectionTarget]] = {}
    for source in sources:
        operand = source.operand.model_copy(update={"section_id": section_id})
        filings.setdefault(operand, []).extend(
            pair for pair in source.locations if section_id in (None, pair.section_id)
        )
    return tuple(Obligation(operand, tuple(dict.fromkeys(locations))) for operand, locations in filings.items())



def _compile_scoped_information(plan: ResearchPlan, obligations: tuple[Obligation, ...]) -> tuple[InformationSlot, ...]:
    """Instantiate semantic criteria over source obligations before any retrieval."""
    slots: dict[str, InformationSlot] = {}

    def add(item, eligible, *, source=None, company=None, parent=None, dependencies=()):
        locations = tuple(dict.fromkeys(pair for obligation in eligible for pair in obligation.locations
                                        if item.section_id in (None, pair.section_id)))
        slot = InformationSlot(
            item, locations, source, company, parent, tuple(dependencies),
            check_measurement_scope=item.kind == "value" or item.effective_scope == "derived",
            check_argument_role=item.kind == "explanation",
            accept_reported_change=item.kind == "change" and item.effective_scope == "derived",
            identity_version=6,
        )
        ident = slot_id(slot)
        slots[ident] = slot
        return ident

    def instantiate(item):
        eligible = tuple(obligation for obligation in obligations
                         if item.section_id is None or obligation.operand.section_id in (None, item.section_id))
        mode = item.instantiation or ("each_source" if item.per_source or (
            item.effective_scope == "source_local" and plan.intent.comprehensive and not item.periods
        ) else "once")
        if item.effective_scope == "corpus":
            cross = item.relation is not None or item.kind in {"change", "difference"}
            child = item.model_copy(update={"scope": "cross_source" if cross else "source_local",
                                           "instantiation": "each_company" if cross else "each_source",
                                           "aggregation": None})
            return [add(item, eligible, dependencies=instantiate(child))]
        if item.effective_scope == "source_local":
            years = tuple(period for period in item.periods
                          if any(_filing_reports(period, year) for year in plan.intent.fiscal_years))
            if years and mode != "each_source":
                eligible = tuple(row for row in eligible
                                 if any(_filing_reports(period, row.operand.filing_year) for period in years))
            if mode == "each_source":
                return [add(item.model_copy(update={
                    "periods": tuple(period for period in item.periods if period not in years
                                     or len(years) == 1 or _filing_reports(period, row.operand.filing_year)),
                }), (row,), source=row.operand) for row in eligible] or [add(item, ())]
            if mode == "each_section" and item.section_id is None:
                return [add(item.model_copy(update={"section_id": section}), eligible)
                        for section in plan.intent.section_ids]
            if mode == "each_company":
                return [add(item, tuple(row for row in eligible if row.operand.ticker == company), company=company)
                        for company in plan.requested_companies]
            return [add(item, eligible, source=eligible[0].operand if len(eligible) == 1 else None)]

        company_local = (mode == "each_company" or item.relation == "novelty"
                         or item.effective_scope == "cross_source" and plan.intent.objective == "year_over_year"
                         and item.instantiation is None)
        result = []
        for company in plan.requested_companies if company_local else (None,):
            members = tuple(row for row in eligible if company is None or row.operand.ticker == company)
            ident = add(item, members, company=company)
            dependencies = []
            kind = "value" if item.kind in {"value", "change", "difference"} else "description"
            for row in members:
                periods = tuple(period for period in item.periods if _filing_reports(period, row.operand.filing_year))
                observation = InformationRequirement(kind=kind, subject=item.subject, related=item.related,
                    periods=periods, section_id=item.section_id, scope="source_local", instantiation="each_source")
                dependencies.append(add(observation, (row,), source=row.operand, parent=ident))
            for period in item.periods:
                if any(_filing_reports(period, row.operand.filing_year) for row in members):
                    continue
                observation = InformationRequirement(kind=kind, subject=item.subject, related=item.related,
                    periods=(period,), section_id=item.section_id, scope="source_local", instantiation="once")
                dependencies.append(add(observation, members, company=company, parent=ident))
            slots[ident] = replace(slots[ident], dependencies=tuple(dict.fromkeys(dependencies)))
            result.append(ident)
        return result

    for item in plan.intent.information_requirements:
        instantiate(item)
    return tuple(sorted(slots.values(), key=lambda slot: bool(slot.dependency_of)))


def compile_information(plan: ResearchPlan, obligations: tuple[Obligation, ...], *,
                        legacy: bool = False, version: int = INFORMATION_VERSION) -> tuple[InformationSlot, ...]:
    if legacy or version < 3:
        return _compile_legacy_information(plan, obligations, legacy=legacy)
    if version >= 6 and any(item.scope or item.instantiation for item in plan.intent.information_requirements):
        scoped = tuple(item for item in plan.intent.information_requirements if item.scope or item.instantiation)
        unscoped = tuple(item for item in plan.intent.information_requirements if item not in scoped)
        scoped_plan = replace(plan, intent=plan.intent.model_copy(update={"information_requirements": scoped}))
        old_plan = replace(plan, intent=plan.intent.model_copy(update={"information_requirements": unscoped}))
        return (*_compile_scoped_information(scoped_plan, obligations),
                *(compile_information(old_plan, obligations, version=5) if unscoped else ()))
    intent = plan.intent
    requirements = list(dict.fromkeys(intent.information_requirements))
    if version >= 5:
        from evidenceroute.research.rlm.planning import normalize_information_requirements

        requirements = list(normalize_information_requirements(
            intent.question, requirements, fiscal_years=intent.fiscal_years, section_ids=intent.section_ids,
            sections_explicit="section_ids" not in intent.inferred_fields,
            years_explicit="fiscal_years" not in intent.inferred_fields,
        ))
        expanded = []
        for item in requirements:
            if (item.instantiation == "each_source" and item.effective_scope == "source_local"
                    and len(item.periods) > 1):
                expanded.extend(
                    item.model_copy(update={"periods": (period,), "instantiation": "once"})
                    for period in item.periods
                )
            else:
                expanded.append(item)
        requirements = expanded
    if intent.objective == "review" and all(item.scope is None for item in requirements):
        requirements = list(dict.fromkeys(slot.requirement for slot in _compile_legacy_information(plan, obligations)))
    elif not requirements and intent.objective == "year_over_year":
        requirements.append(InformationRequirement(kind="relationship", subject=intent.topic[:100], scope="cross_source"))

    # A corpus criterion has one comparable child criterion per issuer.
    for item in tuple(requirements):
        if item.effective_scope == "corpus":
            child = item.model_copy(update={"scope": "cross_source" if intent.objective == "year_over_year" else "source_local"})
            if child not in requirements:
                requirements.append(child)
    slots = {}
    for item in requirements:
        sources = tuple(obligation for obligation in obligations
                        if item.section_id is None or obligation.operand.section_id in (None, item.section_id))
        if item.effective_scope == "source_local" and (item.per_source or item.scope == "source_local"):
            local_sources = _information_sources(sources, item.section_id) if version >= 4 else sources
            local = tuple(source for source in local_sources if not item.periods or any(
                _filing_reports(period, source.operand.filing_year) for period in item.periods
            )) or local_sources
            for source in local:
                locations = tuple(pair for pair in source.locations if item.section_id in (None, pair.section_id))
                slot = InformationSlot(
                    item, locations, source.operand,
                    check_measurement_scope=version >= 4 and item.kind == "value",
                    check_argument_role=version >= 5 and item.kind == "explanation",
                )
                slots[slot_id(slot)] = slot
            if local:
                continue

        companies = (plan.requested_companies if intent.objective == "year_over_year"
                     and item.effective_scope == "cross_source" else (None,))
        for company in companies:
            members = tuple(source for source in sources if company is None or source.operand.ticker == company)
            locations = tuple(dict.fromkeys(pair for source in members for pair in source.locations
                                            if item.section_id in (None, pair.section_id)))
            parent = InformationSlot(
                item, locations, company=company,
                check_measurement_scope=version >= 4 and item.effective_scope == "derived",
                accept_reported_change=version >= 5 and item.kind == "change" and item.effective_scope == "derived",
                check_argument_role=version >= 5 and item.kind == "explanation",
            )
            ident = slot_id(parent)
            dependencies = []
            if item.effective_scope in {"cross_source", "derived"}:
                unmatched_periods = tuple(period for period in item.periods if not any(
                    _filing_reports(period, member.operand.filing_year) for member in members
                ))
                for period in unmatched_periods:
                    observation = InformationRequirement(
                        kind="value" if item.kind in {"change", "difference"} else "description",
                        subject=item.subject, related=item.related, periods=(period,), section_id=item.section_id,
                        scope="source_local",
                    )
                    dependency = InformationSlot(observation, parent.locations, company=company, dependency_of=ident,
                                                 check_measurement_scope=version >= 4 and observation.kind == "value")
                    dependency_id = slot_id(dependency)
                    slots[dependency_id] = dependency
                    dependencies.append(dependency_id)
                dependencies_by_source = _information_sources(members, item.section_id) if version >= 4 else members
                for source in dependencies_by_source:
                    local_periods = tuple(period for period in item.periods
                                          if _filing_reports(period, source.operand.filing_year))
                    if item.periods and not local_periods:
                        continue
                    local_item = InformationRequirement(
                        kind="value" if item.kind in {"change", "difference"} else "description",
                        subject=item.subject, related=item.related, periods=local_periods, section_id=item.section_id,
                        scope="source_local",
                    )
                    locations = tuple(pair for pair in source.locations if item.section_id in (None, pair.section_id))
                    dependency = InformationSlot(local_item, locations, source.operand, dependency_of=ident,
                                                 check_measurement_scope=version >= 4 and local_item.kind == "value")
                    dependency_id = slot_id(dependency)
                    slots[dependency_id] = dependency
                    dependencies.append(dependency_id)
            slots[ident] = replace(parent, dependencies=tuple(dependencies))
    for ident, slot in tuple(slots.items()):
        if slot.requirement.effective_scope == "corpus":
            child = slot.requirement.model_copy(update={
                "scope": "cross_source" if intent.objective == "year_over_year" else "source_local",
            })
            slots[ident] = replace(slot, dependencies=tuple(
                key for key, candidate in slots.items() if not candidate.dependency_of and candidate.requirement == child
            ))
    return tuple(sorted(slots.values(), key=lambda slot: bool(slot.dependency_of)))


def omitted_dependencies(requested: tuple[SectionTarget, ...], admitted: tuple[SectionTarget, ...],
                         dependencies: Sequence[Obligation | InformationSlot]) -> bool:
    """Check whether a scope reduction lost all options for any logical dependency."""
    before, after = set(requested), set(admitted)
    return any(before.intersection(item.locations) and not after.intersection(item.locations)
               for item in dependencies)


def prioritize_locations(targets: tuple[SectionTarget, ...], scan: CorpusScan | None, corpus: CorpusEnvironment,
                         obligations: tuple[Obligation, ...], information: tuple[InformationSlot, ...]
                         ) -> tuple[SectionTarget, ...]:
    """Order a firm's authorized locations so bounded prefixes retain distinct filings and needs."""
    if len(targets) < 2 or len({pair.document_id for pair in targets}) == len(targets):
        return targets
    scope = set(targets)
    dependencies = tuple(item for item in (*obligations, *information) if scope.intersection(item.locations)
                         and (isinstance(item, Obligation) or item.source is not None or item.dependency_of))
    rows = {row.pair: row for row in scan.sections if row.pair in scope} if scan else {}
    quality = {}
    for pair in targets:
        row = rows.get(pair)
        criteria = [item for item in information if pair in item.locations and (item.source or item.dependency_of)]
        best = [(0, 0, 0, 0)] * len(criteria)
        if row and criteria:
            for hit in row.candidates:
                chunk = corpus.get_chunk(hit.chunk_id)
                offsets = passage_spans(chunk.text)
                # Check exact source text and nearby context within the already discovered chunk.
                windows = [chunk.text, *(chunk.text[slice(*offsets[span])] for span in hit.matching_span_ids)]
                for index, slot in enumerate(criteria):
                    best[index] = max(best[index], *(slot.rank(text, row.fiscal_year) for text in windows))
        quality[pair] = (sum(rank[0] for rank in best), sum(rank[1] for rank in best),
                         max(best, default=(0, 0, 0, 0)), bool(row and row.candidates))
    remaining = list(targets)
    represented = set()
    covered = set()
    ordered = []

    def priority(pair: SectionTarget) -> tuple:
        return (pair.document_id not in represented,
                sum(item not in covered and pair in item.locations for item in dependencies),
                quality[pair])

    while remaining:
        pair = max(remaining, key=priority)
        ordered.append(pair)
        represented.add(pair.document_id)
        covered.update(item for item in dependencies if pair in item.locations)
        remaining.remove(pair)
    return tuple(ordered)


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
    relationships: dict[str, "CompanyRelationship"] = field(default_factory=dict)
    reviewed_spans: dict[str, list] = field(default_factory=dict)
    admitted_locations: set[SectionTarget] | None = None

    def resolved_relationships(self) -> set[str]:
        by_criterion: dict[str, list[CompanyRelationship]] = {}
        for outcome in self.relationships.values():
            by_criterion.setdefault(outcome.requirement_id, []).append(outcome)
        resolved = set()
        for slot in self.information:
            ident = slot_id(slot)
            outcomes = by_criterion.get(ident, ())
            if not outcomes or any(item.status not in RESOLVED_RELATIONSHIPS
                                   or slot.requires_relationship and item.status == "conflicting" for item in outcomes):
                continue
            if slot.requires_relationship and slot.requirement.relation == "novelty":
                supported = [dependency for dependency in self.information
                             if dependency.dependency_of == ident and dependency.source]
                latest = max((item.source.filing_year for item in supported), default=None)
                def evidence_key(part):
                    return part.source.document_id, part.source.section_id, normalized_claim(part.quote)

                used = {evidence_key(part) for outcome in outcomes for fid in outcome.finding_ids
                        for part in self.findings[fid].evidence}
                missing = any(
                    any(dependency.source.filing_year == latest and dependency.support(finding) for dependency in supported)
                    and not {evidence_key(part) for part in finding.evidence} <= used
                    for finding in self.findings.values()
                )
                if missing and all(item.status != "confirmed_novelty" for item in outcomes):
                    continue
            resolved.add(ident)
        return resolved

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
        supported = {slot_id(item) for item in self.information
                     if scope.intersection(item.locations) and item.covered(findings)}
        resolved = self.resolved_relationships()
        return tuple(item for item in self.information
                     if item.requirement.effective_scope not in {"derived", "corpus"}
                     and scope.intersection(item.locations)
                     and not item.requires_relationship
                     and (slot_id(item) not in supported or item.company and not item.dependency_of)
                     and item.dependency_of not in supported and item.dependency_of not in resolved
                     and slot_id(item) not in resolved)

    def next_locations(self, slot: InformationSlot) -> tuple[SectionTarget, ...]:
        """For a multi-period gap, prefer the authorized filings for missing years."""
        known_periods = slot.evidence_periods(tuple(self.findings.values()))
        missing = set(slot.requirement.periods) - known_periods
        if not known_periods or not missing:
            return slot.locations
        sources = [item for item in self.obligations
                   if any(_filing_reports(period, item.operand.filing_year) for period in missing)]
        locations = tuple(pair for pair in slot.locations if any(pair in item.locations for item in sources))
        return locations or slot.locations

    def distinct_findings(self) -> tuple[Finding, ...]:
        """Keep one representative per claim and preserve additional requirement or period support."""
        unique = {}
        for finding in sorted(self.findings.values(), key=lambda f: (f.analysis_status != "analyzed", bool(f.uncertainty))):
            key = (finding_signature(finding), tuple(item.operand for item in self.obligations if item.accepts(finding)),
                   tuple(max((slot.rank(text, finding.evidence[0].source.fiscal_year)
                              for text in slot.passages(finding) if slot.in_scope(finding)), default=(0, 0, 0, 0))
                         for slot in self.information),
                   tuple((assessment.requirement_id, assessment.entailment)
                         for assessment in finding.requirement_assessments),
                   frozenset(quantities(" ".join(e.quote for e in finding.evidence))))
            unique.setdefault(key, finding)
        return tuple(unique.values())

    def information_progress(self, conclusions=()) -> tuple[InformationProgress, ...]:
        findings = self.distinct_findings()
        rows = []
        for slot in self.information:
            in_scope = tuple(finding for finding in findings if slot.in_scope(finding)
                             and finding.analysis_status == "analyzed" and not finding.conflict)
            validated = tuple(
                finding.finding_id for finding in in_scope
                if (slot.support(finding) if slot.identity_version >= 6 and slot.dependency_of
                    else slot.grounded(finding))
                and not any(item.requirement_id == slot_id(slot) and item.entailment == "does_not_support"
                            for item in finding.requirement_assessments)
            )
            offered = tuple(fid for fid in validated if fid in self.synthesis_acknowledged)
            selected = tuple(fid for fid in offered if fid in self.selected)
            def change_established(conclusion) -> bool:
                if slot.requirement.effective_scope != "derived":
                    return True
                calculated = conclusion.difference is not None and any(
                    assessment.requirement_id == slot_id(slot) and set(assessment.finding_ids) == {
                        conclusion.difference.left.finding_id, conclusion.difference.right.finding_id,
                    } for assessment in conclusion.requirement_assessments
                )
                if calculated:
                    return True
                if not slot.accept_reported_change or slot.requirement.kind != "change":
                    return False
                if not _CHANGE.search(conclusion.statement or ""):
                    return False
                bound = tuple(self.findings[binding.finding_id] for binding in conclusion.bindings
                              if binding.finding_id in self.findings)
                return bool(bound) and slot.grounded_binding(bound, conclusion.statement)

            answered = not slot.requires_relationship and not (
                slot.company and not slot.dependency_of and slot.requirement.effective_scope != "source_local"
            ) and any(
                change_established(conclusion)
                and slot.covered(tuple(self.findings[binding.finding_id] for binding in conclusion.bindings),
                                 conclusion.statement, conclusion.requirement_assessments)
                for conclusion in conclusions if conclusion.disposition != "insufficient_evidence"
            )
            gap = (None if answered or slot.identity_version >= 6 and slot.dependency_of and validated
                   else "unavailable_source" if not slot.locations
                   else "scope_not_admitted" if self.admitted_locations is not None and not in_scope
                   and not self.admitted_locations.intersection(slot.locations)
                   else "no_responsive_evidence" if not in_scope
                   else "semantic_match_unresolved" if not validated or selected
                   else "not_delivered_to_synthesis" if not offered
                   else "not_addressed_in_answer")
            rows.append(InformationProgress(slot, validated, offered, selected, gap))
        resolved = self.resolved_relationships()
        answered = resolved | {slot_id(row.slot) for row in rows if row.gap is None}
        return tuple(
            replace(row, gap=None) if slot_id(row.slot) in resolved or row.slot.dependency_of in answered or (
                row.slot.requirement.effective_scope == "corpus" and row.slot.requirement.aggregation != "compare"
                and bool(row.slot.dependencies)
                and set(row.slot.dependencies) <= answered
            ) else row for row in rows
        )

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
