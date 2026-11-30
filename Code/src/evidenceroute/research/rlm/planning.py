"""Interpret research intent and plan work from local SEC filing metadata."""

from __future__ import annotations

import re
from collections import defaultdict
from collections.abc import Callable, Iterator, Mapping, Sequence
from dataclasses import dataclass, replace
from typing import Annotated, Literal, Protocol, TypeVar

from pydantic import (
    BaseModel, ConfigDict, Field, StrictBool, StrictInt, StringConstraints, ValidationError, field_validator,
    model_validator,
)
from pydantic_core import PydanticCustomError

from evidenceroute.research.rlm.budget import SharedLimits
from evidenceroute.research.rlm.coverage import SectionTarget
from evidenceroute.research.rlm.environment import MAX_METADATA_ROWS, CorpusEnvironment, Page
from evidenceroute.research.rlm.synthesis import SourceOperand
from evidenceroute.research.rlm.tools import validation_message
from evidenceroute.schemas import Filing

_Text = Annotated[str, Field(min_length=1)]
_SectionID = Annotated[str, Field(pattern=r"^[A-Za-z0-9][A-Za-z0-9_-]*$")]
_FiscalYear = Annotated[StrictInt, Field(ge=1900, le=9999)]
_IntentField = Literal[
    "company_selection", "fiscal_years", "section_ids", "objective", "topic", "comprehensive",
]


class InformationRequirement(BaseModel):
    """One requested fact or relationship, before any evidence is retrieved."""

    model_config = ConfigDict(frozen=True, extra="forbid", str_strip_whitespace=True)

    kind: Literal["description", "value", "change", "difference", "explanation", "relationship"]
    subject: Annotated[str, Field(min_length=1, max_length=100)]
    related: Annotated[str, Field(min_length=1, max_length=100)] | None = None
    periods: tuple[Annotated[str, Field(min_length=1, max_length=60)], ...] = Field(default=(), max_length=4)
    section_id: _SectionID | None = None
    scope: Literal["source_local", "cross_source", "derived", "corpus"] | None = Field(
        default=None, description="Source-local observations, cross-source relationships, calculated values, or corpus aggregation.",
    )
    relation: Literal["comparison", "novelty"] | None = Field(
        default=None, description="For a cross-source or corpus requirement, identify the requested relationship when applicable.",
    )
    instantiation: Literal["once", "each_source", "each_company", "each_section"] | None = Field(
        default=None,
        description="How many independent answers are requested. Periods restrict the reporting period and do not by themselves select filings.",
    )
    per_source: StrictBool = Field(default=False, description="Legacy input. Prefer instantiation.")

    @property
    def effective_scope(self) -> str:
        if self.scope:
            return self.scope
        if self.kind == "difference":
            return "derived"
        if self.kind == "change" or len(self.periods) > 1:
            return "cross_source"
        return "source_local"

    @model_validator(mode="after")
    def check_structure(self) -> InformationRequirement:
        if len({period.casefold() for period in self.periods}) != len(self.periods):
            raise ValueError("Use distinct requirement periods.")
        each_filing = self.instantiation == "each_source" or self.per_source
        if self.scope == "source_local" and self.kind == "difference":
            raise ValueError("Use derived scope for a calculated requirement.")
        if self.scope == "source_local" and len(self.periods) > 1 and not each_filing:
            raise ValueError(
                "Instantiate a source-local requirement for each filing, or restrict it to one reporting period."
            )
        if self.scope == "derived" and self.kind not in {"change", "difference"}:
            raise ValueError("Derived requirements must request a numeric change or difference.")
        if self.relation and self.effective_scope not in {"cross_source", "corpus"}:
            raise ValueError("Comparison and novelty relationships require cross-source or corpus scope.")
        return self


_CHANGE_BETWEEN = re.compile(
    r"\b(?:from|between)\s+((?:FY\s*)?(?:19|20)\d{2})\s+(?:to|and)\s+((?:FY\s*)?(?:19|20)\d{2})\b",
    re.I,
)
_EACH_FILING = re.compile(
    r"\b(?:each|every|both)\s+(?:of\s+(?:the\s+)?)?(?:annual\s+)?(?:reports?|filings?|10-ks?|forms?\s+10-ks?)\b"
    r"|\bin\s+each\s+annual\b",
    re.I,
)
_EACH_COMPANY = re.compile(
    r"\b(?:each|every)\s+(?:named\s+|requested\s+)?(?:compan(?:y|ies)|issuers?|firms?)\b", re.I,
)
_EACH_SECTION = re.compile(
    r"\b(?:in|from|for)\s+each\s+(?:of\s+)?(?:the\s+)?(?:named\s+)?(?:sections?|items?)\b|\beach\s+of\s+items?\b",
    re.I,
)
_REASON = re.compile(r"\b(?:what\s+reasons?|why|reasons?\s+did|explain(?:ed|s)?|explanation)\b", re.I)
_ONE_REPORT = re.compile(
    r"\b(?:in|from)\s+(?:its|their|the)\s+((?:19|20)\d{2})\s+(?:annual\s+report|filing|10-k|form\s+10-k)\b",
    re.I,
)
_YEAR = re.compile(r"(?<!\d)((?:19|20)\d{2})(?!\d)")


def _requirement_models(requirements: Sequence[InformationRequirement | Mapping]) -> tuple[InformationRequirement, ...]:
    models = []
    for item in requirements:
        models.append(item if isinstance(item, InformationRequirement) else InformationRequirement.model_validate(item))
    return tuple(dict.fromkeys(models))


def _year_text(value: str) -> str:
    return re.sub(r"(?i)^fy\s*", "", value.strip())


def normalize_information_requirements(
    question: str, requirements: Sequence[InformationRequirement | Mapping], *,
    fiscal_years: Sequence[int], section_ids: Sequence[str] = (), sections_explicit: bool = False,
    years_explicit: bool = True,
) -> tuple[InformationRequirement, ...]:
    """Restore explicit requested parts the interpreter omitted.

    Source multiplicity and reporting period stay separate. A fact requested from
    each filing becomes one source-local requirement per filing year. A fact
    restricted to one named report is not copied onto other years.
    """
    items = list(_requirement_models(requirements))
    if not items or all(item.scope is None for item in items):
        return tuple(items)
    filing_years = tuple(dict.fromkeys(int(year) for year in fiscal_years))
    named_years = tuple(dict.fromkeys(_year_text(year) for year in _YEAR.findall(question)))
    change_span = _CHANGE_BETWEEN.search(question)
    if change_span:
        span = (_year_text(change_span.group(1)), _year_text(change_span.group(2)))
        for index, item in enumerate(items):
            if item.kind != "change":
                continue
            if set(span) <= set(item.periods):
                continue
            if item.periods and not set(item.periods) <= set(span):
                continue
            items[index] = item.model_copy(update={"periods": span})
            break
    clauses = re.split(r"\s*,?\s+and\s+(?=(?:what|why|how|whether)\b)", question.strip(), flags=re.I)
    explanation_subject = next((item.subject for item in items if item.kind == "explanation"), None)
    if explanation_subject is None:
        change = next((item for item in items if item.kind == "change"), None)
        explanation_subject = (f"{change.subject} change" if change else "stated reason")[:100]
    for clause in filter(None, clauses):
        if not _REASON.search(clause):
            continue
        single = _ONE_REPORT.search(clause)
        each_filing = bool(_EACH_FILING.search(clause))
        if single and not each_filing:
            year = single.group(1)
            if not any(item.kind == "explanation" and year in item.periods for item in items):
                items.append(InformationRequirement(
                    kind="explanation", subject=explanation_subject, periods=(year,), scope="source_local",
                    instantiation="once",
                ))
            continue
        if not each_filing or not years_explicit:
            continue
        requested = tuple(year for year in named_years if int(year) in filing_years) or tuple(map(str, filing_years))
        for year in requested:
            if any(item.kind == "explanation" and (not item.periods or year in item.periods)
                   and item.instantiation == "each_source" for item in items):
                continue
            if any(item.kind == "explanation" and item.periods == (year,) for item in items):
                continue
            items.append(InformationRequirement(
                kind="explanation", subject=explanation_subject, periods=(year,), scope="source_local",
                instantiation="once",
            ))
    if _EACH_COMPANY.search(question):
        items = [
            item.model_copy(update={"instantiation": "each_company"})
            if item.scope == "source_local" and item.instantiation is None and item.kind != "explanation"
            else item
            for item in items
        ]
    if sections_explicit and _EACH_SECTION.search(question) and len(section_ids) > 1:
        expanded = []
        for item in items:
            if item.scope == "source_local" and item.section_id is None and item.instantiation != "each_section":
                expanded.extend(
                    item.model_copy(update={"section_id": section, "instantiation": "each_section"})
                    for section in section_ids
                )
            else:
                expanded.append(item)
        items = expanded
    # Keep every restored part that fits. A duplicate model requirement yields before a recovered one.
    distinct = list(dict.fromkeys(items))
    if len(distinct) > 8:
        recovered = [item for item in distinct if item not in _requirement_models(requirements)]
        kept = [item for item in distinct if item not in recovered]
        for item in recovered:
            if len(kept) >= 8:
                break
            kept.append(item)
        distinct = kept
    return tuple(distinct[:8])


def normalize_plan(plan: ResearchPlan) -> ResearchPlan:
    """Apply requirement normalization before discovery and investigation."""
    updated = normalize_information_requirements(
        plan.intent.question, plan.intent.information_requirements,
        fiscal_years=plan.intent.fiscal_years, section_ids=plan.intent.section_ids,
        sections_explicit="section_ids" not in plan.intent.inferred_fields,
        years_explicit="fiscal_years" not in plan.intent.inferred_fields,
    )
    if updated == plan.intent.information_requirements:
        return plan
    from evidenceroute.research.rlm.diagnostics import trace_event

    trace_event("normalized_requirements", {
        "question": plan.intent.question,
        "requirements": [item.model_dump() for item in updated],
    })
    return replace(plan, intent=plan.intent.model_copy(update={"information_requirements": updated}))


class IntentRequirements(BaseModel):
    """Structured interpretation supplied by a caller or an offline model stub."""

    model_config = ConfigDict(frozen=True, extra="forbid", str_strip_whitespace=True)

    company_selection: Literal["all", "explicit"] = Field(description="All tickers in the corpus, or named companies.")
    companies: tuple[_Text, ...] = Field(default=(), description="Exact company names or tickers for explicit scope.")
    fiscal_years: tuple[_FiscalYear, ...] = Field(min_length=1)
    section_ids: tuple[_SectionID, ...] = Field(min_length=1, description="Use canonical section IDs, such as item_1a.")
    objective: Literal["review", "year_over_year"]
    topic: _Text = Field(description="The topic or criteria for evidence selection during analysis.")
    comprehensive: StrictBool = Field(description="Whether answering requires all requested targets to be reviewed.")
    inferred_fields: tuple[_IntentField, ...] = Field(description="Mark inferred requirements. Use [] when all are explicit.")
    scope_notes: _Text | None = Field(default=None, description="Explain scope assumptions or uncertainty, if any.")
    information_requirements: tuple[InformationRequirement, ...] = Field(default=(), max_length=8)

    @model_validator(mode="after")
    def check_scope(self) -> IntentRequirements:
        if bool(self.companies) != (self.company_selection == "explicit"):
            raise PydanticCustomError("company_selection_mismatch", "Supply company names or tickers only for explicit selection.")
        if self.objective == "year_over_year" and len(set(self.fiscal_years)) < 2:
            raise PydanticCustomError("comparison_years_required", "A year-over-year comparison requires at least two distinct fiscal years.")
        if self.inferred_fields and self.scope_notes is None:
            raise PydanticCustomError("scope_notes_required", "Explain any inferred requirements in scope_notes.")
        return self


class ResearchIntent(IntentRequirements):
    required_operands: tuple[SourceOperand, ...] = Field(default=(), max_length=8)
    question: Annotated[str, StringConstraints(strip_whitespace=False)]

    @field_validator("question")
    @classmethod
    def check_question(cls, question: str) -> str:
        if not question.strip():
            raise ValueError("Research question must be a non-blank string.")
        return question

    @model_validator(mode="after")
    def check_information_scope(self) -> ResearchIntent:
        for item in self.information_requirements:
            if item.section_id and (item.section_id not in self.section_ids or "section_ids" in self.inferred_fields):
                raise ValueError("Use only explicitly requested sections to scope information requirements.")
            if any(period.casefold() not in self.question.casefold() for period in item.periods):
                raise ValueError("Information requirement periods must appear in the question.")
        return self


class IntentInterpreter(Protocol):
    def __call__(self, question: str, output_schema: dict, /) -> Mapping[str, object]:
        """Interpret requirements only. Leave canonical identity resolution to the planner."""
        ...


class IntentInterpretationError(ValueError):
    """The interpreter did not supply usable research requirements."""


def interpret_intent(question: str, interpreter: IntentInterpreter) -> ResearchIntent:
    """Validate an injected interpretation and retain the original question."""
    if not isinstance(question, str) or not question.strip():
        raise ValueError("Research question must be a non-blank string.")
    try:
        raw = interpreter(question, IntentRequirements.model_json_schema())
    except Exception:
        raise IntentInterpretationError("Research intent interpretation failed.") from None
    try:
        requirements = IntentRequirements.model_validate(raw)
        return ResearchIntent(question=question, **requirements.model_dump())
    except ValidationError as exc:
        raise IntentInterpretationError(f"Invalid research intent. {validation_message(exc)}") from None


@dataclass(frozen=True)
class MissingRequirement:
    company: str
    fiscal_year: int
    section_id: str
    reason: Literal["unknown_company", "ambiguous_company", "missing_filing", "ambiguous_filing", "missing_section"]
    candidate_tickers: tuple[str, ...] = ()
    document_ids: tuple[str, ...] = ()


@dataclass(frozen=True)
class CompanyPartition:
    ticker: str
    question: str
    targets: tuple[SectionTarget, ...]


@dataclass(frozen=True)
class ResearchPlan:
    intent: ResearchIntent
    requested_companies: tuple[str, ...]
    groups: tuple[CompanyPartition, ...]
    missing_requirements: tuple[MissingRequirement, ...]
    additional_locations: tuple[SectionTarget, ...] | None = None

    @property
    def resolved_targets(self) -> tuple[SectionTarget, ...]:
        return tuple(target for group in self.groups for target in group.targets)

    @property
    def required_targets(self) -> tuple[SectionTarget, ...]:
        if self.additional_locations is None:
            return self.resolved_targets
        primary = {}
        for target in self.resolved_targets:
            primary.setdefault(target.document_id, target)
        return tuple(primary.values())

    @property
    def optional_targets(self) -> tuple[SectionTarget, ...]:
        required = set(self.required_targets)
        return tuple(target for target in self.resolved_targets if target not in required)

    @property
    def required_target_count(self) -> int:
        return len(self.required_targets) + len(self.missing_requirements)

    def delegation_shortfalls(self, limits: SharedLimits) -> tuple[str, ...]:
        """Check structural limits for one child per resolved group in one run."""
        group_count = sum(bool(group.targets) for group in self.groups)
        if not group_count:
            return ("no_resolved_targets",)
        shortfalls = []
        if limits.max_depth < 1:
            shortfalls.append("max_depth")
        if group_count > limits.max_delegations:
            shortfalls.append("max_delegations")
        if len(self.resolved_targets) > limits.max_partitions:
            shortfalls.append("max_partitions")
        return tuple(shortfalls)


_T = TypeVar("_T")


def _items(fetch_page: Callable[..., Page[_T]]) -> Iterator[_T]:
    offset = 0
    while True:
        page = fetch_page(offset=offset, limit=MAX_METADATA_ROWS)
        yield from page.items
        if page.next_offset is None:
            return
        offset = page.next_offset


def _name_key(name: str) -> str:
    return " ".join(name.casefold().split())


def resolve_research_plan(
    intent: ResearchIntent, corpus: CorpusEnvironment, *,
    additional_locations: tuple[SectionTarget, ...] | None = None,
) -> ResearchPlan:
    """Resolve required company/year/section slots against the snapshot inventory."""
    by_company_year: dict[tuple[str, int], list[Filing]] = defaultdict(list)
    tickers: dict[str, set[str]] = defaultdict(set)
    names: dict[str, set[str]] = defaultdict(set)
    for filing in _items(corpus.list_filings):
        tickers[_name_key(filing.ticker)].add(filing.ticker)
        names[_name_key(filing.company_name)].add(filing.ticker)
        by_company_year[filing.ticker, filing.fiscal_year].append(filing)

    years = sorted(set(intent.fiscal_years))
    inferred_sections = intent.objective == "review" and "section_ids" in intent.inferred_fields
    adaptive = additional_locations is not None
    if adaptive and (not inferred_sections or any(operand.section_id is not None for operand in intent.required_operands)):
        raise ValueError("Adaptive locations require inferred review sections and filing-level operands.")
    alternate = {pair.document_id: pair.section_id for pair in additional_locations or ()}
    if additional_locations and len(alternate) != len(additional_locations):
        raise ValueError("Use at most one additional location per filing.")
    accepted: list[SectionTarget] = []
    section_ids = list(dict.fromkeys(section.lower() for section in intent.section_ids))
    if not inferred_sections:
        section_ids.sort()
    missing_sections = section_ids[:1] if adaptive else section_ids
    selected = set()
    missing = []
    unresolved = set()
    if intent.company_selection == "all":
        selected.update(ticker for matches in tickers.values() for ticker in matches)
    else:
        selectors = sorted({_name_key(company) for company in intent.companies})
        for selector in selectors:
            candidates = tuple(sorted(tickers.get(selector) or names.get(selector, ())))
            if len(candidates) == 1:
                selected.add(candidates[0])
                continue
            unresolved.add(selector)
            reason = "ambiguous_company" if candidates else "unknown_company"
            missing.extend(MissingRequirement(selector, year, section, reason, candidate_tickers=candidates)
                           for year in years for section in missing_sections)

    groups = []
    for ticker in sorted(selected):
        targets = []
        for year in years:
            filings = by_company_year[ticker, year]
            if len(filings) != 1:
                reason = "ambiguous_filing" if filings else "missing_filing"
                document_ids = tuple(sorted(filing.document_id for filing in filings))
                missing.extend(MissingRequirement(ticker, year, section, reason, document_ids=document_ids)
                               for section in missing_sections)
                continue
            document_id = filings[0].document_id
            available = {section.section_id for section in _items(
                lambda **page: corpus.list_sections(document_id, **page)
            )}
            other = alternate.get(document_id)
            if other is not None:
                if other not in available or other in section_ids:
                    raise ValueError("An additional location must be a distinct section in the requested filing.")
                accepted.append(SectionTarget(document_id, other))
            for section in section_ids:
                if section in available:
                    targets.append(SectionTarget(document_id, section))
                elif adaptive:
                    if section == section_ids[0] and other is None and not available.intersection(section_ids):
                        missing.append(MissingRequirement(ticker, year, section, "missing_section", document_ids=(document_id,)))
                elif (not inferred_sections or not available.intersection(section_ids)
                      or any((operand.ticker, operand.filing_year, operand.section_id) == (ticker, year, section)
                             for operand in intent.required_operands)):
                    missing.append(MissingRequirement(ticker, year, section, "missing_section",
                                                      document_ids=(document_id,)))
            if other is not None:
                targets.append(accepted[-1])
        groups.append(CompanyPartition(ticker, intent.question, tuple(targets)))

    if set(accepted) != set(additional_locations or ()):
        raise ValueError("An additional location lies outside the resolved filing scope.")
    missing.sort(key=lambda entry: (entry.company, entry.fiscal_year, entry.section_id))
    return ResearchPlan(intent, tuple(sorted(selected | unresolved)), tuple(groups), tuple(missing),
                        tuple(accepted) if adaptive else None)
