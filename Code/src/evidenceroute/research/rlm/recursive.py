"""Sequential model-directed delegation with scoped tools and shared limits."""

from __future__ import annotations

import re
from collections.abc import Callable, Iterable

from dataclasses import asdict, dataclass, replace
from time import monotonic
from typing import Literal
from uuid import uuid4

from pydantic import Field, ValidationError

from evidenceroute.research.rlm.adaptive_scope import QuestionFocus, _matches
from evidenceroute.research.rlm.budget import BudgetExceeded, FinalizationPolicy, SharedBudget, SharedLimits
from evidenceroute.research.rlm.comparison import (
    CompactAssessment, CompactComparisonDraft, Comparison, _has_ai_context, render_comparisons,
    ranked_cross_year_pairs, resolve_comparison, resolve_reference_comparison,
)
from evidenceroute.research.rlm.discovery import Candidate, CandidatePageRequest, CorpusScan, _section_query_terms
from evidenceroute.research.rlm.controller import (
    ExecutionTrace, RootController, RootLimits, RootModelClient, ToolTrace, _FinishAction, _ReferenceSynthesis,
)
from evidenceroute.research.rlm.coverage import CoverageReport, ResearchScope, SectionTarget
from evidenceroute.research.rlm.environment import CorpusEnvironment
from evidenceroute.research.rlm.evidence_recovery import (
    RecoveryRead, choose_recovery, evidence_ready, focused_semantic_read, information_read,
)
from evidenceroute.research.rlm.obligations import omitted_dependencies, slot_id, text_has_period
from evidenceroute.research.rlm.findings import (
    MAX_FINDINGS, MAX_FINDINGS_PER_SUBMISSION, AnalysisStatus, EvidenceDraft, Finding, FindingDraft, FindingEvidence,
    FindingValidationError, FindingValidationIssue, PartitionCoverage, SpanEvidenceDraft, SpanFindingDraft,
    CaptureFindings, ComparativeCaptureFindings, PlannedCaptureFindings, ScopedCaptureFindings, SubmitFindings, finding_schema_issues, partition_status,
    RequirementAssessment, assessment_rows, evidence_passages,
    finding_signature, normalized_claim, render_findings, retain_supported_sentences, unsupported_amount, unsupported_assertion,
)
from evidenceroute.research.rlm.synthesis import Conclusion, SourceOperand, render_conclusion, resolve_conclusions
from evidenceroute.research.rlm.planning import ResearchPlan
from evidenceroute.research.rlm.retrieval_runtime import passage_embedder
from evidenceroute.retrieval.rerank import RerankerError
from evidenceroute.research.rlm.scoped import ScopedCorpus
from evidenceroute.research.rlm.spans import passage_spans
from evidenceroute.research.rlm.tools import (
    READ_PRIOR_FINDINGS, SUBMIT_FINDINGS, DispatchResult, EvidenceRef, Identifier, StrictInput, error_observation, observation_json,
    search_page_key, validation_message,
)
from evidenceroute.retrieval.tokenization import tokenize


_CROSS_YEAR_CLAIM = re.compile(
    r"\b(?:both (?:fiscal )?years|year over year|year-over-year|"
    r"(?:prior|previous|earlier|later)[ -]year (?:filings?|disclosures?))\b", re.IGNORECASE,
)

class _Partition(StrictInput):
    document_id: Identifier
    section_id: Identifier


class _Delegate(StrictInput):
    question: str = Field(min_length=1, max_length=1_500)
    goal: str = Field(min_length=1, max_length=750)
    partitions: list[_Partition] = Field(min_length=1, max_length=500)


class _PriorFindingPage(StrictInput):
    offset: int = Field(default=0, ge=0)
    limit: int = Field(default=2, ge=1, le=4)


FindingKey = tuple[str, frozenset[FindingEvidence], AnalysisStatus, str | None, str | None]


@dataclass(frozen=True)
class Invocation:
    run_id: str
    invocation_id: str
    parent_id: str | None
    depth: int
    question: str
    goal: str | None
    partitions: tuple[SectionTarget, ...] | None
    required_operands: tuple[SourceOperand, ...] = ()
    recovery_slot_id: str | None = None


@dataclass
class DelegationTrace:
    status: Literal["rejected", "failed", "incomplete", "finished", "oversized"]
    error: str | None = None
    invocation: Invocation | None = None
    child: ExecutionTrace | None = None
    delivered_finding_ids: tuple[str, ...] = ()
    initial_assignment: bool = False
    offered_finding_ids: tuple[str, ...] = ()
    offered_comparison_indices: tuple[int, ...] = ()
    full_observation_bytes: int | None = None
    finding_references: tuple[tuple[str, str], ...] = ()


class RecursiveResearch:
    """Start a run with a fresh client per invocation and a single shared budget."""

    def __init__(
        self, corpus: CorpusEnvironment, model_factory: Callable[[Invocation], RootModelClient], *,
        shared_limits: SharedLimits | None = None, local_limits: RootLimits | None = None,
        finalization: FinalizationPolicy | None = None,
        child_guidance: str | None = None,
        comparison_scan: CorpusScan | None = None,
        discovery_scan: CorpusScan | None = None,
        max_root_reinvestigation_calls: int | None = None,
        comparative_capture: bool = False,
        legacy_planned_execution: bool = False,
        clock: Callable[[], float] = monotonic,
    ):
        self.corpus = corpus
        self.model_factory = model_factory
        self.shared_limits = shared_limits if shared_limits is not None else SharedLimits()
        self.local_limits = local_limits if local_limits is not None else RootLimits()
        self.clock = clock
        if comparative_capture and finalization is None:
            raise ValueError("Comparative evidence capture requires a protected finalization policy.")
        self.finalization = finalization
        self.comparative_capture = comparative_capture
        self.legacy_planned_execution = legacy_planned_execution
        self.child_guidance = child_guidance
        self.comparison_scan = comparison_scan
        self.discovery_scan = discovery_scan
        self._evidence_plan: ResearchPlan | None = None
        self._ledger = None
        self._scope_seeds: dict[SectionTarget, tuple[Candidate, ...]] = {}
        self._scope_focus: dict[SectionTarget, tuple[str, ...]] = {}
        self._prior_findings: tuple[Finding, ...] = ()
        if max_root_reinvestigation_calls is not None and (
            type(max_root_reinvestigation_calls) is not int or max_root_reinvestigation_calls < 0
        ):
            raise ValueError("Root reinvestigation call limit must be a nonnegative integer.")
        self.max_root_reinvestigation_calls = max_root_reinvestigation_calls

    def run(
        self, question: str, *, partitions: tuple[SectionTarget, ...] | None = None,
        run_id: str | None = None,
        root_delegation_groups: tuple[tuple[SectionTarget, ...], ...] | None = None,
        delegation_first: bool = False,
        _budget: SharedBudget | None = None,
        _id_prefix: str = "",
        required_operands: tuple[SourceOperand, ...] = (),
    ) -> ExecutionTrace:
        if not isinstance(question, str) or not question.strip():
            raise ValueError("Research question must be a non-blank string.")
        if len(required_operands) > 8:
            raise ValueError("A generic conclusion supports at most eight required operands.")
        required_operands = tuple(SourceOperand.model_validate(operand) for operand in required_operands)
        budget = _budget if _budget is not None else SharedBudget(self.shared_limits, self.clock, finalization=self.finalization)
        if partitions is not None:
            partitions = tuple(partitions)
            if not partitions or len(partitions) > self.shared_limits.max_partitions:
                raise ValueError("Root authorization must fit the partition limit and be nonempty.")
            self._validate_partitions(partitions)
        groups = None
        if root_delegation_groups is not None:
            groups = frozenset(frozenset(group) for group in root_delegation_groups)
            if not groups or any(not group or not group.issubset(partitions or ()) for group in groups):
                raise ValueError("Root delegation groups must be nonempty subsets of authorized pairs.")
        if delegation_first:
            if (not groups or len(groups) != len(root_delegation_groups)
                    or any(len(group) != len(set(group)) for group in root_delegation_groups)
                    or sum(map(len, groups)) != len(partitions or ()) or set().union(*groups) != set(partitions or ())):
                raise ValueError("Delegation-first research requires disjoint whole groups covering the root scope.")
            if len(groups) > self.shared_limits.max_delegations or self.shared_limits.max_depth < 1:
                raise ValueError("Initial groups must fit the shared delegation and depth limits.")
            budget.initial_delegations_left = len(groups)
            budget.initial_partitions_left = len(partitions)
            if self._evidence_plan is not None:
                budget.initial_optional_partitions_left = len(set(self._evidence_plan.optional_targets).intersection(partitions))
            required_reads = len(partitions) - budget.initial_optional_partitions_left
            if budget.finalization is not None and (
                (self.comparative_capture and self.comparison_scan is not None)
                or ((self.discovery_scan is not None or self._evidence_plan is not None) and self.comparison_scan is None)
            ):
                budget.protect_initial_reads = budget.limits.max_corpus_attempts >= required_reads
                budget.protect_initial_capture = budget.limits.max_corpus_attempts >= required_reads + len(groups)
        invocation = Invocation(run_id or uuid4().hex, f"{_id_prefix}root", None, 0, question, None, partitions, required_operands)
        return self._invoke(invocation, budget, [], budget.deadline, groups)

    def _validate_partitions(self, partitions: tuple[SectionTarget, ...]) -> None:
        if len(set(partitions)) != len(partitions):
            raise ValueError("Partition pairs must be unique.")
        for pair in partitions:
            self.corpus.get_section(pair.document_id, pair.section_id, limit=1)

    def _invoke(
        self, invocation: Invocation, budget: SharedBudget, clients: list[RootModelClient],
        parent_deadline: float,
        root_groups: frozenset[frozenset[SectionTarget]] | None = None,
    ) -> ExecutionTrace:
        with budget.invocation_allocation(root=invocation.depth == 0):
            return self._run_invocation(invocation, budget, clients, parent_deadline, root_groups)

    def _run_invocation(
        self, invocation: Invocation, budget: SharedBudget, clients: list[RootModelClient],
        parent_deadline: float,
        root_groups: frozenset[frozenset[SectionTarget]] | None,
    ) -> ExecutionTrace:
        model = self.model_factory(invocation)
        bind = getattr(model, "bind_execution_budget", None)
        if any(model is previous for previous in clients) or not callable(bind):
            raise ValueError("The factory must return a fresh, budget-aware model client.")
        bind(budget)
        session = RecursiveSession(self, invocation, budget, clients, parent_deadline, root_groups)
        if self.comparison_scan is not None:
            enable = getattr(model, "enable_comparative_finish", None)
            if callable(enable):
                enable()
        clients.append(model)
        budget.model_sessions += 1
        partitions = invocation.partitions
        view = self.corpus if partitions is None else ScopedCorpus(self.corpus, partitions)
        scope = ResearchScope() if partitions is None else ResearchScope(
            tuple(sorted({pair.document_id for pair in partitions})), partitions,
        )
        controller = RootController(view, model, limits=self.local_limits, clock=self.clock, include_spans=True,
                                    comparative=self.comparison_scan is not None)
        if self._ledger is not None and invocation.depth:
            from evidenceroute.research.rlm.investigator import run_investigator

            question = self._evidence_plan.intent.question
            question += "\nTopic: " + self._evidence_plan.intent.topic
            question += "\nAuthorized sections: " + observation_json(partitions)
            if invocation.goal and invocation.goal != self._evidence_plan.intent.topic:
                question += "\nInvestigate this subproblem: " + invocation.goal
            if self.child_guidance:
                question += "\n" + self.child_guidance
            if self._evidence_plan.intent.objective == "year_over_year":
                question += ("\nInvestigate each requested period independently for evidence and counterevidence. "
                             "Retain partial observations. Draw a relationship only from evidence that establishes it.")
            return run_investigator(controller, question, scope, session)
        prompt = invocation.question
        if session.generic_root:
            enable = getattr(model, "enable_generic_root", None)
            if callable(enable):
                enable()
            prompt += (" For a supported synthesis, bind every required operand to an acknowledged alias: "
                       "dN from a delivered finding or sN from a submission receipt. "
                       "Copy ticker, filing_year, and section_id from that finding. Do not send finding_id as ref. "
                       "Leave period_text null unless that exact text is in the bound quote. "
                       "Preserve the requested metric, unit, period, and qualifiers. A related measure is not a substitute. "
                       "Say only what the bound passages support, including any stated cause or reporting history. "
                       "Keep the answer to a few short sentences. Statement max 1200 characters, qualification max 600. "
                       "For a direct answer, one supporting binding is enough when no operands are required. "
                       "With insufficient_evidence, describe the gap in the reviewed passages and omit unsupported claims. "
                       "Bindings may be empty when no passage is useful.")
            if invocation.required_operands:
                prompt += "\nEach conclusion requires these source operands: " + observation_json(invocation.required_operands)
                if any(operand.section_id is None for operand in invocation.required_operands):
                    prompt += " A null section accepts any authorized section in that filing. In bindings, name the actual section."
        if invocation.goal is not None:
            prompt += f"\nAnalysis goal: {invocation.goal}"
        if invocation.depth > 0 and self.child_guidance:
            lines = [
                line for line in self.child_guidance.split("\n")
                if not (line.startswith("Original research question: ")
                        and line.removeprefix("Original research question: ") in invocation.question)
            ]
            if lines:
                prompt += "\nInvestigation guidance: " + "\n".join(lines)
        if partitions is not None and not (session.delegation_first and self._evidence_plan is not None):
            prompt += "\nAuthorized partitions: " + observation_json([vars(pair) for pair in partitions])
        if session.optional_targets:
            optional = [pair for pair in partitions if pair in session.optional_targets]
            prompt += "\nOptional evidence locations in the assigned filings: " + observation_json(optional)
        if self.discovery_scan is not None and not session.delegation_first:
            shortlist = self.discovery_scan.shortlist(
                partitions or (), include_identity=False, per_section=2 if session.focused_investigation else 3,
            )
            prompt += (
                "\nQuestion-ranked candidates: " + observation_json(shortlist)
                + "\nRead the best candidate for each unresolved part before extra hits from a part you already support. "
                "One get_spans call can take four span IDs from one chunk. "
                "Use search only for unresolved parts or alternative wording. Reuse delivered spans and findings. "
                "If a filing section has no useful candidates, try another authorized section. No lexical miss proves absence."
                + (" A retrieved passage can be relevant without the question's exact words. "
                   "Similarity is a retrieval signal, not proof that the passage supports a claim."
                   if getattr(self.corpus, "retrieval_mode", "lexical") == "hybrid" else "")
            )
        if self.comparison_scan is not None and not session.delegation_first:
            shortlist = self.comparison_scan.shortlist(partitions or ())
            prompt += ("\nCandidates by source: " + observation_json(shortlist)
                       + "\nInvestigate each requested period and look independently for counterevidence. "
                       "Use span hints and scoped searches to find responsive evidence. "
                       "A search miss cannot establish absence.")
        if session.delegation_first:
            prompt += ("\nStart with one delegate_research call per company, keeping all its fiscal years together. "
                       "Once every admitted group has an attempt, synthesize delivered results or investigate specific gaps.")
        elif invocation.depth < budget.limits.max_depth:
            prompt += "\nUse delegate_research only for a narrower subproblem."
        if session.focused_investigation:
            prompt += ("\nCapture distinct observations that answer the question, with exact delivered span IDs. "
                       "Report uncertainty and conflicts, and select useful finding aliases in finish_research.")
        else:
            prompt += (
                "\nUse submit_findings as soon as you have supported claims from acknowledged chunk and span IDs. "
                "Keep evidence for each finding in one document and section. In reference synthesis, select the returned sN "
                "references and dN references from delivered child findings. The host derives citations and renders the answer. "
                "Report uncertainty and conflicts. Search misses do not establish absence."
            )
        if session.compact_comparative:
            prompt += (" Capture grounded source-local observations, including partial support and counterevidence. "
                       "State uncertainty separately. Evaluate the relationship against the question's criteria. "
                       "Copy acknowledged chunk and span IDs and use retained finding references in the finish.")
            enable = getattr(model, "enable_compact_comparative_finish", None)
            if callable(enable):
                enable()
        elif self.comparison_scan is not None:
            prompt += (" Reassess short references in synthesis.comparisons. In a legacy finish, use one-based "
                       "finding indices for comparisons.")
        if session.prior_findings:
            prompt += (" Use read_prior_findings to inspect retained excerpts for your assigned scope. "
                       "Acknowledge their delivery before selecting their dN references.")
        return controller.run(prompt, scope=scope, _recursive=session)


class RecursiveSession:
    def __init__(
        self, runner: RecursiveResearch, invocation: Invocation, budget: SharedBudget,
        clients: list[RootModelClient], parent_deadline: float,
        root_groups: frozenset[frozenset[SectionTarget]] | None,
    ):
        self.runner = runner
        self.invocation = invocation
        self.budget = budget
        self.clients = clients
        self.parent_deadline = parent_deadline
        self.root_groups = root_groups
        self.delegation_first = invocation.depth == 0 and budget.initial_delegations_left > 0
        self.unassigned_groups = set(root_groups or ()) if self.delegation_first else set()
        self.direct_ids: set[str] = set()
        self.direct_spans: dict[str, set[str]] = {}
        self.attempted_spans: set[tuple[str, str]] = set()
        self.recovery_page_cursors: dict = {}
        self.investigated_locations: set[SectionTarget] = set()
        self.delivered_search_pages: set[tuple] = set()
        self.delivered_candidate_pages: set[tuple[str, str, int, int]] = set()
        self.delivered_span_text: dict[tuple[str, str, str], tuple[str, str]] = {}
        self.delivered_findings: dict[str, Finding] = {}
        authorized = set(invocation.partitions or ())
        self.prior_findings = {
            finding.finding_id: finding for finding in runner._prior_findings
            if all(SectionTarget(item.source.document_id, item.source.section_id) in authorized for item in finding.evidence)
        }
        self.prior_refs: dict[str, str] = {}
        self.compact_comparative = runner.comparison_scan is not None and (runner.comparative_capture or runner._ledger is not None)
        self.capture_reserved = (bool(authorized) and invocation.depth > 0
                                 and (runner._ledger is not None or budget.active_allocation is not None
                                      and (self.compact_comparative or self.compact_generic_reads)))
        evidence_plan = runner._evidence_plan
        self.optional_targets = set(evidence_plan.optional_targets).intersection(authorized) if evidence_plan else set()
        self.scope_focus = {pair: terms for pair, terms in runner._scope_focus.items() if pair in authorized}
        self.untried_sources = authorized - self.optional_targets if self.capture_reserved else set()
        self.capture_spans: dict[SectionTarget, set[tuple[str, str]]] = {}
        self.capture_seen: dict[SectionTarget, set[tuple[str, str]]] = {}
        self.capture_recovery_used: set[SectionTarget] = set()
        self.capture_repair: set[SectionTarget] = set()
        self.capture_sufficiency: Literal["sufficient", "needs_evidence"] | None = None
        self.capture_assessment = "assessment_missing"
        self.recovery_used = False
        self.recovery_capture: dict[SectionTarget, set[tuple[str, str]]] = {}
        self.requirement_aliases: dict[str, str] = {}
        self.claim_repairs: dict[tuple[SectionTarget, str], SpanFindingDraft] = {}
        self.attempted_claim_repairs: set[tuple[SectionTarget, str]] = set()
        self.reference_synthesis = bool(invocation.required_operands) or self.compact_comparative or self.compact_generic_reads or (
            invocation.depth == 0 and runner.comparison_scan is not None
        )
        self.generic_root = invocation.depth == 0 and runner.comparison_scan is None
        self.conclusions: tuple[Conclusion, ...] = ()
        self.withheld_conclusions = False
        self.conclusion_rejections: tuple = ()
        self.acknowledged_references: dict[str, Finding] = {}
        self.submitted_findings: dict[str, Finding] = {}
        self.retained_findings: dict[FindingKey, Finding] = {}
        self.next_reference = 1
        self.selected_inherited_findings: tuple[Finding, ...] = ()
        self.selected_local_finding_ids: tuple[str, ...] = ()
        self.comparisons: tuple[Comparison, ...] = ()
        self.used_finding_ids: tuple[str, ...] = ()
        self.analysis_status: AnalysisStatus = "incomplete"

    @property
    def compact_generic_reads(self) -> bool:
        return self.runner._ledger is not None or self.runner.comparison_scan is None and (
            self.runner.discovery_scan is not None or self.runner._evidence_plan is not None
        )

    @property
    def focused_investigation(self) -> bool:
        return self.capture_reserved and self.runner._evidence_plan is not None

    def information_gaps(self):
        ledger = self.runner._ledger
        retained = (*ledger.findings.values(), *self.submitted_findings.values(), *self.delivered_findings.values())
        gaps = ledger.unresolved(self.invocation.partitions or (), retained)
        focus = self.invocation.recovery_slot_id
        return tuple(slot for slot in gaps if slot_id(slot) == focus or slot.dependency_of == focus) if focus else gaps

    def complete_assignment_scope(self) -> bool:
        ledger = self.runner._ledger
        partitions = set(self.invocation.partitions or ())
        groups = (group for group in self.runner._evidence_plan.groups if partitions.intersection(group.targets))
        requested = tuple(pair for group in groups for pair in group.targets)
        return not omitted_dependencies(requested, tuple(partitions), (*ledger.obligations, *ledger.information))

    @staticmethod
    def _capture_locators(step: ToolTrace) -> Iterable[tuple[SectionTarget, str, str]]:
        if step.delivery_error or not (step.observation or {}).get("ok"):
            return
        spans = step.observation.get("span_ids", {})
        for ref in step.evidence:
            for span in spans.get(ref.chunk_id, ()):
                yield SectionTarget(ref.document_id, ref.section_id), ref.chunk_id, span

    def capture_candidates(self, pending: Iterable[ToolTrace]) -> dict[SectionTarget, set[tuple[str, str]]]:
        """Plan from the request's evidence. Only acknowledged spans can validate a submission."""
        if not self.capture_reserved or len(self.retained_findings) >= MAX_FINDINGS:
            return {}
        locators = {source: spans.copy() for source, spans in self.capture_spans.items()}
        for operation in pending:
            for source, chunk, span in self._capture_locators(operation):
                locators.setdefault(source, set()).add((chunk, span))
        captured = self.submitted_sources()
        if self.runner._ledger is not None:
            retained = tuple(self.submitted_findings.values()) + tuple(self.delivered_findings.values())
            for obligation in self.runner._ledger.for_scope(self.invocation.partitions or ()):
                if not any(obligation.accepts(finding) for finding in retained):
                    captured.difference_update(obligation.locations)
            for item in self.information_gaps():
                captured.difference_update(item.locations)
            if self.capture_sufficiency == "needs_evidence":
                captured.clear()
        candidates = {}
        for source, spans in locators.items():
            if source in captured:
                continue
            fresh = spans - self.capture_seen.get(source, set())
            if fresh:
                # A newly delivered span can supply the antecedent, unit, or scope of an older span.
                chunks = {chunk for chunk, _ in fresh}
                candidates[source] = (fresh | {item for item in spans if item[0] in chunks}
                                      if self.runner._ledger is not None else fresh)
            elif (self.runner._ledger is None and source in self.capture_repair
                  and source not in self.capture_recovery_used):
                candidates[source] = spans
        for source, terms in self.scope_focus.items():
            if source in candidates or source in self.capture_recovery_used:
                continue
            fresh = locators.get(source, set()) - self.capture_seen.get(source, set())
            if not fresh:
                continue
            focus = QuestionFocus.from_question(self.runner._evidence_plan.intent.question, terms)
            covered = set().union(*(
                _matches(item.quote, terms) for finding in self.submitted_findings.values()
                for item in finding.evidence if item.source.document_id == source.document_id and focus.rank(item.quote)[0] >= 2
            ))
            gaps = tuple(term for term in terms if term not in covered)
            if gaps:
                matches = set()
                for chunk_id, span in fresh:
                    chunk = self.runner.corpus.get_chunk(chunk_id)
                    start, end = passage_spans(chunk.text)[span]
                    text = chunk.text[start:end]
                    if focus.rank(text)[0] >= 2 and _matches(text, gaps):
                        matches.add((chunk_id, span))
                if matches:
                    candidates[source] = matches
        open_sources = set()
        if self.runner._ledger is not None:
            retained = tuple(self.submitted_findings.values()) + tuple(self.delivered_findings.values())
            open_sources = {pair for item in self.runner._ledger.for_scope(self.invocation.partitions or ())
                            if not any(item.accepts(finding) for finding in retained) for pair in item.locations}
        for source, spans in self.recovery_capture.items():
            if open_sources and source not in open_sources:
                continue
            if spans & locators.get(source, set()):
                candidates.setdefault(source, spans)
        return candidates

    def start_capture(self, candidates: dict[SectionTarget, set[tuple[str, str]]]) -> None:
        for source, spans in candidates.items():
            self.recovery_capture.pop(source, None)
            seen = self.capture_seen.setdefault(source, set())
            if spans <= seen:
                self.capture_recovery_used.add(source)
            seen.update(spans)
        self.capture_repair.update(candidates)

    def complete_capture(self, candidates: Iterable[SectionTarget], step: ToolTrace) -> None:
        if step.error or not step.accepted_finding_refs:
            if step.submitted_finding_count == 0 and not step.finding_validation:
                # Keep the unresolved source and move on until new context arrives.
                self.capture_recovery_used.update(candidates)
            return
        accepted = {
            SectionTarget(item.evidence[0].source.document_id, item.evidence[0].source.section_id)
            for ref in step.accepted_finding_refs if (item := self.submitted_findings.get(ref)) is not None
        } - {
            step.finding_sources[index] for index in step.finding_sources
            if any(issue.path.startswith(f"findings[{index}]") for issue in step.finding_validation)
        }
        self.capture_repair.difference_update(set(candidates) & accepted)

    def can_capture_more(self) -> bool:
        return len(self.retained_findings) < MAX_FINDINGS and bool(
            set(self.invocation.partitions or ()) - self.submitted_sources()
        )

    @property
    def remaining_findings(self) -> int:
        return MAX_FINDINGS - len(self.retained_findings)

    def submitted_sources(self) -> set[SectionTarget]:
        return {SectionTarget(item.source.document_id, item.source.section_id)
                for finding in self.submitted_findings.values() for item in finding.evidence}

    @property
    def recovery_available(self) -> bool:
        return (self.capture_reserved and self.runner._evidence_plan is not None
                and not self.recovery_used and len(self.retained_findings) < MAX_FINDINGS)

    def evidence_sources(self) -> tuple[tuple[SourceOperand, tuple[SectionTarget, ...]], ...]:
        plan = self.runner._evidence_plan
        if plan is None:
            return ()
        partitions = self.invocation.partitions or ()
        filings = {pair.document_id: self.runner.corpus.get_filing(pair.document_id) for pair in partitions}
        operands = list(plan.intent.required_operands)
        for pair in partitions:
            if pair in self.optional_targets:
                continue
            filing = filings[pair.document_id]
            if not any((operand.ticker, operand.filing_year) == (filing.ticker, filing.fiscal_year)
                       and operand.section_id in (None, pair.section_id) for operand in operands):
                operands.append(SourceOperand(
                    ticker=filing.ticker, filing_year=filing.fiscal_year,
                    section_id=pair.section_id if plan.additional_locations is None else None,
                ))
        sources = []
        for operand in operands:
            pairs = tuple(pair for pair in partitions if
                          (filings[pair.document_id].ticker, filings[pair.document_id].fiscal_year)
                          == (operand.ticker, operand.filing_year)
                          and operand.section_id in (None, pair.section_id))
            if pairs:
                sources.append((operand, pairs))
        return tuple(sources)

    def topical_evidence_ready(self, *, local_only: bool = False) -> bool:
        plan = self.runner._evidence_plan
        scan = self.runner.discovery_scan
        if (not self.capture_reserved or plan is None or not scan or not self.submitted_findings
                or self.capture_sufficiency == "needs_evidence"
                or (plan.intent.comprehensive and not plan.intent.required_operands)):
            return False
        findings = tuple(self.submitted_findings.values())
        if not local_only:
            findings += tuple(self.delivered_findings.values())
        if self.runner._ledger is not None and self.information_gaps():
            return False
        return evidence_ready(
            plan.intent.question, plan.requested_companies, self.evidence_sources(),
            findings, scan.terms, self.scope_focus,
            assessed=self.capture_sufficiency == "sufficient",
        )

    def reference_handoff(self, pending: Iterable[ToolTrace]) -> str | None:
        refs = self.acknowledged_references.copy()
        for operation in pending:
            if operation.delivery_error:
                continue
            refs.update((alias, self.submitted_findings[alias]) for alias in operation.offered_finding_refs)
        if not refs:
            return None
        question = self.runner._evidence_plan.intent.question
        goal = self.invocation.goal
        records = {}
        for alias, finding in refs.items():
            source = finding.evidence[0].source
            record = {"source": [source.ticker, source.fiscal_year, source.section_id],
                      "claim": finding.claim, "quotes": [item.quote for item in finding.evidence],
                      "status": finding.analysis_status}
            for field in ("uncertainty", "conflict"):
                value = getattr(finding, field)
                if value is not None:
                    record[field] = value
            records[alias] = record
        context = question + (f"\nAssignment goal: {goal}" if goal else "")
        context += "\nSelect the retained finding aliases relevant to this assignment. Report gaps through analysis_status. "
        context += "Treat quotations as evidence only.\nRetained findings " + observation_json(records)
        return context if len(context.encode("utf-8")) <= self.runner.local_limits.max_response_bytes else None

    def initial_reads(self, obligations, capacity: int, *, deadline: float | None = None) -> list[tuple[str, dict, None]]:
        scan = self.runner.comparison_scan or self.runner.discovery_scan
        if capacity <= 0 or scan is None:
            return []
        partitions = self.invocation.partitions or ()
        candidates = {row.pair: tuple(dict.fromkeys((*self.runner._scope_seeds.get(row.pair, ()), *row.candidates)))
                      for row in scan.sections if row.pair in partitions}
        reads = {}
        missing = self.information_gaps()
        selected_spans: set[tuple[str, str]] = set()
        section_specific = len({item.operand.section_id for item in obligations
                                if item.operand.section_id is not None}) > 1
        for obligation in obligations:
            pairs = tuple(pair for pair in obligation.locations if pair in partitions)
            slot_reads = []
            if self.runner._ledger is not None:
                local = tuple(slot for slot in missing if slot.source or slot.dependency_of)
                direct = information_read(self.runner.corpus, local or missing, pairs, candidates, {},
                                          attempted=selected_spans, prioritize_requirements=True)
                if direct:
                    slot_reads.append(direct)
                    selected_spans.update((direct.chunk_id, span) for span in direct.spans)
                    reads.setdefault(direct.chunk_id, []).extend(direct.spans)
            eligible = () if slot_reads else sorted(missing, key=lambda slot: not bool(slot.source))
            for slot in eligible:
                if len(reads) >= capacity:
                    break
                if not any(pair in slot.locations for pair in pairs):
                    continue
                direct = information_read(
                    self.runner.corpus, (slot,), pairs, candidates, {}, attempted=selected_spans,
                )
                if direct is None and self.runner._ledger is None:
                    direct = focused_semantic_read(
                        self.runner.corpus, (slot,), pairs, {}, attempted=selected_spans,
                        expired=self._retrieval_expired(deadline),
                    )
                if direct and direct.chunk_id:
                    slot_reads.append(direct)
                    selected_spans.update((direct.chunk_id, span) for span in direct.spans)
                    reads.setdefault(direct.chunk_id, []).extend(direct.spans)
                    if self.runner._ledger is not None:
                        break
            if slot_reads:
                pass
            elif obligation.operand.section_id is not None and section_specific:
                # Discovery already ranks exact-section hits against that section's
                # question clause. Global phrase overlap can undo that ordering.
                best = next((hit for pair in pairs for hit in candidates.get(pair, ()) if hit.matching_span_ids), None)
                if best:
                    span_limit = 3 if best.rerank_score is not None else 2
                    reads.setdefault(best.chunk_id, []).extend(best.matching_span_ids[:span_limit])
            else:
                read = choose_recovery(self.runner.corpus, ((obligation.operand, pairs),), candidates,
                                       self.optional_targets, (), {}, set(), urgent=False, phrases=scan.terms,
                                       attempted_chunks=set(), question=self.runner._evidence_plan.intent.question)
                if read and read.chunk_id:
                    reads.setdefault(read.chunk_id, []).extend(read.spans)
            if len(reads) >= capacity:
                break
        return [("get_spans", {"chunk_id": chunk, "span_ids": list(dict.fromkeys(spans))[:4]}, None)
                for chunk, spans in reads.items()]

    def unexplored_information_locations(self, slots) -> tuple[SectionTarget, ...]:
        relevant = {pair for slot in slots for pair in slot.locations}
        return tuple(pair for pair in self.invocation.partitions or ()
                     if pair in relevant and pair not in self.investigated_locations)

    def _retrieval_expired(self, deadline: float | None):
        limit = min(self.parent_deadline, self.budget.deadline, deadline if deadline is not None else float("inf"))
        return lambda: self.runner.clock() >= limit

    def recovery_read(
        self, pending: Iterable[ToolTrace], *, urgent: bool, exclude: set[SectionTarget] | None = None,
        deadline: float | None = None,
    ) -> RecoveryRead | None:
        managed = self.runner._ledger is not None
        if (not managed and not self.recovery_available) or len(self.retained_findings) >= MAX_FINDINGS:
            return None
        partitions = self.invocation.partitions or ()
        candidates = dict(self.runner._scope_seeds)
        scan = self.runner.discovery_scan or (self.runner.comparison_scan if managed else None)
        if scan is not None:
            for row in scan.sections:
                if row.pair in partitions:
                    candidates[row.pair] = tuple(dict.fromkeys((*candidates.get(row.pair, ()), *row.candidates)))
        seen = {chunk: spans.copy() for chunk, spans in self.direct_spans.items()}
        for operation in pending:
            for _, chunk, span in self._capture_locators(operation):
                seen.setdefault(chunk, set()).add(span)
        phrases = scan.terms if scan else tuple(dict.fromkeys(
            term for pair in partitions for candidate in candidates.get(pair, ()) for term in candidate.terms
        ))
        sources = self.evidence_sources()
        if managed:
            blocked = exclude or set()
            missing = self.information_gaps()
            alternatives = tuple(pair for pair in self.unexplored_information_locations(missing)
                                 if pair not in blocked)
            complementary = {pair for slot in missing for pair in self.runner._ledger.next_locations(slot)
                             if pair not in blocked}
            alternate_periods = tuple(pair for pair in partitions if pair in complementary)
            untried_recovery = tuple(pair for pair in partitions if pair not in blocked)
            prioritized = set()
            for group in (alternatives, alternate_periods, untried_recovery, partitions):
                locations = tuple(pair for pair in group if pair not in prioritized)
                if not locations:
                    continue
                prioritized.update(locations)
                read = information_read(self.runner.corpus, missing, locations, candidates, seen,
                                        delivered_text=set(self.delivered_span_text), attempted=self.attempted_spans,
                                        prioritize_requirements=True, scan_unread=False)
                if read is None and locations == alternatives:
                    alternative_sources = tuple(
                        (operand, eligible) for operand, pairs in sources
                        if (eligible := tuple(pair for pair in alternatives if pair in pairs))
                    )
                    read = choose_recovery(
                        self.runner.corpus, alternative_sources, candidates, self.optional_targets,
                        (), seen, set(), urgent=True, phrases=phrases, attempted_chunks=self.direct_ids,
                        question=self.runner._evidence_plan.intent.question, attempted_spans=self.attempted_spans,
                    )
                if read is not None and read.chunk_id is not None:
                    return read
            sources = tuple((item.operand, tuple(pair for pair in item.locations if pair in partitions and pair not in blocked))
                            for item in self.runner._ledger.for_scope(partitions))
            sources = tuple((operand, pairs) for operand, pairs in sources if pairs)
        read = choose_recovery(
            self.runner.corpus, sources, candidates, self.optional_targets,
            tuple(self.submitted_findings.values()) + tuple(self.delivered_findings.values()),
            seen, self.untried_sources, urgent=urgent, phrases=phrases,
            attempted_chunks=self.direct_ids, focus=self.scope_focus, delivered_text=set(self.delivered_span_text),
            question=self.runner._evidence_plan.intent.question if self.runner._evidence_plan else self.invocation.question,
            attempted_spans=self.attempted_spans,
        )
        if managed and (read is None or read.chunk_id is None) and self.budget.corpus_slots > 1:
            # Use a normal charged tool read for unseen content. A failed or
            # nonresponsive read advances independently of semantic completion.
            for pair in sorted(prioritized, key=lambda p: (
                self.recovery_page_cursors.get(p, 0), partitions.index(p),
            )):
                if not any(pair in slot.locations for slot in missing):
                    continue
                first_unread = self.runner.corpus.first_unread_chunk_offset(
                    pair.document_id, pair.section_id, self.direct_ids | seen.keys(),
                )
                if first_unread is None:
                    continue
                offset = max(first_unread, self.recovery_page_cursors.get(pair, 0))
                metadata = self.runner.corpus.section_metadata(pair.document_id, pair.section_id)
                if offset < metadata.chunk_count:
                    size = 2 if self.runner.local_limits.max_response_bytes >= 5500 else 1
                    return RecoveryRead(pair, "missing_information", offset=offset, page_size=size)
        return read

    def _remember_attempt(self, read: RecoveryRead) -> None:
        self.investigated_locations.add(read.pair)
        if read.chunk_id:
            self.attempted_spans.update((read.chunk_id, span) for span in read.spans)
        else:
            self.recovery_page_cursors[read.pair] = max(
                self.recovery_page_cursors.get(read.pair, 0), read.offset + read.page_size,
            )

    def claim_repair_read(self) -> tuple[RecoveryRead, SpanFindingDraft] | None:
        """Locate candidate support for one rejected record. Submission must validate again."""
        ledger = self.runner._ledger
        scan = self.runner.discovery_scan or self.runner.comparison_scan
        for key, draft in tuple(self.claim_repairs.items()):
            pair, _ = key
            del self.claim_repairs[key]
            self.attempted_claim_repairs.add(key)
            local = tuple(item for item in ledger.information if pair in item.locations)
            year = self.runner.corpus.get_filing(pair.document_id).fiscal_year
            original = {item.chunk_id: self.runner.corpus.get_chunk(item.chunk_id) for item in draft.evidence}
            original_offsets = {chunk_id: passage_spans(chunk.text) for chunk_id, chunk in original.items()}
            cited = tuple(FindingEvidence(
                EvidenceRef.from_chunk(original[item.chunk_id]),
                original[item.chunk_id].text[slice(*original_offsets[item.chunk_id][item.span_id])],
                item.span_id,
            ) for item in draft.evidence)
            candidates = next((row.candidates for row in scan.sections if row.pair == pair), ()) if scan else ()
            chunks = tuple(dict.fromkeys((*original, *(item.chunk_id for item in candidates))))
            best = None
            for chunk_id in chunks:
                chunk = self.runner.corpus.get_chunk(chunk_id)
                if (chunk.document_id, chunk.section_id) != (pair.document_id, pair.section_id):
                    continue
                offsets = passage_spans(chunk.text)
                for span, bounds in offsets.items():
                    if any(item.chunk_id == chunk_id and item.span_id == span for item in draft.evidence):
                        continue
                    excerpt = chunk.text[slice(*bounds)]
                    passages = evidence_passages((*cited, FindingEvidence(EvidenceRef.from_chunk(chunk), excerpt, span)))
                    if unsupported_amount(draft.claim, passages) or unsupported_assertion(draft.claim, passages, (year,)):
                        continue
                    context = [(item.span_id, offsets[item.span_id]) for item in draft.evidence
                               if item.chunk_id == chunk_id and
                               min(abs(offsets[item.span_id][0] - bounds[1]),
                                   abs(bounds[0] - offsets[item.span_id][1])) <= 8]
                    ranked = max((item.rank(excerpt, year) for item in local), default=(0, 0, 0, 0))
                    overlap = len(set(tokenize(draft.claim)).intersection(tokenize(excerpt)))
                    priority = (bool(context), ranked, overlap)
                    if (context or overlap) and (best is None or priority > best[0]):
                        spans = tuple(sorted([(span, bounds), *context], key=lambda entry: entry[1]))
                        best = (priority, RecoveryRead(pair, "claim_support", chunk_id,
                                                       tuple(key for key, _ in spans)))
            if best is not None:
                return best[1], draft
        return None

    def record_recovery(self, read: RecoveryRead, step: ToolTrace) -> None:
        self._remember_attempt(read)
        for source, chunk, span in self._capture_locators(step):
            if source == read.pair and (read.reason == "claim_support" or span not in self.direct_spans.get(chunk, ())):
                self.recovery_capture.setdefault(source, set()).add((chunk, span))

    def generic_findings_ready(self) -> bool:
        """Submitted findings cover every assigned document-section pair. Reads do not count."""
        partitions = self.invocation.partitions
        if (self.invocation.depth == 0 or not partitions or self.compact_comparative
                or self.runner.comparison_scan is not None):
            return False
        return set(partitions) <= self.submitted_sources()

    def allow_investigation_tool(self, name: str, arguments: dict, local_slots: int) -> bool:
        """Spend protected slots on a first citable read attempt for each source."""
        if not self.untried_sources:
            return True
        source = None
        if name in {"get_spans", "get_chunk"} and isinstance(arguments.get("chunk_id"), str):
            try:
                chunk = self.runner.corpus.get_chunk(arguments["chunk_id"].strip())
            except KeyError:
                pass
            else:
                source = SectionTarget(chunk.document_id, chunk.section_id)
        elif name == "read_chunks" and isinstance(arguments.get("document_id"), str):
            document_id = arguments["document_id"].strip()
            section_id = arguments.get("section_id")
            if isinstance(section_id, str):
                source = SectionTarget(document_id, section_id.strip())
            elif section_id is None:
                sources = [pair for pair in self.invocation.partitions if pair.document_id == document_id]
                if len(sources) == 1:
                    source = sources[0]
        if source in self.optional_targets:
            source = next((pair for pair in self.untried_sources if pair.document_id == source.document_id), source)
        if source in self.untried_sources and self.budget.corpus_slots:
            self.untried_sources.remove(source)
            return True
        return min(local_slots, self.budget.corpus_slots) > len(self.untried_sources)

    def source_read_notice(self) -> str:
        sources = sorted(self.untried_sources, key=lambda pair: (pair.document_id, pair.section_id))
        return f"Use the remaining investigation read slots to retrieve original chunks or spans from {observation_json(sources)}."

    def can_delegate(self, *, initial_assignment: bool = False) -> bool:
        if self.invocation.depth and len(self.invocation.partitions or ()) <= 1:
            return False
        groups = self.root_groups if self.delegation_first else None
        if initial_assignment:
            groups = self.unassigned_groups
        if initial_assignment and not groups:
            return False
        try:
            self.budget.check_child(self.invocation.depth + 1, min(map(len, groups)) if groups else 1,
                                    initial_assignment=initial_assignment)
        except BudgetExceeded:
            return False
        return True

    def candidate_schema(self) -> dict | None:
        if (self.runner.comparison_scan is None and self.runner.discovery_scan is None
                or self.invocation.partitions is None):
            return None
        return {
            "name": "list_candidates",
            "description": "Page through precomputed lexical candidate IDs and span hints for one authorized section. "
                           "Use get_spans or get_chunk to read exact evidence.",
            "input_schema": CandidatePageRequest.model_json_schema(),
        }

    def list_candidates(self, arguments: dict) -> DispatchResult:
        scan = self.runner.comparison_scan or self.runner.discovery_scan
        cap = self.runner.local_limits.max_response_bytes
        if scan is None or self.invocation.partitions is None:
            return DispatchResult(None, error_observation("unknown_tool", "Candidate pages require a scoped scan.", cap))
        try:
            request = CandidatePageRequest.model_validate(arguments)
        except ValidationError as exc:
            return DispatchResult(None, error_observation("invalid_arguments", validation_message(exc), cap))
        validated = request.model_dump(mode="json")
        pair = SectionTarget(request.document_id, request.section_id)
        try:
            if pair not in self.invocation.partitions:
                raise KeyError(pair)
            if self._candidate_page_key(validated) in self.delivered_candidate_pages:
                return DispatchResult(validated, observation_json({"ok": True, "result": {"already_delivered": True}}))
            page = scan.candidate_page(pair, request.offset, request.limit)
        except KeyError:
            return DispatchResult(validated, error_observation("unknown_id", "No candidate inventory for this section.", cap))
        content = observation_json({"ok": True, "result": page})
        if len(content.encode("utf-8")) > cap:
            content = error_observation("response_too_large", "Try a smaller candidate page at the same offset.", cap)
        return DispatchResult(validated, content)

    @staticmethod
    def _candidate_page_key(arguments: dict) -> tuple[str, str, int, int]:
        return (arguments["document_id"], arguments["section_id"], arguments["offset"], arguments["limit"])

    def tool_schema(self) -> dict:
        return {
            "name": "delegate_research",
            "description": (
                "Investigate a narrower question in a fresh conversation with exact document and section pairs. "
                f"Current depth {self.invocation.depth}, maximum {self.budget.limits.max_depth}. "
                "All delegates share the run budget. Returned findings include original excerpts and coverage."
            ) + (" Use one whole admitted company group." if self.root_groups is not None else ""),
            "input_schema": _Delegate.model_json_schema(),
        }

    def finding_schema(self) -> dict:
        schema = SubmitFindings
        if self.capture_reserved:
            schema = ComparativeCaptureFindings if self.compact_comparative else CaptureFindings
        if self.focused_investigation:
            schema = PlannedCaptureFindings if self.runner._ledger is not None else ScopedCaptureFindings
        return {
            "name": SUBMIT_FINDINGS,
            "description": f"Retain up to {MAX_FINDINGS_PER_SUBMISSION} supported findings per call, "
                           f"up to {MAX_FINDINGS} unique local findings per invocation. "
                           "Supply a claim, analysis status and acknowledged chunk/span IDs. "
                           + ("The host returns these findings directly." if self.runner._ledger is not None else
                              "Use returned sN references in finish_research; citations and source details are derived."),
            "input_schema": schema.model_json_schema(),
        }

    @staticmethod
    def prior_findings_schema() -> dict:
        return {
            "name": READ_PRIOR_FINDINGS,
            "description": "Page through retained findings from earlier runs in the authorized scope. "
                           "Use next_offset to continue. Select returned dN references in finish_research.",
            "input_schema": _PriorFindingPage.model_json_schema(),
        }

    def read_prior_findings(self, arguments: dict, batch_share: int | None) -> tuple[DispatchResult, tuple[tuple[str, str], ...]]:
        cap = self.runner.local_limits.max_response_bytes
        try:
            request = _PriorFindingPage.model_validate(arguments)
        except ValidationError as exc:
            return DispatchResult(None, error_observation("invalid_arguments", validation_message(exc), cap)), ()
        validated = request.model_dump()
        share = cap if batch_share is None else min(cap, batch_share)
        page = tuple(self.prior_findings.values())[request.offset:request.offset + request.limit]
        records = []
        offered = []
        content = None
        for finding in page:
            ref = self.prior_refs.get(finding.finding_id, f"d{self.next_reference}")
            records.append({"ref": ref, **asdict(finding)})
            end = request.offset + len(records)
            candidate = observation_json({"ok": True, "result": {
                "findings": records, "next_offset": end if end < len(self.prior_findings) else None,
            }})
            if len(candidate.encode("utf-8")) > share:
                break
            if finding.finding_id not in self.prior_refs:
                self.prior_refs[finding.finding_id] = ref
                self.next_reference += 1
            offered.append((ref, finding.finding_id))
            content = candidate
        if not page:
            content = observation_json({"ok": True, "result": {"findings": [], "next_offset": None}})
        if content is None:
            return DispatchResult(validated, error_observation("response_too_large", "No prior finding fits this observation.", cap)), ()
        self.reference_synthesis |= bool(offered)
        refs = tuple(dict.fromkeys(item.source for _, fid in offered for item in self.prior_findings[fid].evidence))
        return DispatchResult(validated, content, refs), tuple(offered)

    def _requirement_assessments(self, draft: SpanFindingDraft, finding: Finding):
        ledger = self.runner._ledger
        if ledger is None:
            return ()
        slots = {slot_id(slot): slot for slot in ledger.information}
        accepted = {
            item.requirement_id: item
            for item in draft.requirement_assessments
            if (slot := slots.get(item.requirement_id)) is not None
            and sum(row.requirement_id == item.requirement_id for row in draft.requirement_assessments) == 1
            and slot.in_scope(finding) and item.rationale.strip()
            and (item.entailment != "supports" or slot.grounded_binding((finding,), finding.claim))
        }
        # Reuse the assessment only for a local requirement identical in meaning and scope.
        explicit = {item.requirement_id for item in draft.requirement_assessments}
        for ident, other in slots.items():
            if ident in explicit or not other.in_scope(finding):
                continue
            equivalent = [item for key, item in accepted.items() if slots[key].same_local_observation(other)]
            if equivalent and len({item.entailment for item in equivalent}) == 1:
                accepted[ident] = equivalent[0].model_copy(update={"requirement_id": ident})
        return tuple(accepted.values())

    def _queue_claim_repair(self, source: SectionTarget | None, draft: SpanFindingDraft) -> None:
        if self.runner._ledger is not None and source is not None:
            key = (source, normalized_claim(draft.claim))
            if key not in self.attempted_claim_repairs:
                self.claim_repairs.setdefault(key, draft)

    def submit_findings(
        self, arguments: dict, coverage: CoverageReport, deadline: float, *, batch_share: int | None,
        resolved_sources: dict[int, SectionTarget],
    ) -> tuple[DispatchResult, tuple[str, ...], tuple[FindingValidationIssue, ...]]:
        cap = self.runner.local_limits.max_response_bytes
        drafts = arguments.get("findings")
        minimum = 0 if self.capture_reserved else 1
        fields = {"findings", "sufficiency"} if self.focused_investigation else {"findings"}
        if self.runner._ledger is not None:
            fields.add("empty_reason")
        if (arguments.keys() - fields or not isinstance(drafts, list)
                or not minimum <= len(drafts) <= MAX_FINDINGS_PER_SUBMISSION):
            issue = FindingValidationIssue("findings", "schema", "invalid_submission")
            content = error_observation("invalid_arguments",
                                        f"Supply a findings list with {minimum} to {MAX_FINDINGS_PER_SUBMISSION} items.", cap)
            return DispatchResult(None, content), (), (issue,)

        receipts = []
        accepted = []
        issues = []
        sufficiency = arguments.get("sufficiency")
        empty_reason = None
        if not drafts and self.runner._ledger is not None:
            reason = arguments.get("empty_reason")
            empty_reason = reason if reason in ("nonresponsive", "missing_context", "unresolved", "repeated_evidence") else "unspecified_empty"
        if sufficiency not in (None, "sufficient", "needs_evidence"):
            issues.append(FindingValidationIssue("sufficiency", "schema", "literal_error"))
        for index, raw in enumerate(drafts):
            path = f"findings[{index}]"
            try:
                if self.runner.clock() >= deadline:
                    raise FindingValidationError(path, "limit", "deadline", "Finding validation deadline reached.")
                core = {key: value for key, value in raw.items()
                        if key not in {"requirement_ids", "requirement_assessments"}} if isinstance(raw, dict) else raw
                draft = SpanFindingDraft.model_validate(core)
                metadata = raw.get("requirement_assessments")
                rows, _ = assessment_rows(metadata, RequirementAssessment, self.requirement_aliases)
                draft = draft.model_copy(update={"requirement_assessments": rows})
                staged: dict[FindingKey, Finding] = {}
                try:
                    finding = self._stage_finding(draft, coverage, (), staged, path, index,
                                                  resolved_sources=resolved_sources)
                except FindingValidationError as exc:
                    issue = exc.issue
                    if issue.category != "grounding":
                        raise
                    field = issue.path.rsplit(".", 1)[-1]
                    if field == "claim":
                        evidence = tuple(self._resolve_evidence(item, (), issue.path, "Finding")
                                         for item in draft.evidence)
                        reduced = retain_supported_sentences(draft.claim, evidence_passages(evidence),
                                                             (evidence[0].source.fiscal_year,))
                        if not reduced or reduced == draft.claim:
                            raise
                        self._queue_claim_repair(resolved_sources.get(index), draft)
                        draft = draft.model_copy(update={"claim": reduced, "requirement_assessments": (),
                                                         "analysis_status": "incomplete"})
                    else:
                        draft = draft.model_copy(update={field: None})
                    finding = self._stage_finding(draft, coverage, (), staged, path, index,
                                                  resolved_sources=resolved_sources)
                assessments = self._requirement_assessments(draft, finding)
                if assessments:
                    assessed_ids = {item.requirement_id for item in assessments}
                    retained = tuple(item for item in finding.requirement_assessments
                                     if item.requirement_id not in assessed_ids)
                    finding = replace(finding, requirement_assessments=retained + assessments)
                    key = (finding.claim, frozenset(finding.evidence), finding.analysis_status,
                           finding.uncertainty, finding.conflict)
                    staged[key] = finding
                if self.runner.clock() >= deadline:
                    raise FindingValidationError(path, "limit", "deadline", "Finding validation deadline reached.")
            except ValidationError as exc:
                issue = finding_schema_issues(exc, path)[0]
            except FindingValidationError as exc:
                issue = exc.issue
            else:
                ref = f"s{finding.finding_id.rsplit('-', 1)[-1]}"
                self.retained_findings.update(staged)
                self.submitted_findings[ref] = finding
                accepted.append(ref)
                receipts.append({"index": index, "status": "accepted" if staged else "duplicate", "ref": ref})
                continue
            issues.append(issue)
            from evidenceroute.research.rlm.diagnostics import trace_event
            trace_event("rejected_claim", {
                "path": issue.path, "code": issue.code,
                "claim": draft.claim if isinstance(raw, dict) and "draft" in locals() else raw.get("claim") if isinstance(raw, dict) else None,
            })
            receipt = {"index": index, "status": "rejected", "code": issue.code, "path": issue.path}
            if issue.code == "cross_year_claim":
                receipt["repair"] = "Describe only what the cited filing reports. Compare years in synthesis."
            if issue.code == "unsupported_amount":
                receipt["repair"] = "Select the span that states the quantity and its unit, or remove the quantity."
            if issue.path == f"{path}.claim" and issue.code in {"unsupported_amount", "unsupported_assertion"}:
                self._queue_claim_repair(resolved_sources.get(index), draft)
            receipts.append(receipt)

        if self.focused_investigation:
            self.capture_sufficiency = (
                "needs_evidence" if sufficiency == "needs_evidence"
                else "sufficient" if sufficiency == "sufficient" and accepted and not issues else None
            )
            self.capture_assessment = (
                "assessment_needs_evidence" if sufficiency == "needs_evidence"
                else "assessment_missing" if sufficiency is None
                else "assessment_invalid" if sufficiency != "sufficient"
                else "assessment_unconfirmed"
            )
        share = min(cap, batch_share) if batch_share is not None else cap
        for count in range(len(receipts), -1, -1):
            content = observation_json({"ok": True, "result": {
                "findings": receipts[:count], "omitted": len(receipts) - count,
                **({"empty_reason": empty_reason} if empty_reason else {}),
            }})
            if len(content.encode("utf-8")) <= share:
                self.reference_synthesis |= any("ref" in receipt for receipt in receipts[:count])
                return DispatchResult({}, content), tuple(dict.fromkeys(accepted)), tuple(issues)
        content = error_observation("finding_receipt_deferred", "Findings are retained in the invocation.", cap)
        return DispatchResult({}, content), tuple(dict.fromkeys(accepted)), tuple(issues)

    def delegate(
        self, arguments: dict, deadline: float, *, initial_assignment: bool = False, batch_share: int | None = None,
        host_assignment: bool = False,
    ) -> tuple[DispatchResult, DelegationTrace]:
        cap = self.runner.local_limits.max_response_bytes
        validated = None
        invocation = None

        def reject(code: str, message: str, *, status: Literal["rejected", "failed"] = "rejected"):
            return (DispatchResult(validated, error_observation(code, message, cap)),
                    DelegationTrace(status, code, invocation=invocation, initial_assignment=initial_assignment))

        try:
            request = _Delegate.model_validate(arguments)
        except ValidationError as exc:
            return reject("invalid_arguments", validation_message(exc))
        validated = request.model_dump(mode="json")
        pairs = tuple(SectionTarget(p.document_id, p.section_id) for p in request.partitions)
        group = frozenset(pairs)
        parent_pairs = self.invocation.partitions
        depth = self.invocation.depth + 1
        try:
            if not initial_assignment:
                self.budget.check_child(depth, len(pairs))
            if parent_pairs is not None and not group.issubset(parent_pairs):
                return reject("scope_violation", "Delegate only authorized document and section pairs.")
            if self.root_groups is not None and group not in self.root_groups:
                return reject("group_violation", "Delegate one whole admitted company group at a time.")
            if initial_assignment and group not in self.unassigned_groups:
                return reject("duplicate_initial_assignment", "Choose a whole company group without an initial attempt.")
            if self.invocation.depth > 0 and group == frozenset(parent_pairs or ()):
                return reject("scope_violation", "A descendant must delegate a strict subset.")
            self.runner._validate_partitions(pairs)
            if self.runner.clock() >= deadline:
                raise BudgetExceeded("deadline")
            number = self.budget.reserve_child(depth, len(pairs), initial_assignment=initial_assignment,
                                               optional_partitions=len(self.optional_targets.intersection(pairs)))
        except BudgetExceeded as exc:
            return reject(str(exc), "Shared budget does not permit this delegation.")
        except (KeyError, ValueError):
            return reject("invalid_partitions", "Use unique canonical document and section pairs.")

        if initial_assignment:
            self.unassigned_groups.remove(group)
        namespace, separator, _ = self.invocation.invocation_id.rpartition(".")
        invocation = Invocation(self.invocation.run_id, f"{namespace}{separator}child-{number}", self.invocation.invocation_id,
                                depth, request.question, request.goal, pairs)
        try:
            child = self.runner._invoke(invocation, self.budget, self.clients, deadline)
        except RerankerError:
            raise
        except Exception:
            return reject("child_execution_error", "Child invocation could not run.", status="failed")
        successful = child.stop_reason == "finished"
        findings = child.transferable_findings
        complete = (
            successful and bool(findings) and child.analysis_status == "analyzed"
            and all(p.status == "complete" for p in child.partition_coverage)
            and all(finding.analysis_status == "analyzed" for finding in findings)
        )
        status = ("finished" if complete else "incomplete") if successful else "failed"
        if host_assignment:
            # This edge terminates at the Python coordinator. The final model
            # acknowledges its own bounded packet separately.
            ids = tuple(finding.finding_id for finding in findings)
            edge = DelegationTrace(status, None if successful else "child_not_finished", invocation, child,
                                   delivered_finding_ids=ids, offered_finding_ids=ids, initial_assignment=True)
            return DispatchResult(validated, observation_json({"ok": True, "result": {}})), edge
        references = {}
        finding_records = {}
        for finding in findings:
            ref = f"d{self.next_reference}"
            self.next_reference += 1
            references[finding.finding_id] = ref
            if self.compact_comparative:
                source = finding.evidence[0].source
                record = {"ref": ref, "ticker": source.ticker, "year": source.fiscal_year,
                          "claim": finding.claim, "analysis_status": finding.analysis_status,
                          "coverage_status": finding.coverage_status,
                          "evidence": [{"chunk_id": item.source.chunk_id, "span_id": item.span_id, "quote": item.quote}
                                       for item in finding.evidence]}
                record.update({key: value for key, value in (
                    ("uncertainty", finding.uncertainty), ("conflict", finding.conflict)) if value is not None})
                finding_records[finding.finding_id] = record
            elif self.runner.comparison_scan is None:
                source = finding.evidence[0].source
                record = {
                    "ref": ref, "ticker": source.ticker, "filing_year": source.fiscal_year,
                    "section_id": source.section_id, "claim": finding.claim,
                    "analysis_status": finding.analysis_status,
                    "evidence": [{"chunk_id": item.source.chunk_id, "span_id": item.span_id, "quote": item.quote}
                                 for item in finding.evidence],
                }
                record.update({key: value for key, value in (
                    ("uncertainty", finding.uncertainty), ("conflict", finding.conflict)) if value is not None})
                finding_records[finding.finding_id] = record
            else:
                finding_records[finding.finding_id] = {"ref": ref, **asdict(finding)}
        body = {
            "ok": successful or bool(findings), "result": {
                "child_invocation_id": invocation.invocation_id, "status": status,
                "stop_reason": child.stop_reason, "budget_stop": child.budget_stop,
                "analysis_status": child.analysis_status, "coverage": child.partition_coverage,
                "findings": tuple(finding_records.values()),
            },
        }
        if self.runner.comparison_scan is not None and successful:
            body["result"]["comparisons"] = (
                [self._comparison_summary(item, references) for item in child.comparisons]
                if self.compact_comparative else child.comparisons
            )
        if not body["ok"]:
            body["error"] = {"code": "child_not_finished", "message": "Inspect the child stop reason and coverage."}
        content = observation_json(body)
        delegation = DelegationTrace(status, error=None if successful else "child_not_finished",
                                     invocation=invocation, child=child, initial_assignment=initial_assignment)
        delegation.full_observation_bytes = len(content.encode("utf-8"))
        if body["ok"] and (self.runner.comparison_scan is not None or self.runner.discovery_scan is not None
                           or not successful or child.selected_inherited_findings
                           or any(op.accepted_finding_refs for step in child.steps for op in step.operations)):
            share = min(cap, batch_share) if batch_share is not None else cap
            if delegation.full_observation_bytes > share:
                content, findings, indices = self._compact_child_result(body["result"], child, share, finding_records)
                delegation.offered_comparison_indices = indices
                if content is None:
                    if successful:
                        delegation.status = "oversized"
                    delegation.error = "child_result_deferred"
                    content = error_observation("child_result_deferred", "Validated findings are retained in the report.", cap)
            else:
                delegation.offered_comparison_indices = tuple(range(len(child.comparisons)))
        if len(content.encode("utf-8")) > cap:
            if successful:
                delegation.status = "oversized"
            delegation.error = "response_too_large"
            content = error_observation(
                "response_too_large", "Child findings exceeded the cap. Try a smaller delegated task.",
                cap, max_response_bytes=cap, response_bytes=len(content.encode("utf-8")),
            )
            return DispatchResult(validated, content), delegation
        delegation.offered_finding_ids = tuple(finding.finding_id for finding in findings)
        delegation.finding_references = tuple((references[fid], fid) for fid in delegation.offered_finding_ids)
        self.reference_synthesis |= bool(delegation.finding_references)
        refs = tuple(dict.fromkeys(item.source for finding in findings for item in finding.evidence))
        return DispatchResult(validated, content, refs), delegation

    @staticmethod
    def _comparison_summary(comparison: Comparison, references: dict[str, str]) -> dict:
        return {"risk": comparison.risk, "outcome": comparison.outcome, "relationship": comparison.relationship,
                "refs": [references[key] for key in comparison.finding_ids], "evidence_years": comparison.evidence_years}

    def _compact_child_result(
        self, result: dict, child: ExecutionTrace, cap: int, finding_records: dict[str, dict],
    ) -> tuple[str | None, tuple[Finding, ...], tuple[int, ...]]:
        """Keep whole validated findings and send a bounded summary when the full result cannot fit."""
        findings: list[Finding] = []
        indices: list[int] = []
        summaries: list[dict] = []
        record = {key: result[key] for key in ("child_invocation_id", "status", "analysis_status", "stop_reason", "budget_stop")}
        retained = child.transferable_findings
        ordered = retained if self.runner.comparison_scan is not None else self._rank_child_findings(retained)

        def encode() -> str:
            return observation_json({"ok": True, "result": {**record,
                "findings": [finding_records[finding.finding_id] for finding in findings], "comparisons": summaries,
                "omitted_findings": len(retained) - len(findings),
                "omitted_comparisons": len(child.comparisons) - len(summaries)}})

        content = encode()
        if len(content.encode("utf-8")) > cap:
            return None, (), ()
        if self.compact_comparative:
            by_id = {finding.finding_id: finding for finding in retained}
            years = self.runner.comparison_scan.years
            groups = [tuple(by_id[fid] for fid in item.finding_ids) for item in child.comparisons
                      if item.both_years_contributed and set(item.finding_ids).issubset(by_id)]
            groups += ranked_cross_year_pairs(retained, years, embedder=passage_embedder(self.runner.corpus))
            # Even without shared lexical words, represent both years when a pair fits.
            groups += [(left, right) for left in retained for right in retained
                       if (left.evidence[0].source.fiscal_year, right.evidence[0].source.fiscal_year) == years]
            for group in groups:
                findings[:] = group
                candidate = encode()
                if len(candidate.encode("utf-8")) <= cap:
                    content = candidate
                    break
            else:
                findings.clear()
        for finding in ordered:
            if finding in findings:
                continue
            findings.append(finding)
            candidate = encode()
            if len(candidate.encode("utf-8")) > cap:
                findings.pop()
            else:
                content = candidate
        offered = {finding.finding_id for finding in findings}
        for index, comparison in enumerate(child.comparisons):
            if not offered.issuperset(comparison.finding_ids):
                continue
            if self.compact_comparative:
                summaries.append(self._comparison_summary(
                    comparison, {key: record["ref"] for key, record in finding_records.items()},
                ))
            else:
                summaries.append({"risk": comparison.risk, "outcome": comparison.outcome,
                                  "finding_ids": comparison.finding_ids, "evidence_years": comparison.evidence_years})
            candidate = encode()
            if len(candidate.encode("utf-8")) > cap:
                summaries.pop()
            else:
                indices.append(index)
                content = candidate
        return content, tuple(findings), tuple(indices)

    def _rank_child_findings(self, findings: tuple[Finding, ...]) -> tuple[Finding, ...]:
        question = self.invocation.question.split("\nObjective:", 1)[0]
        phrases = self.runner.discovery_scan.terms if self.runner.discovery_scan else ()
        focus = QuestionFocus.from_question(question, phrases) if self.runner._evidence_plan else None

        def rank(finding: Finding) -> tuple:
            source = finding.evidence[0].source
            terms = set(_section_query_terms(question, source.section_id, "", (source.ticker, finding.company_name)))
            claim = set(tokenize(finding.claim))
            passages = [" " + " ".join(tokenize(item.quote, remove_stopwords=False)) + " " for item in finding.evidence]
            query_hits = max(len(terms.intersection(passage.split())) for passage in passages)
            phrase_hits = [len(phrase.split()) for phrase in phrases
                           if any(f" {phrase} " in passage for passage in passages)]
            relationship = max((focus.rank(item.quote) for item in finding.evidence), default=(0, 0, 0)) if focus else ()
            return (relationship, query_hits, len(terms & claim), max(phrase_hits, default=0), len(phrase_hits),
                    finding.analysis_status == "analyzed")

        # Offer the strongest finding for each required source before its
        # supporting detail. Inferred alternate sections share a filing slot.
        ranked = sorted(findings, key=rank, reverse=True)
        covered = set()
        primary, detail = [], []
        for finding in ranked:
            source = finding.evidence[0].source
            operands = {operand for operand in self.invocation.required_operands
                        if (operand.ticker, operand.filing_year) == (source.ticker, source.fiscal_year)
                        and operand.section_id in (None, source.section_id)
                        and (not operand.period_text or any(text_has_period(operand.period_text, item.quote)
                                                           for item in finding.evidence))}
            keys = operands or {SectionTarget(source.document_id, source.section_id)}
            (primary if keys - covered else detail).append(finding)
            covered.update(keys)
        if self.runner._evidence_plan and self.runner._evidence_plan.additional_locations is not None:
            def location(finding: Finding) -> SectionTarget:
                source = finding.evidence[0].source
                return SectionTarget(source.document_id, source.section_id)

            represented = {location(finding) for finding in primary}
            seen_cues: dict[str, set[str]] = {}
            for finding in primary:
                document = location(finding).document_id
                terms = tuple(term for pair, cues in self.scope_focus.items() if pair.document_id == document for term in cues)
                seen_cues.setdefault(document, set()).update(
                    term for item in finding.evidence for term in _matches(item.quote, terms)
                )
            novel, remaining = [], []
            for finding in detail:
                pair = location(finding)
                terms = self.scope_focus.get(pair, ())
                seen = seen_cues.setdefault(pair.document_id, set())
                new = set().union(*(_matches(item.quote, terms) for item in finding.evidence)) - seen
                if new:
                    novel.append(finding)
                    seen.update(new)
                    represented.add(pair)
                else:
                    remaining.append(finding)
            complementary, redundant = [], []
            for finding in remaining:
                pair = location(finding)
                (redundant if pair in represented else complementary).append(finding)
                represented.add(pair)
            return (*primary, *novel, *complementary, *redundant)
        return (*primary, *detail)

    def record_delivery(self, step: ToolTrace) -> None:
        if not (step.observation or {}).get("ok"):
            return
        if step.delegation is None:
            if step.tool_name in {"get_spans", "get_chunk", "read_chunks"}:
                self.investigated_locations.update(SectionTarget(ref.document_id, ref.section_id)
                                                   for ref in step.evidence)
            if step.tool_name == READ_PRIOR_FINDINGS:
                step.acknowledged_prior_finding_ids = tuple(fid for _, fid in step.prior_finding_references)
                self._acknowledge_findings(step.prior_finding_references, self.prior_findings)
                return
            if step.tool_name == SUBMIT_FINDINGS:
                step.acknowledged_finding_refs = step.offered_finding_refs
                self.acknowledged_references.update((ref, self.submitted_findings[ref])
                                                    for ref in step.acknowledged_finding_refs)
                return
            if step.tool_name == "search_chunks" and self.compact_generic_reads:
                self.delivered_search_pages.add(search_page_key(step.validated_arguments))
            if step.tool_name == "list_candidates" and self.focused_investigation:
                self.delivered_candidate_pages.add(self._candidate_page_key(step.validated_arguments))
            if step.tool_name != "get_spans":
                self.direct_ids.update(ref.chunk_id for ref in step.evidence)
            for chunk_id, spans in (step.observation or {}).get("span_ids", {}).items():
                self.direct_spans.setdefault(chunk_id, set()).update(spans)
                if (self.compact_comparative or self.compact_generic_reads) and spans:
                    chunk = self.runner.corpus.get_chunk(chunk_id)
                    offsets = passage_spans(chunk.text)
                    for span in spans:
                        key = (chunk.document_id, chunk.section_id, chunk.text[slice(*offsets[span])])
                        self.delivered_span_text.setdefault(key, (chunk_id, span))
            if self.capture_reserved:
                for source, chunk_id, span in self._capture_locators(step):
                    if source in self.optional_targets:
                        self.untried_sources = {pair for pair in self.untried_sources if pair.document_id != source.document_id}
                    else:
                        self.untried_sources.discard(source)
                    self.capture_spans.setdefault(source, set()).add((chunk_id, span))
        elif step.delegation.child is not None:
            offered = set(step.delegation.offered_finding_ids)
            findings = [finding for finding in step.delegation.child.transferable_findings if finding.finding_id in offered]
            records = {finding.finding_id: finding for finding in findings}
            step.delegation.delivered_finding_ids = tuple(finding.finding_id for finding in findings)
            self._acknowledge_findings(step.delegation.finding_references, records)

    def _acknowledge_findings(self, references: tuple[tuple[str, str], ...], records: dict[str, Finding]) -> None:
        self.delivered_findings.update((fid, records[fid]) for _, fid in references)
        self.acknowledged_references.update((ref, records[fid]) for ref, fid in references)

    def finish(self, action: _FinishAction, coverage: CoverageReport) -> None:
        scan = self.runner.comparison_scan
        if action.comparisons and scan is None:
            raise FindingValidationError("comparisons", "mode", "comparative_required", "Comparisons require comparative mode.")
        used = tuple(dict.fromkeys(action.used_finding_ids))
        for index, finding_id in enumerate(action.used_finding_ids):
            if finding_id not in self.delivered_findings:
                raise FindingValidationError(f"used_finding_ids[{index}]", "provenance", "unacknowledged_finding",
                                             "Use only delivered finding IDs.")
        used_evidence = tuple(item for finding_id in used for item in self.delivered_findings[finding_id].evidence)
        selected_ids = {item.source.chunk_id for item in used_evidence}
        cited = set(action.cited_chunk_ids)
        for index, chunk_id in enumerate(action.cited_chunk_ids):
            if chunk_id not in self.direct_ids and chunk_id not in self.direct_spans and chunk_id not in selected_ids:
                raise FindingValidationError(f"cited_chunk_ids[{index}]", "provenance", "undeclared_finding",
                                             "Declare the delivered finding IDs used by delegated citations.")

        staged: dict[FindingKey, Finding] = {}
        findings = [
            self._stage_finding(draft, coverage, used_evidence, staged, f"findings[{index}]", index)
            for index, draft in enumerate(action.findings)
        ]
        referenced = cited | {item.source.chunk_id for finding in findings for item in finding.evidence}
        for index, finding_id in enumerate(action.used_finding_ids):
            if not any(item.source.chunk_id in referenced for item in self.delivered_findings[finding_id].evidence):
                raise FindingValidationError(f"used_finding_ids[{index}]", "provenance", "unused_finding",
                                             "Each used finding must contribute a chunk to the answer or a new finding.")
        comparisons = []
        if scan is not None:
            for index, draft in enumerate(action.comparisons):
                try:
                    comparisons.append(resolve_comparison(draft, findings, scan.years))
                except ValueError as exc:
                    raise FindingValidationError(f"comparisons[{index}]", "comparison", "invalid_comparison", str(exc)) from exc
        self.retained_findings.update(staged)
        self.comparisons = tuple(comparisons)
        self.selected_local_finding_ids = tuple(dict.fromkeys(finding.finding_id for finding in findings))
        self.used_finding_ids = used
        self.analysis_status = (action.analysis_status or "incomplete") if referenced and not self.unassigned_groups else "incomplete"

    def finish_references(self, action: _ReferenceSynthesis, coverage: CoverageReport, *,
                          proposals: object, issues=None) -> tuple[str, ...]:
        scan = self.runner.comparison_scan
        if action.comparisons and scan is None:
            raise FindingValidationError("synthesis.comparisons", "mode", "comparative_required",
                                         "Comparisons require comparative mode.")
        staged: dict[FindingKey, Finding] = {}
        new = [
            self._stage_finding(draft, coverage, (), staged, f"synthesis.new_findings[{index}]", index)
            for index, draft in enumerate(action.new_findings)
        ]
        available = {**self.acknowledged_references, **{f"n{i}": f for i, f in enumerate(new, 1)}}
        selected = {finding.finding_id for finding in new}
        for index, ref in enumerate(action.cite_refs):
            self._check_reference(ref, available, f"synthesis.cite_refs[{index}]")
            selected.add(available[ref].finding_id)
        comparisons = []
        if scan is not None:
            for index, draft in enumerate(action.comparisons):
                path = f"synthesis.comparisons[{index}]"
                try:
                    if issues is not None:
                        draft = self._compact_comparison(draft, path, available, issues)
                        if draft is None:
                            continue
                    for position, assessment in enumerate(draft.assessments):
                        self._check_reference(assessment.ref, available, f"{path}.assessments[{position}].ref")
                        if assessment.context_ref is not None:
                            self._check_reference(assessment.context_ref, available, f"{path}.assessments[{position}].context_ref")
                    comparisons.append(resolve_reference_comparison(draft, available, scan.years))
                except (ValueError, FindingValidationError) as exc:
                    issue = FindingValidationError(path, "comparison", "invalid_comparison", str(exc))
                    if issues is None:
                        if isinstance(exc, FindingValidationError):
                            raise
                        raise issue from exc
                    issues.append(exc.issue if isinstance(exc, FindingValidationError) else issue.issue)
        conclusions, rejections = resolve_conclusions(
            proposals, self.acknowledged_references, self.invocation.required_operands, self.invocation.partitions,
            [f for f in available.values() if f.finding_id in selected], coverage,
        )
        self.conclusion_rejections = rejections
        selected.update(b.finding_id for record in conclusions for b in record.bindings)
        selected.update(fid for item in comparisons for fid in item.finding_ids)
        inherited = tuple(dict.fromkeys(finding for ref, finding in self.acknowledged_references.items()
                                        if ref.startswith("d") and finding.finding_id in selected))
        local = tuple(finding for finding in (*self.retained_findings.values(), *staged.values())
                      if finding.finding_id in selected)
        sources = [item.source for finding in (*local, *inherited) for item in finding.evidence]
        if any((scan is not None and source.fiscal_year not in scan.years)
               or (self.invocation.partitions is not None
                   and SectionTarget(source.document_id, source.section_id) not in self.invocation.partitions)
               for source in sources):
            raise FindingValidationError("synthesis", "scope", "outside_scope",
                                         "Selected findings must use authorized partitions and requested fiscal years.")
        citations = tuple(sorted({source.chunk_id for source in sources}))
        if len(citations) > 50 or len(inherited) > 32:
            raise FindingValidationError("synthesis", "limit", "synthesis_limit",
                                         "Select fewer findings to stay within citation and inherited finding limits.")
        if not set(citations).issubset(ref.chunk_id for ref in coverage.visible_chunks):
            raise FindingValidationError("synthesis", "provenance", "unacknowledged_evidence",
                                         "Citations require acknowledged evidence.")
        self.conclusions = conclusions
        self.withheld_conclusions = bool(rejections)
        self.retained_findings.update(staged)
        self.comparisons = tuple(comparisons)
        self.selected_local_finding_ids = tuple(item.finding_id for item in local)
        self.selected_inherited_findings = inherited
        self.used_finding_ids = tuple(item.finding_id for item in inherited)
        self.analysis_status = (action.analysis_status or "incomplete") if (
            citations and not self.unassigned_groups and not issues
        ) else "incomplete"
        return citations

    @staticmethod
    def _without_ai_context(assessment: CompactAssessment) -> CompactAssessment:
        category = assessment.risk_category
        if category == "ai_infrastructure_dependency":
            category = "general_infrastructure"
        elif category == "ai_enabled_threat":
            category = "uncertain"
        return assessment.model_copy(update={"ai_specificity": None, "context_ref": None, "risk_category": category})

    @staticmethod
    def _compact_comparison(raw, path, available, issues) -> CompactComparisonDraft | None:
        if not isinstance(raw, dict) or not isinstance(raw.get("assessments"), list) or not 1 <= len(raw["assessments"]) <= 8:
            issues.append(FindingValidationIssue(path, "schema", "invalid_assessments"))
            return None
        accepted = []
        used = set()
        for index, item in enumerate(raw["assessments"]):
            field = f"{path}.assessments[{index}]"
            try:
                try:
                    assessment = CompactAssessment.model_validate(item)
                except ValidationError as exc:
                    if not isinstance(item, dict) or any(error["loc"] not in {("context_ref",), ("ai_specificity",)}
                                                         for error in exc.errors()):
                        raise
                    assessment = RecursiveSession._without_ai_context(CompactAssessment.model_validate({
                        **item, "ai_specificity": None, "context_ref": None,
                    }))
                    issues.append(FindingValidationIssue(field, "comparison", "invalid_ai_context"))
                if assessment.ref not in available:
                    issues.append(FindingValidationIssue(field, "provenance", "unacknowledged_finding_reference"))
                    continue
                fid = available[assessment.ref].finding_id
                if fid in used:
                    issues.append(FindingValidationIssue(field, "comparison", "duplicate_finding_reference"))
                    continue
                if assessment.context_ref:
                    context = available.get(assessment.context_ref)
                    source = available[assessment.ref].evidence[0].source
                    if (assessment.ai_specificity != "contextual" or context is None
                            or not _has_ai_context(context, source.ticker, source.fiscal_year)):
                        issues.append(FindingValidationIssue(field, "comparison", "invalid_ai_context"))
                        assessment = RecursiveSession._without_ai_context(assessment)
                used.add(fid)
                accepted.append(assessment)
            except ValidationError as exc:
                issues.extend(finding_schema_issues(exc, field))
        if not accepted:
            return None
        try:
            return CompactComparisonDraft.model_validate({**raw, "assessments": accepted})
        except ValidationError as exc:
            issues.extend(finding_schema_issues(exc, path))
            return None

    @staticmethod
    def _check_reference(ref: str, available: dict[str, Finding], path: str) -> None:
        if ref not in available:
            raise FindingValidationError(path, "provenance", "unacknowledged_finding_reference",
                                         f"Unknown or unacknowledged finding reference: {ref}.")

    def _stage_finding(
        self, draft: FindingDraft, coverage: CoverageReport, used_evidence: tuple[FindingEvidence, ...],
        staged: dict[FindingKey, Finding], path: str, index: int,
        *, resolved_sources: dict[int, SectionTarget] | None = None,
    ) -> Finding:
        evidence = []
        for position, item in enumerate(draft.evidence):
            field = f"{path}.evidence[{position}]"
            location = f"Finding {index + 1}, evidence {position + 1}"
            resolved = self._resolve_evidence(item, used_evidence, field, location)
            source = resolved.source
            if evidence and (source.document_id, source.section_id) != (
                evidence[0].source.document_id, evidence[0].source.section_id,
            ):
                raise FindingValidationError(field, "scope", "mixed_finding_scope",
                                             "Each finding must cite evidence from one document and section.")
            evidence.append(resolved)
        source = evidence[0].source
        target = SectionTarget(source.document_id, source.section_id)
        if resolved_sources is not None:
            resolved_sources[index] = target
        passages = evidence_passages(evidence)
        if self.runner._ledger is not None and unsupported_amount(draft.claim, passages):
            raise FindingValidationError(f"{path}.claim", "grounding", "unsupported_amount",
                                         "Cite the exact span stating the amount, or remove the amount.")
        for field in ("claim", "uncertainty", "conflict"):
            value = getattr(draft, field)
            if value and unsupported_assertion(value, passages, (source.fiscal_year,)):
                raise FindingValidationError(
                    f"{path}.{field}", "grounding", "unsupported_assertion",
                    "Use a passage-supported claim or describe a gap in the reviewed excerpts. "
                    "A search miss cannot establish filing-wide absence, novelty, or a change in reporting practice.",
                )
        if self.compact_comparative and self.runner._ledger is None:
            other_years = set(self.runner.comparison_scan.years) - {source.fiscal_year}
            if _CROSS_YEAR_CLAIM.search(draft.claim) or any(
                re.search(rf"(?i)\b(?:FY[ -]?)?{year}\b", draft.claim) for year in other_years
            ):
                raise FindingValidationError(f"{path}.claim", "scope", "cross_year_claim",
                                             "Keep the claim in its source year. Compare year-specific references in finish.")
        key = (draft.claim, frozenset(evidence), draft.analysis_status, draft.uncertainty, draft.conflict)
        existing = self.retained_findings.get(key) or staged.get(key)
        if existing is not None:
            return existing
        count = len(self.retained_findings) + len(staged)
        finding = Finding(
            finding_id=f"{self.invocation.invocation_id}:finding-{count + 1}",
            company_name=self.runner.corpus.get_filing(source.document_id).company_name,
            claim=draft.claim, evidence=tuple(dict.fromkeys(evidence)),
            analysis_status=draft.analysis_status, coverage_status=partition_status(coverage, target),
            uncertainty=draft.uncertainty, conflict=draft.conflict,
        )
        if self.runner._ledger is not None:
            if any(slot.misattributes_segment_amount(draft.claim, (finding,))
                   for slot in self.runner._ledger.information):
                raise FindingValidationError(f"{path}.claim", "grounding", "unsupported_measurement_scope",
                                             "Cite the requested segment's amount rather than a company-wide amount.")
            signature = finding_signature(finding)
            for previous in (*self.retained_findings.values(), *staged.values()):
                if finding_signature(previous) != signature or getattr(draft, "requirement_assessments", ()):
                    continue
                if (previous.analysis_status == "analyzed" or finding.analysis_status != "analyzed") and (
                    set(item.quote for item in finding.evidence) <= set(item.quote for item in previous.evidence)
                ):
                    return previous
        if count >= MAX_FINDINGS:
            raise FindingValidationError(path, "limit", "finding_limit", f"At most {MAX_FINDINGS} local findings can be retained.")
        staged[key] = finding
        return finding

    def _resolve_evidence(
        self, item: EvidenceDraft | SpanEvidenceDraft, used_evidence: tuple[FindingEvidence, ...],
        field: str, location: str,
    ) -> FindingEvidence:
        if isinstance(item, SpanEvidenceDraft):
            if item.span_id in self.direct_spans.get(item.chunk_id, ()):
                chunk = self.runner.corpus.get_chunk(item.chunk_id)
                start, end = passage_spans(chunk.text)[item.span_id]
                return FindingEvidence(EvidenceRef.from_chunk(chunk), chunk.text[start:end], item.span_id)
            for observed in used_evidence:
                if observed.source.chunk_id == item.chunk_id and observed.span_id == item.span_id:
                    return observed
            raise FindingValidationError(f"{field}.span_id", "provenance", "unacknowledged_span",
                                         f"{location}: select a span from an acknowledged chunk or a declared delivered finding.")
        if item.chunk_id not in self.direct_ids:
            excerpts = [observed for observed in used_evidence if item.chunk_id == observed.source.chunk_id]
            if not excerpts:
                raise FindingValidationError(f"{field}.chunk_id", "provenance", "unacknowledged_chunk",
                                             f"{location}: use an observed chunk or a declared delivered excerpt, or omit it.")
            if not any(item.quote in observed.quote for observed in excerpts):
                raise FindingValidationError(f"{field}.quote", "provenance", "quote_outside_excerpt",
                                             f"{location} (chunk {item.chunk_id}): copy a contiguous quote exactly from "
                                             "the delivered excerpt or omit it.")
        chunk = self.runner.corpus.get_chunk(item.chunk_id)
        if item.quote not in chunk.text:
            raise FindingValidationError(f"{field}.quote", "provenance", "quote_mismatch",
                                         f"{location} (chunk {item.chunk_id}): copy a contiguous quote exactly from "
                                         "the delivered chunk text, including punctuation and spacing, or omit it.")
        return FindingEvidence(EvidenceRef.from_chunk(chunk), item.quote)

    def render_answer(self, draft: str) -> str:
        if self.runner.comparison_scan is not None:
            return render_comparisons(self.comparisons)
        if draft and not self.invocation.required_operands:
            return draft
        local = (finding for finding in self.retained_findings.values()
                 if finding.finding_id in self.selected_local_finding_ids)
        known = {f.finding_id: f for f in local}
        known.update((fid, self.delivered_findings[fid]) for fid in self.used_finding_ids)
        lines = [render_conclusion(c, known) for c in self.conclusions]
        if self.withheld_conclusions or (self.invocation.required_operands and not self.conclusions):
            lines.append("Insufficient bound evidence for the requested conclusion.")
        if known:
            lines.append(render_findings(known.values()))
        return "\n".join(lines) or "No findings were selected. Research remains incomplete."

    def trace_fields(self, coverage: CoverageReport) -> dict:
        partitions = tuple(PartitionCoverage(pair, partition_status(coverage, pair))
                           for pair in self.invocation.partitions or ())
        if self.invocation.partitions is None:
            coverage_status = "unknown"
        elif all(pair.status == "complete" for pair in partitions):
            coverage_status = "complete"
        elif any(pair.status != "missing" for pair in partitions):
            coverage_status = "partial"
        else:
            coverage_status = "missing"
        return {
            "invocation": self.invocation,
            "shared_limits": self.budget.limits.model_dump(mode="json"),
            "shared_budget": self.budget.snapshot(),
            "findings": tuple(self.retained_findings.values()),
            "comparisons": self.comparisons,
            "conclusions": self.conclusions,
            "withheld_conclusions": self.withheld_conclusions,
            "used_finding_ids": self.used_finding_ids,
            "selected_inherited_findings": self.selected_inherited_findings,
            "selected_local_finding_ids": self.selected_local_finding_ids,
            "analysis_status": self.analysis_status,
            "partition_coverage": partitions,
            "coverage_status": coverage_status,
        }
