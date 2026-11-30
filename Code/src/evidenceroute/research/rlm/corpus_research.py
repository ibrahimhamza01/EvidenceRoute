"""Schedule independent bounded trees and consolidate their grounded results locally."""

from __future__ import annotations

from collections.abc import Iterator
from copy import copy
from dataclasses import asdict, dataclass, replace
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

from evidenceroute.research.rlm.adaptive_scope import ScopeProbe, adapt_inferred_scope
from evidenceroute.research.rlm.budget import BudgetUsage, SharedBudget, SharedLimits
from evidenceroute.research.rlm.comparison import Comparison, render_comparative_scope, render_comparisons
from evidenceroute.research.rlm.discovery import CorpusScan, DiscoverySpec, discover_research_plan, scan_research_plan
from evidenceroute.research.rlm.diagnostics import trace_run, trace_run_id
from evidenceroute.research.rlm.controller import ExecutionTrace
from evidenceroute.research.rlm.coverage import SectionTarget
from evidenceroute.research.rlm.coordination import SynthesisRecord, aggregation_jobs, collect, synthesize, synthesis_groups
from evidenceroute.research.rlm.obligations import (
    INFORMATION_VERSION, ObligationLedger, ObligationProgress, compile_information, compile_obligations,
    omitted_dependencies, prioritize_locations, required_for_answer,
)
from evidenceroute.research.rlm.findings import Finding, FindingEvidence
from evidenceroute.research.rlm.planned_research import (
    GroupOutcome, admit_company_groups, execute_research_plan, summarize_plan,
)
from evidenceroute.research.rlm.planning import CompanyPartition, ResearchPlan, normalize_plan
from evidenceroute.research.rlm.synthesis import AnswerDisposition
from evidenceroute.research.rlm.publication import (
    PublicationState, PublishedConclusion, publish_coordinated, publish_research_findings, research_response,
)
from evidenceroute.research.rlm.recursive import RecursiveResearch
from evidenceroute.research.rlm.research_coverage import ResearchCoverage, aggregate_research_trees
from evidenceroute.research.rlm.tools import EvidenceRef
from evidenceroute.retrieval.rerank import RerankerError
from evidenceroute.retrieval.tokenization import tokenize
from evidenceroute.schemas import ResearchResponse


class CorpusLimits(BaseModel):
    """Overall allowances for sequential trees and their optional local lexical scan."""

    model_config = ConfigDict(frozen=True, strict=True, extra="forbid", allow_inf_nan=False)

    max_batches: int = Field(ge=0)
    max_provider_attempts: int = Field(ge=0)
    max_reported_tokens: int = Field(ge=0)
    max_corpus_attempts: int = Field(ge=0)
    max_delegations: int = Field(ge=0)
    max_partitions: int = Field(ge=0)
    deadline_seconds: float = Field(gt=0)
    max_scan_chunks: int = Field(default=30_000, ge=1)
    max_scan_pages: int | None = Field(default=None, ge=0)
    max_semantic_queries: int | None = Field(default=None, ge=0)
    scan_deadline_seconds: float = Field(default=30.0, gt=0)


@dataclass(frozen=True)
class CorpusGroupOutcome:
    ticker: str
    batch_number: int | None
    outcome: GroupOutcome | None
    pending_reason: str | None


@dataclass(frozen=True)
class BatchOutcome:
    number: int
    companies: tuple[str, ...]
    usage: BudgetUsage
    stop_reason: str
    budget_stop: str | None
    setup_or_execution_error: str | None = None
    partitions: tuple[SectionTarget, ...] | None = None


@dataclass(frozen=True)
class CorpusUsage:
    provider_attempts: int
    reported_tokens: int
    attempts_with_missing_usage: int
    estimated_tokens: int
    attempts_with_missing_estimate: int
    corpus_attempts: int
    delegated_invocations: int
    partition_assignments: int
    lexical_pages_read: int
    lexical_metadata_reads: int
    lexical_chunks_scanned: int
    elapsed_seconds: float
    finding_submission_attempts: int = 0
    accepted_submissions: int = 0
    rejected_submission_records: int = 0
    unused_capture_reservations: int = 0
    semantic_discovery_queries: int = 0


@dataclass(frozen=True)
class CorpusResearchResult:
    plan: ResearchPlan
    limits: CorpusLimits
    run_id: str
    groups: tuple[CorpusGroupOutcome, ...]
    batches: tuple[BatchOutcome, ...]
    coverage: ResearchCoverage
    scan: CorpusScan | None
    usage: CorpusUsage
    root_findings: tuple[Finding, ...]
    root_selected_inherited_findings: tuple[Finding, ...]
    acknowledged_child_findings: tuple[Finding, ...]
    retained_unacknowledged_child_findings: tuple[Finding, ...]
    root_comparisons: tuple[Comparison, ...]
    acknowledged_child_comparisons: tuple[Comparison, ...]
    evidence: tuple[FindingEvidence, ...]
    citations: tuple[EvidenceRef, ...]
    assessed_chunk_ids: tuple[str, ...]
    errors: tuple[tuple[str, str], ...]
    diagnostics: tuple[dict, ...]
    stop_reason: str
    execution_status: Literal["finished", "incomplete"]
    research_status: Literal["incomplete", "unverified"]
    answer: str
    comparative_capture: bool = False
    answer_citations: tuple[EvidenceRef, ...] = ()
    publication_state: PublicationState = "insufficient_evidence"

    answer_disposition: AnswerDisposition | None = None
    published_conclusions: tuple[PublishedConclusion, ...] = ()
    response: ResearchResponse | None = None
    scope_probe: ScopeProbe | None = None
    obligations: tuple[ObligationProgress, ...] | None = None
    synthesis: SynthesisRecord | None = None
    synthesis_usage: BudgetUsage | None = None
    work_targets: tuple[SectionTarget, ...] | None = None
    synthesis_diagnostics: tuple[dict, ...] = ()

    @property
    def group_counts(self) -> dict[str, int]:
        return {
            "requested": len(self.groups),
            "scheduled": sum(group.batch_number is not None for group in self.groups),
            "attempted": sum(bool(group.outcome and group.outcome.initial_invocation_id) for group in self.groups),
            "completed": sum(bool(group.outcome and (group.outcome.assignment_status == "completed"
                                                     or group.outcome.result_acknowledged)) for group in self.groups),
            "failed": sum(bool(group.outcome and group.outcome.assignment_status == "failed") for group in self.groups),
            "pending": sum(group.pending_reason is not None for group in self.groups),
        }


# Allow one full configured allocation before launch. Surplus is available to later trees only after settlement.
_RESOURCES = {
    "max_provider_attempts": "provider_attempts",
    "max_reported_tokens": "reported_tokens",
    "max_corpus_attempts": "corpus_attempts",
    "max_delegations": "delegated_invocations",
    "max_partitions": "partition_assignments",
}


def _schedule(
    plan: ResearchPlan, runner: RecursiveResearch, max_groups: int,
) -> tuple[list[tuple[CompanyPartition, ...]], dict[str, str]]:
    batches = []
    remaining = plan
    while True:
        if runner.legacy_planned_execution:
            admitted, blocked = admit_company_groups(remaining, runner, max_groups=max_groups, delegation_first=True)
        else:
            admitted, blocked = [], {}
            room = runner.shared_limits.max_partitions
            for group in remaining.groups:
                if not group.targets:
                    blocked[group.ticker] = "unresolved_requirements"
                elif not runner.shared_limits.max_depth:
                    blocked[group.ticker] = "depth_limit"
                elif len(admitted) >= min(max_groups, runner.shared_limits.max_delegations):
                    blocked[group.ticker] = "group_limit"
                elif not room or (admitted and len(group.targets) > room):
                    blocked[group.ticker] = "partition_limit"
                else:
                    targets = group.targets[:room]
                    admitted.append(replace(group, targets=targets))
                    room -= len(targets)
        if not admitted:
            for missing in plan.missing_requirements:
                if runner.legacy_planned_execution or not any(
                    group.ticker == missing.company and group.targets for group in plan.groups
                ):
                    blocked[missing.company] = "unresolved_requirements"
            return batches, blocked
        batches.append(tuple(admitted))
        selected = {group.ticker for group in admitted}
        remaining = replace(remaining, groups=tuple(group for group in remaining.groups if group.ticker not in selected))


def _align_recovered_groups(groups, coverage, plan, batches):
    """Match assignment records to coverage after a root recovery child is added."""
    aligned = []
    by_batch = {batch.number: batch for batch in batches}
    targets = {row.pair: row for row in coverage.targets}
    for group in groups:
        outcome = group.outcome
        batch = by_batch.get(group.batch_number)
        if outcome is None or batch is None:
            aligned.append(group)
            continue
        requested = next((set(item.targets) for item in plan.groups if item.ticker == group.ticker), set())
        scope = requested.intersection(batch.partitions) if batch.partitions is not None else requested
        rows = [targets[pair] for pair in scope if pair in targets and pair not in coverage.optional_targets]
        failed = tuple(sorted({entry for row in rows for entry in row.failed_invocation_ids}))
        if rows and all(row.status == "complete" for row in rows):
            status = "complete"
        elif any(row.status != "none" for row in rows):
            status = "partial"
        else:
            status = "none"
        if outcome.failed_invocation_ids == failed and outcome.access_status == status:
            aligned.append(group)
            continue
        aligned.append(replace(group, outcome=replace(
            outcome, failed_invocation_ids=failed, access_status=status,
        )))
    return tuple(aligned)


def _walk(trace: ExecutionTrace) -> Iterator[ExecutionTrace]:
    yield trace
    for step in trace.steps:
        for operation in step.operations:
            if operation.delegation and operation.delegation.child:
                yield from _walk(operation.delegation.child)


def _source_progress(
    node: ExecutionTrace, optional: set[SectionTarget], parent_ack: set[str], published: set[str],
) -> list[dict]:
    rows = []
    for pair in node.invocation.partitions or ():
        def in_source(ref: EvidenceRef) -> bool:
            return (ref.document_id, ref.section_id) == (pair.document_id, pair.section_id)

        retrieved = set()
        delivered = set()
        rejections = []
        for step in node.steps:
            for op in step.operations:
                if op.delegation is None:
                    refs = {ref.chunk_id for ref in op.evidence if in_source(ref)}
                    retrieved.update(refs)
                    if op.observation_sent and not op.delivery_error:
                        delivered.update(refs)
                for record, source in op.finding_sources.items():
                    if source == pair:
                        prefix = f"findings[{record}]"
                        rejections.extend(issue.code for issue in op.finding_validation
                                          if issue.path == prefix or issue.path.startswith(prefix + "."))
        findings = [item for item in node.transferable_findings if in_source(item.evidence[0].source)]
        rows.append({
            "pair": asdict(pair), "required": pair not in optional,
            "retrieved_chunk_ids": sorted(retrieved),
            "acknowledged_chunk_ids": sorted(delivered),
            "capture_iterations": [step.iteration for step in node.steps if pair in step.capture_sources],
            "rejection_codes": rejections,
            "retained_finding_ids": [item.finding_id for item in findings],
            "parent_acknowledged_finding_ids": [item.finding_id for item in findings if item.finding_id in parent_ack],
            "published_chunk_ids": sorted({item.source.chunk_id for finding in findings for item in finding.evidence}
                                          & published),
        })
    return rows


def _diagnostics(
    node: ExecutionTrace, detailed: bool, optional: set[SectionTarget], parent_ack: set[str], published: set[str],
) -> dict:
    decisions = []
    for step in node.steps:
        operations = []
        for op in step.operations:
            operation = {"tool": op.tool_name, "outcome": op.outcome, "observation_bytes": op.observation_bytes,
                         "attempted_delivery": op.observation_attempted, "acknowledged": op.observation_sent,
                         "error": (op.error or {}).get("code"), "delivery_error": op.delivery_error}
            if detailed:
                operation.update(tool_use_id=op.tool_use_id, chunk_ids=[ref.chunk_id for ref in op.evidence])
                spans = (op.observation or {}).get("span_ids")
                if spans:
                    operation["span_ids"] = spans
            result = (op.observation or {}).get("result")
            if not op.evidence and isinstance(result, dict) and result.get("already_delivered"):
                operation["repeat_receipt"] = True
                operation["reused_evidence"] = op.reused_evidence
            if op.tool_name == "submit_findings" and op.outcome in {"executed", "rejected"}:
                operation["capture_rejected_records"] = len(op.finding_validation)
                operation["submitted_finding_count"] = op.submitted_finding_count
                operation["empty_reason"] = op.capture_reason
                receipts = (op.observation or {}).get("result", {}).get("findings", ())
                operation["finding_receipts"] = tuple(receipts)
            if op.evidence_assessments:
                operation["evidence_assessments"] = op.evidence_assessments
            if op.relationship_assessments:
                operation["relationship_assessments"] = op.relationship_assessments
            if op.finding_validation:
                operation["finding_validation"] = [asdict(issue) for issue in op.finding_validation]
            if detailed and op.finding_sources:
                operation["finding_sources"] = {index: asdict(pair) for index, pair in op.finding_sources.items()}
            if op.accepted_finding_refs:
                submitted = (op.observation_attempted or op.observation_sent) and not op.delivery_error
                operation.update(accepted_finding_refs=op.accepted_finding_refs,
                                 offered_finding_refs=op.offered_finding_refs,
                                 submitted_finding_refs=op.offered_finding_refs if submitted else (),
                                 acknowledged_finding_refs=op.acknowledged_finding_refs)
            if op.prior_finding_references:
                offered = tuple(fid for _, fid in op.prior_finding_references)
                submitted = (op.observation_attempted or op.observation_sent) and not op.delivery_error
                operation.update(offered_prior_finding_ids=offered,
                                 submitted_prior_finding_ids=offered if submitted else (),
                                 acknowledged_prior_finding_ids=op.acknowledged_prior_finding_ids,
                                 used_prior_finding_ids=sorted(set(node.used_finding_ids) & set(op.acknowledged_prior_finding_ids)))
            edge = op.delegation
            if edge and edge.child:
                submitted = (op.observation_attempted or op.observation_sent) and not op.delivery_error
                operation.update(child_id=edge.invocation.invocation_id, full_observation_bytes=edge.full_observation_bytes,
                                 retained_finding_ids=[item.finding_id for item in edge.child.transferable_findings],
                                 child_status=edge.status, child_error=edge.error,
                                 offered_finding_ids=edge.offered_finding_ids,
                                 omitted_finding_ids=tuple(item.finding_id for item in edge.child.transferable_findings
                                                          if item.finding_id not in edge.offered_finding_ids),
                                 finding_references=dict(edge.finding_references),
                                 submitted_finding_ids=edge.offered_finding_ids if submitted else (),
                                 acknowledged_finding_ids=edge.delivered_finding_ids,
                                 used_finding_ids=sorted(set(node.used_finding_ids) & set(edge.delivered_finding_ids)))
            operations.append(operation)
        decision = {"iteration": step.iteration, "phase": step.phase, "assignment_stage": step.assignment_stage,
                    "finalization_reason": step.finalization_reason, "recovery": step.recovery,
                    "envelope_bytes": step.envelope_bytes, "error": (step.error or {}).get("code"), "operations": operations,
                    "attempts": [{"stop_reason": a.provider_stop_reason, "output_cap": a.output_cap, "error": a.error,
                                  "request_bytes": a.request_bytes, "timeout_seconds": a.timeout_seconds,
                                  **({"input_tokens": a.input_tokens, "output_tokens": a.output_tokens,
                                      "estimated_tokens": a.estimated_tokens, "latency_seconds": a.latency_seconds}
                                     if detailed else {})} for a in step.model_attempts]}
        if detailed:
            decision.update(model_seconds=step.model_seconds, requested_tool_count=step.provider_tool_request_count,
                            offered_tool_names=step.offered_tool_names)
            if step.assessment_windows:
                decision["assessment_windows"] = step.assessment_windows
            if step.capture_sources:
                decision["capture_sources"] = [asdict(pair) for pair in step.capture_sources]
        if step.evidence_recovery is not None:
            decision["evidence_recovery"] = asdict(step.evidence_recovery)
            decision["host_executed"] = not bool(step.model_attempts)
        if step.handoff_blockers:
            decision["handoff_blockers"] = step.handoff_blockers
        if step.reference_handoff:
            decision["reference_handoff"] = True
        if step.finding_validation and not step.operations:
            decision["finding_validation"] = [asdict(issue) for issue in step.finding_validation]
        decisions.append(decision)
    attempts = node.model_attempts
    submissions = [op for step in node.steps for op in step.operations if op.tool_name == "submit_findings"]
    metrics = {
        "provider_attempts": len(attempts),
        "reported_tokens": sum((a.input_tokens or 0) + (a.output_tokens or 0) +
                               (a.cache_read_input_tokens or 0) + (a.cache_creation_input_tokens or 0) for a in attempts),
        "attempts_with_missing_usage": sum(a.input_tokens is None or a.output_tokens is None for a in attempts),
        "elapsed_seconds": node.elapsed_seconds,
        "provider_seconds": sum(a.latency_seconds for a in attempts),
        "empty_captures": sum(op.outcome == "executed" and not op.accepted_finding_refs and not op.finding_validation
                              and (op.observation or {}).get("ok", False) for op in submissions),
        "capture_calls": sum(op.outcome in {"executed", "rejected"} for op in submissions),
        "rejected_records": sum(len(op.finding_validation) for op in submissions),
        "comparison_diagnostics": sum(len(step.finding_validation) for step in node.steps if not step.operations),
    }
    return {"invocation_id": node.invocation.invocation_id, "stop_reason": node.stop_reason,
            **({"settled_by_capture": True} if node.settled_by_capture else {}),
            **({"source_progress": _source_progress(node, optional, parent_ack, published)} if detailed else {}),
            "budget_stop": node.budget_stop, "metrics": metrics, "generated_finding_ids": [item.finding_id for item in node.findings],
            "selected_local_finding_ids": node.selected_local_finding_ids,
            "unused_capture_reservation": node.unused_capture_reservation,
            "decisions": decisions}


@trace_run
def execute_corpus_research(
    plan: ResearchPlan, runner: RecursiveResearch, *, limits: CorpusLimits, max_groups: int = 2,
    scan_terms: tuple[str, ...] | None = None, root_guidance: str | None = None,
    detailed_trace: bool = False, discovery: DiscoverySpec | None = None, _deadline: float | None = None,
    _target_companies: tuple[str, ...] | None = None, _cached_scan: CorpusScan | None = None,
    _adapt_inferred_scope: bool = False, _recover_evidence: bool = False,
    _target_locations: tuple[SectionTarget, ...] | None = None,
) -> CorpusResearchResult:
    """Run a resolved plan, settling one bounded tree before admitting the next."""
    if type(max_groups) is not int or max_groups < 0:
        raise ValueError("max_groups must be a nonnegative integer.")
    if runner.comparison_scan is not None or runner.discovery_scan is not None:
        raise ValueError("Pass discovery or scan_terms so the lexical scan is charged to this corpus execution.")
    if discovery is not None and scan_terms is not None:
        raise ValueError("Choose either normalized discovery or the literal-term baseline.")
    coordinated = not runner.legacy_planned_execution
    plan = normalize_plan(plan)
    if coordinated and discovery is None and scan_terms is None:
        phrases = tuple(dict.fromkeys(word[:200] for word in tokenize(plan.intent.topic)))[:12]
        if phrases:
            discovery = DiscoverySpec.from_intent(plan.intent, phrases)
    comparative_discovery = scan_terms is not None or (discovery is not None and plan.intent.objective == "year_over_year")
    review_discovery = discovery is not None and not comparative_discovery
    comparative = comparative_discovery and not coordinated
    if (scan_terms is not None or comparative) and (
        plan.intent.objective != "year_over_year" or len(set(plan.intent.fiscal_years)) != 2
    ):
        raise ValueError("Historical comparative execution requires a two-year comparison.")
    clock = runner.clock
    started = clock()
    deadline = started + limits.deadline_seconds
    if _deadline is not None:
        deadline = min(deadline, _deadline)
    run_id = trace_run_id()
    scan_deadline = min(deadline, started + limits.scan_deadline_seconds)
    scan_pages = limits.max_scan_pages if limits.max_scan_pages is not None else limits.max_scan_chunks
    semantic_limit = scan_pages // 3 if limits.max_semantic_queries is None else limits.max_semantic_queries
    ledger = None
    if coordinated:
        obligations = compile_obligations(plan, runner.corpus)
        ledger = ObligationLedger(obligations, information=compile_information(plan, obligations),
                                  admitted_locations=set())
        ledger.retain(runner._prior_findings, prior=True)
    scope_probe = None
    scope_seeds = {}
    if _adapt_inferred_scope and review_discovery and _target_companies is None:
        def assignments(schedule):
            return {group.ticker: index for index, groups in enumerate(schedule) for group in groups}

        def fits(primary: ResearchPlan, candidate: ResearchPlan) -> bool:
            if len(candidate.resolved_targets) > limits.max_partitions:
                return False
            baseline, _ = _schedule(primary, runner, max_groups)
            proposed, _ = _schedule(candidate, runner, max_groups)
            new_batches = assignments(proposed)
            return all(new_batches.get(ticker) == index for ticker, index in assignments(baseline).items())

        plan, scope_probe, scope_seeds = adapt_inferred_scope(
            plan, runner.corpus, discovery, max_chunks=limits.max_scan_chunks // 4,
            max_pages=(semantic_limit if runner.corpus.retrieval_mode == "hybrid" else scan_pages) // 4,
            deadline=scan_deadline, clock=clock, fits=fits, information=() if ledger is None else ledger.information,
        )
        plan = normalize_plan(plan)
        if ledger is not None:
            obligations = compile_obligations(plan, runner.corpus)
            ledger.obligations = obligations
            ledger.information = compile_information(plan, obligations)
    work_plan = plan
    if _target_companies is not None:
        selected_companies = set(_target_companies)
        if not selected_companies.issubset(group.ticker for group in plan.groups):
            raise ValueError("Targeted companies must be resolved in the original plan.")
        work_plan = replace(plan, groups=tuple(group for group in plan.groups if group.ticker in selected_companies),
                            requested_companies=tuple(ticker for ticker in plan.requested_companies if ticker in selected_companies),
                            missing_requirements=tuple(row for row in plan.missing_requirements if row.company in selected_companies))
    if _target_locations is not None:
        authorized = set(work_plan.resolved_targets)
        if not coordinated or not set(_target_locations).issubset(authorized):
            raise ValueError("Continuation locations must remain in the authorized plan.")
        chosen = set(_target_locations)
        work_plan = replace(work_plan, groups=tuple(
            replace(group, targets=tuple(pair for pair in group.targets if pair in chosen))
            for group in work_plan.groups if chosen.intersection(group.targets)
        ))
    schedule, pending = _schedule(work_plan, runner, max_groups)
    pending.update(dict.fromkeys(set(plan.requested_companies) - set(work_plan.requested_companies), "not_selected"))
    scheduled = {group.ticker: number for number, groups in enumerate(schedule, 1) for group in groups}
    if coordinated and _target_locations is not None:
        for ticker in work_plan.requested_companies:
            if ticker not in scheduled:
                pending.setdefault(ticker, "no_collection_needed")
    scan = None
    remaining_scan_seconds = (scan_deadline - clock() if scope_probe
                              else min(limits.scan_deadline_seconds, deadline - clock()))
    hybrid_probe = bool(scope_probe and runner.corpus.retrieval_mode == "hybrid")
    probe_pages = scope_probe.pages if scope_probe and not hybrid_probe else 0
    probe_chunks = scope_probe.chunks if scope_probe and not hybrid_probe else 0
    probe_semantic = scope_probe.pages if hybrid_probe else 0

    def tree_limits(groups: tuple[CompanyPartition, ...]) -> SharedLimits:
        if comparative_discovery and runner.comparative_capture:
            return runner.shared_limits.model_copy(update={
                "max_delegations": len(groups),
                "max_partitions": sum(len(group.targets) for group in groups),
            })
        return runner.shared_limits

    scan_allowed = _target_companies is None or (coordinated and bool(schedule)) or (
        bool(schedule) and limits.max_batches > 0
        and all(getattr(tree_limits(schedule[0]), cap) <= getattr(limits, cap) for cap in _RESOURCES)
    )
    reused_scan = bool(scan_allowed and _cached_scan is not None and _cached_scan.canonical_complete
                       and _cached_scan.semantic_stop_reason is None
                       and (_cached_scan.new_chunks_scanned is not None or runner.corpus.retrieval_mode == "lexical"))
    if reused_scan:
        scan = _cached_scan
    elif scan_allowed and (comparative_discovery or review_discovery) and remaining_scan_seconds > 0:
        options = dict(max_chunks=limits.max_scan_chunks - probe_chunks,
                       max_pages=scan_pages - probe_pages, deadline_seconds=remaining_scan_seconds, clock=clock)
        if discovery is not None:
            scan_plan = plan if plan.intent.comprehensive or _cached_scan is not None else work_plan
            scan = discover_research_plan(
                runner.corpus, scan_plan, discovery, previous=_cached_scan,
                max_semantic_queries=semantic_limit - probe_semantic,
                information=ledger.information if ledger else None, **options,
            )
        else:
            scan = scan_research_plan(runner.corpus, work_plan, scan_terms, **options)
    elif _cached_scan is not None:
        scan = _cached_scan
        reused_scan = True
    if scan is not None:
        runner = copy(runner)
        if comparative_discovery:
            runner.comparison_scan = scan
        else:
            runner.discovery_scan = scan
    if ledger is not None:
        runner = copy(runner)
        runner._ledger = ledger
        from evidenceroute.research.rlm.diagnostics import trace_event
        from evidenceroute.research.rlm.obligations import slot_id

        trace_event("compiled_requirements", {
            "run_id": run_id,
            "slots": [{"id": slot_id(slot), **slot.packet_requirement(),
                       "locations": [asdict(pair) for pair in slot.locations],
                       "dependencies": slot.dependencies, "dependency_of": slot.dependency_of}
                      for slot in ledger.information],
        })
    if coordinated or review_discovery and (_recover_evidence or plan.additional_locations is not None):
        if scan is None:
            runner = copy(runner)
        runner._evidence_plan = plan
        runner._scope_seeds = scope_seeds
        runner._scope_focus = {
            row.pair: row.direct_complementary_phrases for row in scope_probe.sections if row.decision == "selected"
        } if scope_probe else {}

    if coordinated and any(len(group.targets) > 1 for group in work_plan.groups):
        ranked_plan = replace(work_plan, groups=tuple(
            replace(group, targets=prioritize_locations(group.targets, scan, runner.corpus,
                                                       ledger.obligations, ledger.information))
            for group in work_plan.groups
        ))
        schedule, blocked = _schedule(ranked_plan, runner, max_groups)
        pending.update(blocked)
        scheduled = {group.ticker: number for number, groups in enumerate(schedule, 1) for group in groups}

    if comparative and runner.comparative_capture and scan is not None:
        rank: dict[str, list[int]] = {}
        for row in scan.sections:
            rank.setdefault(row.ticker, []).append(len(row.candidates))
        work_plan = replace(work_plan, groups=tuple(sorted(work_plan.groups, key=lambda group: (
            -sum(bool(count) for count in rank.get(group.ticker, ())),
            -sum(rank.get(group.ticker, ())), group.ticker,
        ))))
        schedule, blocked = _schedule(work_plan, runner, max_groups)
        pending.update(blocked)
        scheduled = {group.ticker: number for number, groups in enumerate(schedule, 1) for group in groups}

    # Shallow batch copies must share these so root recovery can see what collection delivered.
    runner._delivered_windows = getattr(runner, "_delivered_windows", {})
    runner._depth_one_invocations = getattr(runner, "_depth_one_invocations", [])
    runner._recovery_traces = getattr(runner, "_recovery_traces", [])
    batches = []
    traces = []
    results = []
    outcomes: dict[str, GroupOutcome] = {}
    errors: list[tuple[str, str]] = []
    used = dict.fromkeys(_RESOURCES.values(), 0)
    stop = "schedule_completed"
    synthesis = synthesis_usage = None
    synthesis_steps = ()
    limits_slots = runner.finalization.finalization_attempts if runner.finalization else 1
    planned_batches = min(len(schedule), limits.max_batches)
    collection_weights = tuple(sum(1 + sum(pair not in plan.optional_targets for pair in group.targets)
                                   for group in batch) for batch in schedule[:planned_batches])
    planned_companies = tuple(group.ticker for batch in schedule[:limits.max_batches] for group in batch)
    planned_packets = len(synthesis_groups(ledger, plan, planned_companies)) if ledger else 0
    if ledger is not None:
        planned_packets += sum(1 for _ in aggregation_jobs(ledger.information))
    # Reserve an initial request per packet and a correction for a small synthesis.
    synthesis_slots = min(max(0, limits.max_provider_attempts - len(planned_companies)),
                          planned_packets + int(planned_packets == 1 and limits_slots > 1))
    synthesis_tokens = runner.finalization.root_token_headroom if runner.finalization and planned_packets else 0
    for number, groups in enumerate(schedule, 1):
        if clock() >= deadline:
            stop = "deadline"
            break
        if len(batches) >= limits.max_batches:
            stop = "batch_limit"
            break
        shared_limits = tree_limits(groups)
        if coordinated:
            remaining = {cap: getattr(limits, cap) - used[counter] for cap, counter in _RESOURCES.items()}
            remaining["max_provider_attempts"] -= synthesis_slots
            remaining["max_reported_tokens"] -= synthesis_tokens
            caps = {cap: min(getattr(shared_limits, cap), amount) for cap, amount in remaining.items()}
            if (caps["max_provider_attempts"] < 1 or caps["max_reported_tokens"] < 1
                    or min(caps["max_corpus_attempts"], caps["max_delegations"], caps["max_partitions"]) < 1):
                stop = "insufficient_collection_budget"
                break
            selected_groups = []
            partitions_left = caps["max_partitions"]
            for group in groups:
                if (len(selected_groups) >= min(caps["max_delegations"], caps["max_provider_attempts"])
                        or not partitions_left):
                    pending[group.ticker] = "insufficient_collection_budget"
                    continue
                targets = group.targets[:partitions_left]
                selected_groups.append(replace(group, targets=targets))
                partitions_left -= len(targets)
            if not selected_groups:
                stop = "insufficient_collection_budget"
                break
            # Settle unused capacity before dividing the next bounded batch.
            pending_weights = collection_weights[number - 1:]
            if len(pending_weights) > 1:
                weight, total = pending_weights[0], sum(pending_weights)
                for cap, minimum in (("max_provider_attempts", len(selected_groups)),
                                     ("max_corpus_attempts", weight), ("max_reported_tokens", 1)):
                    caps[cap] = min(caps[cap], max(minimum, remaining[cap] * weight // total))
            groups = tuple(selected_groups)
            shared_limits = shared_limits.model_copy(update=caps)
        batch_runner = runner
        if shared_limits is not runner.shared_limits:
            batch_runner = copy(runner)
            batch_runner.shared_limits = shared_limits
        blocked_resource = next((cap for cap, counter in _RESOURCES.items()
                                 if used[counter] + getattr(batch_runner.shared_limits, cap) > getattr(limits, cap)), None)
        if blocked_resource is not None:
            stop = f"insufficient_{blocked_resource.removeprefix('max_')}"
            break

        companies = tuple(group.ticker for group in groups)
        batch_plan = replace(plan, groups=groups, requested_companies=companies, missing_requirements=())
        batch_scope = batch_plan.resolved_targets if coordinated else None
        if coordinated:
            requested_groups = {group.ticker: group.targets for group in work_plan.groups}
            for group in groups:
                if omitted_dependencies(requested_groups[group.ticker], group.targets,
                                        (*ledger.obligations, *ledger.information)):
                    pending[group.ticker] = "partial_collection_scope"
            ledger.admitted_locations.update(batch_scope)
        batch_deadline = deadline
        if coordinated and number < planned_batches:
            pending_weights = collection_weights[number - 1:]
            now = clock()
            batch_deadline = now + (deadline - now) * pending_weights[0] / sum(pending_weights)
        budget = SharedBudget(batch_runner.shared_limits, clock, finalization=runner.finalization,
                              deadline=batch_deadline, collection=coordinated)
        prefix = f"{run_id}.batch-{number}."
        try:
            if coordinated:
                trace = collect(batch_runner, batch_plan, budget, run_id, number)
                result = summarize_plan(batch_plan, batch_runner, trace, set(companies), {})
            else:
                result = execute_research_plan(batch_plan, batch_runner, max_groups=max_groups, root_guidance=root_guidance,
                                               delegation_first=True, _budget=budget, _id_prefix=prefix,
                                               _requested_scope=(len(plan.requested_companies), plan.required_target_count))
        except RerankerError:
            raise
        except Exception as exc:
            # A host failure may occur after provider or corpus work. Settle the actual budget either way.
            error = type(exc).__name__
            errors.append((f"{prefix}root", error))
            batch = BatchOutcome(number, companies, budget.snapshot(), "batch_error", None, error, batch_scope)
            pending.update(dict.fromkeys(companies, "batch_error"))
        else:
            trace = result.trace
            assert trace is not None
            traces.append(trace)
            results.append(result)
            batch = BatchOutcome(number, companies, budget.snapshot(), trace.stop_reason, trace.budget_stop, partitions=batch_scope)
            for group in result.groups:
                outcomes[group.ticker] = group
                if group.assignment_status == "failed" and (
                    (comparative and runner.comparative_capture) or not group.result_acknowledged
                ):
                    pending[group.ticker] = "child_failed"
                elif not group.result_acknowledged:
                    pending[group.ticker] = group.assignment_pending_reason or "child_result_unacknowledged"
                elif trace.stop_reason != "finished":
                    pending[group.ticker] = "batch_root_unfinished"
        batches.append(batch)
        for counter in used:
            used[counter] += getattr(batch.usage, counter)

    if coordinated:
        recorded = {item.finding_id: item for trace in traces for node in _walk(trace) for item in node.findings}
        ledger.findings = {fid: item for fid, item in ledger.findings.items() if fid in ledger.prior_ids}
        ledger.findings.update(recorded)
        token_room = min(runner.shared_limits.max_reported_tokens,
                         limits.max_reported_tokens - used["reported_tokens"])
        outstanding = len(synthesis_groups(ledger, plan, work_plan.requested_companies))
        room = limits.max_provider_attempts - used["provider_attempts"]
        final_slots = min(max(synthesis_slots, outstanding), room)
        recovery_slots = 0
        if ledger.information:
            gaps = [row for row in ledger.information_progress()
                    if row.gap in {"no_responsive_evidence", "not_acknowledged", "not_retrieved", "semantic_match_unresolved"}
                    and row.slot.requirement.effective_scope == "source_local"]
            remaining_corpus = max(0, limits.max_corpus_attempts - used["corpus_attempts"])
            recovery_slots = min(2, remaining_corpus) if gaps else 0
            if recovery_slots and room > final_slots:
                final_slots += 1
        relationship_only = plan.intent.objective == "year_over_year" and planned_packets == 0
        if (relationship_only or token_room > 0 and final_slots) and clock() < deadline and (batches or ledger.prior_ids):
            final_limits = runner.shared_limits.model_copy(update={
                "max_provider_attempts": final_slots, "max_reported_tokens": max(1, token_room),
                "max_corpus_attempts": recovery_slots, "max_delegations": 0, "max_partitions": 0,
            })
            final_budget = SharedBudget(final_limits, clock, finalization=runner.finalization, deadline=deadline,
                                        synthesis=True)
            runner._targeted_recovery = recovery_slots > 0
            try:
                synthesis, synthesis_usage, synthesis_steps = synthesize(
                    runner, plan, run_id, ledger, final_budget, comparative=comparative, guidance=root_guidance,
                    companies=work_plan.requested_companies,
                )
            finally:
                runner._targeted_recovery = False
            for counter in used:
                used[counter] += getattr(synthesis_usage, counter)
        else:
            synthesis = SynthesisRecord(stop_reason="synthesis_not_admitted",
                                        information=ledger.information_progress() if ledger.information else None,
                                        assessed_information=bool(ledger.information), information_version=INFORMATION_VERSION,
                                        relationships=tuple(ledger.relationships.values()))
    recovery_traces = tuple(getattr(runner, "_recovery_traces", ()))
    recovery_ids = {item.invocation.invocation_id for item in recovery_traces if item.invocation is not None}
    traces.extend(recovery_traces)
    groups = tuple(CorpusGroupOutcome(ticker, scheduled.get(ticker), outcomes.get(ticker),
                                     pending.get(ticker, stop if scheduled.get(ticker, 0) > len(batches) else None))
                   for ticker in plan.requested_companies)
    coverage = aggregate_research_trees(runner.corpus, plan, traces)
    if recovery_traces:
        groups = _align_recovered_groups(groups, coverage, plan, batches)
    root_findings = tuple(finding for trace in traces for finding in trace.findings)
    selected = tuple(finding for trace in traces if trace.stop_reason == "finished"
                     for finding in trace.selected_inherited_findings)
    roots = {trace.invocation.invocation_id for trace in traces}
    child_findings = tuple(finding for child in coverage.invocations if child.invocation.parent_id in roots
                           for finding in child.acknowledged_findings)
    if not comparative:
        used_ids = {finding_id for trace in traces if trace.stop_reason == "finished" for finding_id in trace.used_finding_ids}
        selected = tuple({finding.finding_id: finding for finding in (*selected, *child_findings, *runner._prior_findings)
                          if finding.finding_id in used_ids}.values())
    retained = tuple(finding for child in coverage.invocations if child.invocation.parent_id is not None
                     for finding in child.findings
                     if finding.finding_id not in child.findings_acknowledged_by_parent)
    if synthesis is not None:
        visible = {finding.finding_id for finding in ledger.distinct_findings()}
        root_findings = tuple(finding for finding in root_findings if finding.finding_id in visible)
        child_findings = tuple(finding for finding in child_findings if finding.finding_id in visible)
        retained = tuple(finding for finding in retained if finding.finding_id in visible)
        selected = tuple(ledger.findings[fid] for fid in synthesis.selected)
    root_comparisons = (synthesis.comparisons if synthesis is not None else
                        tuple(item for trace in traces if trace.stop_reason == "finished" for item in trace.comparisons))
    child_comparisons = tuple(item for result in results for item in result.acknowledged_comparisons)
    citations = {ref.chunk_id: ref for result in results for ref in result.citations}
    if synthesis is not None:
        citations = {item.source.chunk_id: item.source for finding in selected for item in finding.evidence}
    estimates = [attempt.estimated_tokens for step in synthesis_steps for attempt in step.model_attempts
                 if attempt.estimated_tokens is not None]
    nodes = []
    accepted_submissions = rejected_submissions = unused_reservations = 0
    for trace in traces:
        for node in _walk(trace):
            nodes.append(node)
            invocation_id = node.invocation.invocation_id
            unused_reservations += node.unused_capture_reservation
            submissions = [op for step in node.steps for op in step.operations if op.tool_name == "submit_findings"]
            accepted_submissions += len({ref for op in submissions for ref in op.accepted_finding_refs})
            rejected_submissions += sum(len(op.finding_validation) for op in submissions)
            for step in node.steps:
                if step.error:
                    errors.append((invocation_id, step.error["code"]))
                for op in step.operations:
                    if op is not step and op.error:
                        errors.append((invocation_id, op.error["code"]))
                    if op.delivery_error:
                        errors.append((invocation_id, op.delivery_error))
                for attempt in step.model_attempts:
                    if attempt.error:
                        errors.append((invocation_id, attempt.error))
                    if attempt.estimated_tokens is not None and invocation_id not in recovery_ids:
                        estimates.append(attempt.estimated_tokens)
    usage = CorpusUsage(**used, attempts_with_missing_usage=sum(b.usage.attempts_with_missing_usage for b in batches)
                        + (synthesis_usage.attempts_with_missing_usage if synthesis_usage else 0),
                        estimated_tokens=sum(estimates), attempts_with_missing_estimate=used["provider_attempts"] - len(estimates),
                        lexical_pages_read=probe_pages + (scan.pages_read if scan and not reused_scan else 0),
                        lexical_metadata_reads=(scope_probe.metadata_reads if scope_probe else 0)
                        + (scan.metadata_reads if scan and not reused_scan else 0),
                        lexical_chunks_scanned=probe_chunks + (
                            (scan.new_chunks_scanned if scan.new_chunks_scanned is not None
                             else sum(row.scanned_chunks for row in scan.sections)) if scan and not reused_scan else 0
                        ),
                        finding_submission_attempts=sum(b.usage.finding_submission_attempts for b in batches)
                        + (synthesis_usage.finding_submission_attempts if synthesis_usage else 0),
                        accepted_submissions=accepted_submissions, rejected_submission_records=rejected_submissions,
                        semantic_discovery_queries=probe_semantic + (scan.semantic_queries if scan and not reused_scan else 0),
                        unused_capture_reservations=unused_reservations, elapsed_seconds=clock() - started)
    evidence = tuple(dict.fromkeys(item for finding in (*root_findings, *child_findings, *selected) for item in finding.evidence))
    assessed = {key for item in (*root_comparisons, *child_comparisons) for key in item.assessed_chunk_ids}
    assessed.update(item.source.chunk_id for finding in (*root_findings, *child_findings)
                    if finding.analysis_status in {"analyzed", "conflicting"} for item in finding.evidence)
    finished = bool(batches) and all(group.pending_reason is None for group in groups)
    comparable = {item.ticker for item in root_comparisons if item.outcome == "comparable_both_years"}
    unresolved_comparisons = comparative and (
        comparable != set(plan.requested_companies) or any(item.outcome != "comparable_both_years" for item in root_comparisons)
    )
    if synthesis is None:
        incomplete = not finished or unresolved_comparisons or any(result.answer_status == "incomplete" for result in results)
    else:
        incomplete = (not finished or unresolved_comparisons or synthesis.stop_reason != "finished" or
                      any(row.gap is not None for row in synthesis.information or ())
                      or plan.intent.comprehensive and scan is not None and not scan.canonical_complete)
        if synthesis.stop_reason not in {"finished", "no_evidence"}:
            finished = False
            if stop == "schedule_completed":
                stop = synthesis.stop_reason
    pending_groups = ", ".join(group.ticker for group in groups if group.pending_reason) or "None."
    finished_roots = sum(batch.stop_reason == "finished" for batch in batches)
    batch_summary = (f"Collected evidence in {finished_roots} of {len(schedule)} scheduled batches." if coordinated else
                     f"Execution has {finished_roots} finished batch roots out of {len(schedule)} scheduled batches.")
    answer = f"{batch_summary}\nPending execution or scope. {pending_groups}"
    if retained:
        answer += f"\nRetained child findings without parent acknowledgement. {len(retained)}."
    compact_comparative = comparative and runner.comparative_capture
    published = ()
    disposition = None
    if synthesis is not None:
        publication = publish_coordinated(
            synthesis, tuple(ledger.findings.values()), plan,
            required=required_for_answer(plan, ledger.obligations),
        )
        answer = publication.answer
        answer_citations = publication.answer_citations
        from evidenceroute.research.rlm.diagnostics import trace_event
        trace_event("publication", {
            "question": plan.intent.question,
            "disposition": publication.answer_disposition,
            "answer": answer,
            "citations": [ref.chunk_id for ref in answer_citations],
            "gaps": [row.gap for row in (synthesis.information or ())],
        })
        publication_state = publication.publication_state
        disposition = publication.answer_disposition
        incomplete |= not comparative and disposition != "answered"
        published = publication.published_conclusions
        response_answer = publication.response_answer
        response_citations = publication.response_citations
    elif comparative and not compact_comparative:
        assessment = "Batch-root comparisons.\n" + render_comparisons(root_comparisons)
        if child_comparisons:
            assessment += "\n\nAcknowledged child comparisons.\n" + render_comparisons(child_comparisons)
        response_answer = render_comparative_scope(
            root_comparisons, assessment, requested=plan.requested_companies,
            admitted={group.ticker for group in groups if group.outcome and group.outcome.admitted}, incomplete=incomplete,
        )
        answer += "\n\n" + response_answer
        sources = {item.source.chunk_id: item.source for item in evidence}
        cited_ids = dict.fromkeys(chunk_id for item in (*root_comparisons, *child_comparisons)
                                  for chunk_id in item.assessed_chunk_ids)
        answer_citations = tuple(sources[chunk_id] for chunk_id in cited_ids)
        publication_state: PublicationState = "comparison_evidence" if answer_citations else "insufficient_evidence"
        response_citations = answer_citations
    else:
        publication = publish_research_findings(
            coverage.invocations, incomplete=incomplete, compact_comparative=compact_comparative,
            prior_findings=runner._prior_findings, generic_plan=None if comparative else plan,
        )
        answer += "\n\n" + publication.answer
        answer_citations = publication.answer_citations
        publication_state = publication.publication_state
        disposition = publication.answer_disposition
        published = publication.published_conclusions
        response_answer = publication.response_answer if not comparative else publication.answer
        response_citations = publication.response_citations if not comparative else answer_citations
    response = research_response(plan.intent.question, response_answer, response_citations, runner.corpus)
    optional_targets = set(plan.optional_targets)
    published_chunks = {ref.chunk_id for ref in answer_citations}
    parent_ack = {fid for item in coverage.invocations for fid in item.findings_acknowledged_by_parent}
    diagnostics = tuple(_diagnostics(node, detailed_trace, optional_targets, parent_ack, published_chunks) for node in nodes)
    return CorpusResearchResult(plan, limits, run_id, groups, tuple(batches), coverage, scan, usage,
                                root_findings, selected, child_findings, retained, root_comparisons, child_comparisons, evidence,
                                tuple(citations[key] for key in sorted(citations)), tuple(sorted(assessed)), tuple(errors),
                                diagnostics, stop,
                                "finished" if finished else "incomplete", "incomplete" if incomplete else "unverified",
                                answer, compact_comparative, answer_citations, publication_state, disposition, published,
                                response, scope_probe, ledger.progress() if ledger else None, synthesis, synthesis_usage,
                                work_plan.resolved_targets if coordinated else None,
                                tuple({"attempts": [asdict(attempt) for attempt in step.model_attempts],
                                       "error": (step.error or {}).get("code"),
                                       "rejections": [asdict(issue) for issue in step.finding_validation]}
                                      for step in synthesis_steps))
