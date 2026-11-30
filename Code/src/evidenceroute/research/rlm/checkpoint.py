"""Portable checkpoints and scoped continuation of settled research runs."""

from __future__ import annotations

import json
import os
import stat
from collections.abc import Iterable
from copy import copy
from dataclasses import dataclass, fields, replace
from pathlib import Path
from tempfile import NamedTemporaryFile
from typing import Annotated, Literal

from pydantic import BaseModel, ConfigDict, Field, ValidationError, model_validator

from evidenceroute.research.rlm.budget import BudgetUsage
from evidenceroute.research.rlm.checkpoint_validation import CHECKPOINT_VERSIONS, CheckpointError, checkpoint_version, validate_checkpoint
from evidenceroute.research.rlm.comparison import Comparison, merge_comparison
from evidenceroute.research.rlm.corpus_research import (
    BatchOutcome, CorpusGroupOutcome, CorpusLimits, CorpusResearchResult, CorpusUsage, execute_corpus_research,
)
from evidenceroute.research.rlm.discovery import CorpusScan, DiscoverySpec
from evidenceroute.research.rlm.environment import CorpusEnvironment
from evidenceroute.research.rlm.findings import Finding, FindingEvidence
from evidenceroute.research.rlm.interpretation import InterpretationLimits
from evidenceroute.research.rlm.natural_language import QuestionResearchResult
from evidenceroute.research.rlm.publication import ResearchPublication, publish_coordinated, publish_research_findings
from evidenceroute.research.rlm.coordination import SynthesisRecord, _keep_conclusion
from evidenceroute.research.rlm.obligations import (
    ObligationLedger, ObligationProgress, compile_information, required_for_answer, slot_id,
)
from evidenceroute.research.rlm.coverage import SectionTarget
from evidenceroute.research.rlm.planning import CompanyPartition, ResearchPlan
from evidenceroute.research.rlm.recursive import RecursiveResearch
from evidenceroute.research.rlm.research_coverage import ResearchCoverage, merge_research_coverage
from evidenceroute.research.rlm.retrieval_runtime import ScoringTelemetry
from evidenceroute.research.rlm.tools import EvidenceRef, observation_json
from evidenceroute.research.rlm.verification_records import VerificationRun, VerificationUsage

MAX_CHECKPOINT_BYTES = 16 * 1024 * 1024
MAX_CHECKPOINT_RUNS = 64
MAX_VERIFICATION_RUNS = 32


class _CheckpointModel(BaseModel):
    model_config = ConfigDict(frozen=True, strict=True, extra="forbid", allow_inf_nan=False)


class CheckpointInterpretation(_CheckpointModel):
    overall_limits: CorpusLimits
    limits: InterpretationLimits
    charged_tokens: int = Field(ge=0)
    usage: CorpusUsage


class InvocationMetrics(_CheckpointModel):
    invocation_id: str
    provider_attempts: int = Field(ge=0)
    reported_tokens: int = Field(ge=0)
    attempts_with_missing_usage: int = Field(ge=0)
    elapsed_seconds: float = Field(ge=0)
    capture_calls: int = Field(ge=0)
    rejected_records: int = Field(ge=0)
    comparison_diagnostics: int = Field(ge=0)
    provider_seconds: float | None = Field(default=None, ge=0)
    empty_captures: int | None = Field(default=None, ge=0)


class CheckpointRun(_CheckpointModel):
    run_id: Annotated[str, Field(pattern=r"^[a-f0-9]{32}$")]
    target_companies: tuple[str, ...]
    limits: CorpusLimits
    usage: CorpusUsage
    groups: tuple[CorpusGroupOutcome, ...]
    batches: tuple[BatchOutcome, ...]
    coverage: ResearchCoverage
    root_comparisons: tuple[Comparison, ...]
    acknowledged_child_comparisons: tuple[Comparison, ...]
    citations: tuple[EvidenceRef, ...]
    stop_reason: str
    execution_status: Literal["finished", "incomplete"]
    research_status: Literal["incomplete", "unverified"]
    comparative_capture: bool = False
    invocation_metrics: tuple[InvocationMetrics, ...] = ()
    obligations: tuple[ObligationProgress, ...] | None = None
    synthesis: SynthesisRecord | None = None
    synthesis_usage: BudgetUsage | None = None
    work_targets: tuple[SectionTarget, ...] | None = None

    @classmethod
    def from_result(cls, result: CorpusResearchResult, companies: tuple[str, ...]) -> CheckpointRun:
        return cls(
            run_id=result.run_id, target_companies=companies, limits=result.limits, usage=result.usage,
            groups=result.groups, batches=result.batches, coverage=result.coverage,
            root_comparisons=result.root_comparisons,
            acknowledged_child_comparisons=result.acknowledged_child_comparisons, citations=result.citations,
            stop_reason=result.stop_reason, execution_status=result.execution_status, research_status=result.research_status,
            comparative_capture=result.comparative_capture,
            invocation_metrics=tuple(InvocationMetrics(invocation_id=item["invocation_id"], **item["metrics"])
                                     for item in result.diagnostics),
            obligations=result.obligations, synthesis=result.synthesis, synthesis_usage=result.synthesis_usage,
            work_targets=result.work_targets,
        )


def _sum_usage(entries: Iterable[CorpusUsage]) -> CorpusUsage:
    entries = tuple(entries)
    return CorpusUsage(**{field.name: sum(getattr(entry, field.name) for entry in entries)
                         for field in fields(CorpusUsage)})


class RetrievalCheckpoint(_CheckpointModel):
    """Retrieval configuration actually used. Absent on checkpoints written before hybrid retrieval."""

    mode: Literal["lexical", "hybrid"]
    embedding_model: str | None = None
    index_path: str | None = None
    index_identity: str | None = None
    index_reused: bool | None = None
    reranking_mode: Literal["none", "cross-encoder"] = "none"
    reranker_model_id: str | None = None
    reranker_initialization_seconds: float = Field(default=0, ge=0)
    reranking_telemetry: ScoringTelemetry | None = None
    candidate_k: int = Field(default=50, ge=1, le=200)
    initialization_seconds: float = Field(default=0, ge=0)

    @model_validator(mode="after")
    def validate_reranker(self) -> RetrievalCheckpoint:
        if self.reranking_mode == "cross-encoder":
            if self.mode != "hybrid" or not self.reranker_model_id:
                raise ValueError("Cross-encoder checkpoints require hybrid retrieval and a reranker identity.")
        elif self.reranker_model_id is not None or self.reranking_telemetry is not None or self.reranker_initialization_seconds:
            raise ValueError("Reranker metadata requires cross-encoder retrieval.")
        return self


class ResearchCheckpoint(_CheckpointModel):
    version: Literal[1, 2, 3, 4, 5, 6, 7, 8]
    corpus_identity: Annotated[str, Field(pattern=r"^sha256:[a-f0-9]{64}$")]
    plan: ResearchPlan
    runs: tuple[CheckpointRun, ...] = Field(min_length=1, max_length=MAX_CHECKPOINT_RUNS)
    interpretation: CheckpointInterpretation | None = None
    discovery: DiscoverySpec | None = None
    scan_terms: tuple[Annotated[str, Field(min_length=1, max_length=200)], ...] = Field(default=(), max_length=32)
    discovery_cache: CorpusScan | None = None
    verification_runs: tuple[VerificationRun, ...] = Field(default=(), max_length=MAX_VERIFICATION_RUNS)
    retrieval: RetrievalCheckpoint | None = None

    @property
    def findings(self) -> tuple[Finding, ...]:
        return tuple(finding for run in self.runs for node in run.coverage.invocations for finding in node.findings)

    @property
    def evidence(self) -> tuple[FindingEvidence, ...]:
        return tuple(dict.fromkeys(item for finding in self.findings for item in finding.evidence))

    @property
    def citations(self) -> tuple[EvidenceRef, ...]:
        return tuple(sorted({ref for run in self.runs for ref in run.citations}, key=lambda ref: ref.chunk_id))

    def _coordinated_record(self, run: CheckpointRun) -> SynthesisRecord:
        record = run.synthesis
        if record.information_version >= 3:
            return record
        obligations = tuple(row.obligation for row in run.obligations)
        information = compile_information(self.plan, obligations, version=3)
        if not information or self.plan.intent.objective == "year_over_year":
            return record
        findings = {finding.finding_id: finding for entry in self.runs for node in entry.coverage.invocations
                    for finding in node.findings}
        recorded_ids = {fid for row in run.obligations for fid in row.validated_findings}
        ledger = ObligationLedger(obligations, findings={fid: f for fid, f in findings.items() if fid in recorded_ids},
                                  synthesis_acknowledged=set(record.acknowledged), selected=set(record.selected),
                                  information=information)
        historical_slots = {slot_id(row.slot): row.slot for row in record.information or ()}
        conclusions = []
        for item in record.conclusions:
            bound = tuple(findings[binding.finding_id] for binding in item.bindings)
            current = {assessment.requirement_id: assessment for assessment in item.requirement_assessments}
            assessments = []
            for slot in information:
                assessment = current.get(slot_id(slot))
                if assessment:
                    assessments.append(assessment)
                elif slot.dependencies and not slot.company:
                    for prior in current.values():
                        old = historical_slots.get(prior.requirement_id)
                        if old is None or (
                            old.requirement.kind, old.requirement.subject.casefold(), old.requirement.periods,
                            old.requirement.related, old.requirement.section_id
                        ) != (
                            slot.requirement.kind, slot.requirement.subject.casefold(), slot.requirement.periods,
                            slot.requirement.related, slot.requirement.section_id
                        ):
                            continue
                        migrated = prior.model_copy(update={"requirement_id": slot_id(slot)})
                        if slot.covered(bound, item.statement, (migrated,)):
                            assessments.append(migrated)
                            break
                elif item.disposition != "insufficient_evidence":
                    carried = next((match for finding in bound
                                    if (match := slot.reuse(finding, item.statement)) is not None), None)
                    if carried:
                        assessments.append(carried)
            conclusions.append(item.model_copy(update={"requirement_assessments": tuple(assessments[:8])}))
        return replace(record, conclusions=tuple(conclusions), information=ledger.information_progress(conclusions))

    @property
    def publication(self) -> ResearchPublication:
        """Render original investigator evidence from the saved ledger, including continuations."""
        coordinated = [self._coordinated_record(run) for run in self.runs if run.synthesis is not None]
        if coordinated:
            if (self.plan.intent.objective == "year_over_year" and any(item.information_version >= 3 for item in coordinated)
                    or any(row.slot.requires_relationship for item in coordinated for row in item.information or ())):
                from evidenceroute.research.rlm.comparison import RESOLVED_RELATIONSHIPS
                from evidenceroute.research.rlm.coordination import apply_aggregation_progress
                from evidenceroute.research.rlm.obligations import slot_id
                from evidenceroute.research.rlm.verification_records import relationship_review_id

                record = coordinated[-1]
                relationships = {}
                for item in coordinated:
                    for relationship in item.relationships:
                        old = relationships.get(relationship.result_id)
                        if old is None or old.status not in RESOLVED_RELATIONSHIPS or relationship.status in RESOLVED_RELATIONSHIPS:
                            relationships[relationship.result_id] = relationship
                reviews = {item.target_id: item.status for review in self.verification_runs for item in review.items
                           if item.kind == "relationship" and item.status != "unverified"}
                relationships = {key: item for key, item in relationships.items()
                                 if reviews.get(relationship_review_id(item), "supported") == "supported"}
                slots = tuple(row.slot for row in record.information or ())
                ledger = ObligationLedger((), findings={item.finding_id: item for item in self.findings},
                                          information=slots, relationships=relationships,
                                          admitted_locations={pair for run in self.runs for batch in run.batches
                                                              for pair in batch.partitions or ()}
                                          if record.information_version >= 4 else None)
                eligible = ledger.resolved_relationships()
                aggregates = tuple(item for item in record.aggregates if set(item.members) <= eligible)
                record = replace(
                    record, relationships=tuple(relationships.values()),
                    acknowledged=tuple(sorted({fid for item in coordinated for fid in item.acknowledged})),
                    aggregates=aggregates,
                    information=apply_aggregation_progress(ledger.information_progress(record.conclusions), aggregates),
                )
            elif self.plan.intent.objective == "year_over_year":
                merged: list[Comparison] = []
                for run in self.runs:
                    if run.synthesis is None:
                        for comparison in run.root_comparisons:
                            merge_comparison(merged, comparison)
                for record in coordinated:
                    for comparison in record.comparisons:
                        merge_comparison(merged, comparison)
                comparisons = tuple(merged)
                selected = tuple(sorted({fid for item in comparisons for fid in item.finding_ids}))
                record = SynthesisRecord(selected, selected, comparisons=comparisons) if comparisons else coordinated[-1]
            else:
                record = next((item for item in reversed(coordinated) if any(
                    conclusion.disposition != "insufficient_evidence" for conclusion in item.conclusions)), coordinated[-1])
                targeted = set(self.runs[-1].work_targets or ())
                if self.runs[-1].work_targets is not None:
                    merged = list(record.conclusions)
                    known = {finding.finding_id: finding for finding in self.findings}
                    for earlier in coordinated[:-1]:
                        for conclusion in earlier.conclusions:
                            if conclusion.disposition == "insufficient_evidence":
                                continue
                            ids = {binding.finding_id for binding in conclusion.bindings}
                            locations = {SectionTarget(known[fid].evidence[0].source.document_id,
                                                       known[fid].evidence[0].source.section_id)
                                         for fid in ids if fid in known and known[fid].evidence}
                            if locations & targeted:
                                continue
                            _keep_conclusion(merged, conclusion)
                    if tuple(merged) != record.conclusions:
                        cited = {binding.finding_id for item in merged for binding in item.bindings}
                        record = replace(
                            record, conclusions=tuple(merged),
                            selected=tuple(sorted(set(record.selected) | cited)),
                            acknowledged=tuple(sorted(set(record.acknowledged) | cited)),
                        )
            if record.comparisons or any(item.disposition != "insufficient_evidence" for item in record.conclusions) or all(
                run.synthesis is not None for run in self.runs
            ):
                obligations = next((run.obligations for run in reversed(self.runs) if run.obligations), ())
                required = required_for_answer(self.plan, tuple(row.obligation for row in obligations))
                return publish_coordinated(record, self.findings, self.plan, required=required)
        return publish_research_findings(
            (node for run in self.runs for node in run.coverage.invocations),
            incomplete=self.research_status == "incomplete",
            compact_comparative=any(run.comparative_capture for run in self.runs),
            generic_plan=None if self.scan_terms or (self.discovery and self.plan.intent.objective == "year_over_year")
            else self.plan,
        )

    @property
    def comparisons(self) -> tuple[Comparison, ...]:
        # Key by stable finding identities and assessment content, preserving conflicting assessments.
        return tuple({observation_json(item): item for run in self.runs
                      for item in (*run.root_comparisons, *run.acknowledged_child_comparisons)}.values())

    @property
    def assignments(self) -> tuple[CorpusGroupOutcome, ...]:
        latest: dict[str, CorpusGroupOutcome] = {}
        for run in self.runs:
            selected = set(run.target_companies)
            for group in run.groups:
                if group.ticker not in selected:
                    continue
                previous = latest.get(group.ticker)
                if previous is None or previous.pending_reason is not None or group.pending_reason is None:
                    latest[group.ticker] = group
        return tuple(latest[ticker] for ticker in self.plan.requested_companies)

    @property
    def execution_status(self) -> Literal["finished", "incomplete"]:
        assignments = self.assignments
        latest = self.runs[-1].synthesis
        if latest is not None and latest.stop_reason not in {"finished", "no_evidence"}:
            return "incomplete"
        return "finished" if assignments and all(group.pending_reason is None for group in assignments) else "incomplete"

    @property
    def research_status(self) -> Literal["incomplete", "unverified"]:
        # A focused continuation alone cannot certify multi-run analytical completeness.
        if len(self.runs) != 1:
            return "incomplete"
        run = self.runs[0]
        if run.synthesis is not None and any(row.gap for row in self._coordinated_record(run).information or ()):
            return "incomplete"
        return run.research_status

    @property
    def historical_usage(self) -> CorpusUsage:
        entries = [run.usage for run in self.runs[:-1]]
        if entries and self.interpretation is not None:
            entries.insert(0, self.interpretation.usage)
        return _sum_usage(entries)

    @property
    def current_usage(self) -> CorpusUsage:
        if len(self.runs) == 1 and self.interpretation is not None:
            return _sum_usage((self.interpretation.usage, self.runs[0].usage))
        return self.runs[-1].usage

    @property
    def cumulative_usage(self) -> CorpusUsage:
        return _sum_usage((self.historical_usage, self.current_usage))

    @property
    def verification_usage(self) -> VerificationUsage:
        return VerificationUsage(**{
            field: sum(getattr(run.usage, field) for run in self.verification_runs)
            for field in VerificationUsage.model_fields
        })

    @property
    def combined_usage(self) -> CorpusUsage:
        research, verification = self.cumulative_usage, self.verification_usage
        fields = ("provider_attempts", "reported_tokens", "estimated_tokens", "attempts_with_missing_usage",
                  "attempts_with_missing_estimate", "elapsed_seconds")
        return replace(research, **{field: getattr(research, field) + getattr(verification, field) for field in fields})

    def merged_coverage(self, corpus: CorpusEnvironment) -> ResearchCoverage:
        if corpus.snapshot_identity != self.corpus_identity:
            raise CheckpointError("Checkpoint corpus identity does not match the loaded snapshot.")
        return merge_research_coverage(corpus, self.plan, (run.coverage for run in self.runs))


@dataclass(frozen=True)
class ContinuationPlan:
    groups: tuple[CompanyPartition, ...]
    blocked_companies: tuple[str, ...]


def create_checkpoint(
    corpus: CorpusEnvironment, result: CorpusResearchResult | QuestionResearchResult, *,
    discovery: DiscoverySpec | None = None, scan_terms: tuple[str, ...] = (),
) -> ResearchCheckpoint:
    """Capture settled structured state, including interpretation usage when available."""
    interpretation = None
    if isinstance(result, QuestionResearchResult):
        report = result.interpretation
        if result.research is None:
            raise CheckpointError("A question checkpoint requires a settled research result.")
        counters = {field.name: getattr(result.usage, field.name) - getattr(result.research.usage, field.name)
                    for field in fields(CorpusUsage)}
        interpretation = CheckpointInterpretation(overall_limits=result.limits, limits=result.interpretation_limits,
                                                  charged_tokens=report.charged_tokens, usage=CorpusUsage(**counters))
        discovery = discovery or report.outcome.discovery
        result = result.research
    if result.scan is not None:
        discovery = discovery or result.scan.discovery
        if discovery is None:
            scan_terms = scan_terms or result.scan.terms
    runs = (CheckpointRun.from_result(result, result.plan.requested_companies),)
    checkpoint = ResearchCheckpoint(
        version=checkpoint_version(result.plan, runs), corpus_identity=corpus.snapshot_identity, plan=result.plan,
        runs=runs, interpretation=interpretation,
        discovery=discovery, scan_terms=scan_terms,
        discovery_cache=(_discovery_state(result.scan, result.plan) if result.synthesis is not None
                         and result.synthesis.information_version >= 3 else _complete_scan(result.scan, result.plan))
        if discovery is not None and (result.comparative_capture or result.synthesis is not None) else None,
        retrieval=_retrieval_checkpoint(corpus),
    )
    from evidenceroute.research.rlm.diagnostics import trace_event

    try:
        validate_checkpoint(checkpoint, corpus)
    except CheckpointError as exc:
        trace_event("checkpoint", {"valid": False, "error": str(exc)})
        raise
    trace_event("checkpoint", {
        "valid": True,
        "runs": len(checkpoint.runs),
        "execution_status": checkpoint.execution_status,
    })
    return checkpoint


def _discovery_state(scan: CorpusScan | None, plan: ResearchPlan) -> CorpusScan | None:
    if scan is None or scan.discovery is None:
        return None
    visited = {row.pair for row in scan.sections}
    return replace(scan, unvisited_targets=tuple(pair for pair in plan.resolved_targets if pair not in visited))



def _complete_scan(scan: CorpusScan | None, plan: ResearchPlan) -> CorpusScan | None:
    if (scan is not None and scan.stop_reason is None and not scan.unvisited_targets
            and tuple(row.pair for row in scan.sections) == plan.resolved_targets
            and all(row.inventory_chunks == row.scanned_chunks for row in scan.sections)):
        return scan
    return None


_COLLECTION_GAPS = frozenset({
    "not_retrieved", "not_acknowledged", "no_validated_evidence", "no_responsive_evidence", "unavailable_source",
})


def _effective_obligations(checkpoint: ResearchCheckpoint) -> dict[tuple, ObligationProgress]:
    """Keep a prior selection when a later run did not revisit that source."""
    chosen: dict[tuple, ObligationProgress] = {}
    for run in checkpoint.runs:
        if run.obligations is None:
            continue
        targeted = set(run.work_targets or ())
        for row in run.obligations:
            key = (row.obligation.operand.ticker, row.obligation.operand.filing_year, row.obligation.operand.section_id,
                   row.obligation.operand.period_text)
            locations = set(row.obligation.locations)
            revisited = run.work_targets is None or bool(locations & targeted)
            previous = chosen.get(key)
            if previous and previous.selected_findings and not revisited:
                continue
            chosen[key] = row
    return chosen


def plan_continuation(checkpoint: ResearchCheckpoint, companies: tuple[str, ...] | None = None) -> ContinuationPlan:
    """Choose unresolved collection by default. Synthesis and verification gaps do not reopen sources."""
    plan = checkpoint.plan
    coordinated = next((run for run in reversed(checkpoint.runs) if run.obligations is not None), None)
    if companies is None and coordinated is not None:
        selected = {row.obligation.operand.ticker for row in _effective_obligations(checkpoint).values()
                    if row.gap in _COLLECTION_GAPS and row.obligation.locations}
        selected.update(group.ticker for group in checkpoint.assignments
                        if group.pending_reason not in (None, "not_selected", "no_collection_needed"))
        targeted = set(coordinated.work_targets or ())
        gaps = set()
        for row in checkpoint._coordinated_record(coordinated).information or ():
            if row.gap not in {"no_responsive_evidence", "scope_not_admitted"}:
                continue
            if coordinated.work_targets is not None and not set(row.slot.locations) & targeted:
                continue
            gaps.update(row.slot.locations)
        selected.update(group.ticker for group in plan.groups if gaps.intersection(group.targets))
        if coordinated.synthesis.information_version >= 6:
            selected.update(row.slot.company for row in coordinated.synthesis.information or ()
                            if row.slot.requires_relationship and row.slot.company and row.gap)
        elif plan.intent.objective == "year_over_year" and coordinated.synthesis.information_version >= 3:
            from evidenceroute.research.rlm.comparison import RESOLVED_RELATIONSHIPS

            settled = {item.requirement_id for run in checkpoint.runs if run.synthesis for item in run.synthesis.relationships
                       if item.status in RESOLVED_RELATIONSHIPS}
            selected.update(row.slot.company for row in coordinated.synthesis.information or ()
                            if row.slot.company and slot_id(row.slot) not in settled)
        if checkpoint.discovery_cache is not None and plan.intent.comprehensive:
            unfinished = set(checkpoint.discovery_cache.unvisited_targets)
            unfinished.update(row.pair for row in checkpoint.discovery_cache.sections if row.next_offset is not None)
            selected.update(group.ticker for group in plan.groups if unfinished.intersection(group.targets))
    elif companies is None:
        completed = {group.ticker for run in checkpoint.runs if run.comparative_capture
                     for group in run.groups if group.outcome and group.outcome.assignment_status == "completed"}
        selected = {group.ticker for group in checkpoint.assignments if group.pending_reason is not None} - completed
    else:
        selected = set(companies)
        if len(selected) != len(companies) or not selected.issubset(plan.requested_companies):
            raise CheckpointError("Select unique companies from the original research plan.")
    resolvable = {group.ticker for group in plan.groups if group.targets}
    blocked = {row.company for row in plan.missing_requirements
               if coordinated is None or row.company not in resolvable}
    return ContinuationPlan(tuple(group for group in plan.groups if group.ticker in selected - blocked and group.targets),
                            tuple(sorted(selected & blocked)))


def _retrieval_checkpoint(corpus: CorpusEnvironment) -> RetrievalCheckpoint:
    identity = corpus.prepare_retrieval()
    return RetrievalCheckpoint(
        mode=identity.mode, embedding_model=identity.embedding_model, index_path=identity.index_path,
        index_identity=identity.index_identity, index_reused=identity.index_reused,
        reranking_mode=identity.reranking_mode, candidate_k=identity.candidate_k,
        initialization_seconds=identity.initialization_seconds, reranker_model_id=identity.reranker_model_id,
        reranker_initialization_seconds=identity.reranker_initialization_seconds,
        reranking_telemetry=corpus.reranking_telemetry,
    )


def _require_same_retrieval(checkpoint: ResearchCheckpoint, corpus: CorpusEnvironment) -> None:
    recorded = checkpoint.retrieval
    if recorded is None:
        if corpus.retrieval_mode != "lexical":
            raise CheckpointError(
                "This checkpoint has no retrieval configuration and cannot continue with hybrid retrieval."
            )
        return
    if recorded.mode != corpus.retrieval_mode:
        raise CheckpointError("Continuation retrieval mode differs from the checkpoint.")
    mode = "cross-encoder" if corpus.retrieval.rerank else "none"
    if recorded.reranking_mode != mode:
        raise CheckpointError("Continuation reranking mode differs from the checkpoint.")
    if recorded.mode == "hybrid" and recorded.candidate_k != corpus.retrieval.candidate_k:
        raise CheckpointError("Continuation candidate depth differs from the checkpoint.")
    current = corpus.prepare_retrieval()
    if recorded.reranker_model_id != current.reranker_model_id:
        raise CheckpointError("Continuation reranker model identity differs from the checkpoint.")
    if recorded.mode == "hybrid" and (
        recorded.embedding_model != current.embedding_model or recorded.index_identity != current.index_identity
    ):
        raise CheckpointError("Continuation embedding model or index identity differs from the checkpoint.")


def continue_research(
    checkpoint: ResearchCheckpoint, runner: RecursiveResearch, *, limits: CorpusLimits,
    companies: tuple[str, ...] | None = None, goal: str | None = None, max_groups: int = 2,
) -> ResearchCheckpoint:
    """Run one authorized continuation and append its settled usage and accepted state."""
    validate_checkpoint(checkpoint, runner.corpus)
    _require_same_retrieval(checkpoint, runner.corpus)
    selection = plan_continuation(checkpoint, companies)
    if goal is not None and (not isinstance(goal, str) or not goal.strip() or len(goal) > 750):
        raise CheckpointError("Continuation goal must be nonblank and at most 750 characters.")
    if not selection.groups:
        return checkpoint
    if len(checkpoint.runs) >= MAX_CHECKPOINT_RUNS:
        raise CheckpointError("Checkpoint run history limit reached.")
    runner = copy(runner)
    runner._prior_findings = checkpoint.findings
    if goal:
        runner.child_guidance = "\n".join(filter(None, (runner.child_guidance, f"Continuation goal: {goal}")))
    targets = tuple(group.ticker for group in selection.groups)
    runner.legacy_planned_execution = checkpoint.version < 6 and runner.legacy_planned_execution
    latest = checkpoint.runs[-1].obligations
    locations = None
    if latest is not None and companies is None and checkpoint.plan.intent.objective != "year_over_year":
        scope = {pair for group in selection.groups for pair in group.targets}
        record = checkpoint._coordinated_record(checkpoint.runs[-1])
        ledger = ObligationLedger(tuple(row.obligation for row in latest))
        ledger.retain(checkpoint.findings)
        gaps = [pair for row in record.information or () if row.gap in {"no_responsive_evidence", "scope_not_admitted"}
                for pair in ledger.next_locations(row.slot) if pair in scope]
        if checkpoint.discovery_cache is not None and checkpoint.plan.intent.comprehensive:
            gaps.extend(pair for pair in checkpoint.discovery_cache.unvisited_targets if pair in scope)
            gaps.extend(row.pair for row in checkpoint.discovery_cache.sections
                        if row.next_offset is not None and row.pair in scope)
        locations = tuple(dict.fromkeys([*gaps, *(pair for row in latest for pair in row.obligation.locations
                                                  if not row.validated_findings and pair in scope)]))
    result = execute_corpus_research(
        checkpoint.plan, runner, limits=limits, max_groups=max_groups, discovery=checkpoint.discovery,
        scan_terms=checkpoint.scan_terms or None, root_guidance=goal, _target_companies=targets,
        _cached_scan=checkpoint.discovery_cache, _recover_evidence=True, _target_locations=locations,
    )
    runs = (*checkpoint.runs, CheckpointRun.from_result(result, targets))
    updated = checkpoint.model_copy(update={
        "version": checkpoint_version(checkpoint.plan, runs, bool(checkpoint.verification_runs)),
        "runs": runs,
        "discovery_cache": ((_discovery_state(result.scan, checkpoint.plan) or checkpoint.discovery_cache)
                            if checkpoint_version(checkpoint.plan, runs, bool(checkpoint.verification_runs)) >= 8
                            else checkpoint.discovery_cache),
        "retrieval": _retrieval_checkpoint(runner.corpus),
    })
    validate_checkpoint(updated, runner.corpus)
    return updated


def _unique_object(pairs: list[tuple[str, object]]) -> dict:
    properties = dict(pairs)
    if len(properties) != len(pairs):
        raise CheckpointError("Checkpoint JSON contains duplicate keys.")
    return properties


def _reject_nonfinite(_: str) -> None:
    raise CheckpointError("Checkpoint JSON contains a nonfinite number.")


def _decode_checkpoint(payload: bytes) -> ResearchCheckpoint:
    if len(payload) > MAX_CHECKPOINT_BYTES:
        raise CheckpointError("Checkpoint exceeds the input size limit.")
    try:
        data = json.loads(payload.decode("utf-8"), object_pairs_hook=_unique_object, parse_constant=_reject_nonfinite)
    except CheckpointError:
        raise
    except (ValueError, RecursionError):
        raise CheckpointError("Malformed checkpoint JSON.") from None
    if not isinstance(data, dict) or type(data.get("version")) is not int:
        raise CheckpointError("Checkpoint schema version is missing or invalid.")
    if data["version"] not in CHECKPOINT_VERSIONS:
        raise CheckpointError("Unsupported checkpoint schema version.")
    del data
    try:
        return ResearchCheckpoint.model_validate_json(payload, strict=True)
    except (ValidationError, RecursionError, ValueError):
        raise CheckpointError("Checkpoint does not match its schema.") from None


def load_checkpoint(path: Path | str, corpus: CorpusEnvironment) -> ResearchCheckpoint:
    """Read a bounded UTF-8 JSON file and validate it against the canonical corpus."""
    descriptor = os.open(path, os.O_RDONLY | getattr(os, "O_NONBLOCK", 0))
    try:
        if not stat.S_ISREG(os.fstat(descriptor).st_mode):
            raise CheckpointError("Checkpoint must be a regular file.")
        with os.fdopen(descriptor, "rb", closefd=False) as source:
            checkpoint = _decode_checkpoint(source.read(MAX_CHECKPOINT_BYTES + 1))
    finally:
        os.close(descriptor)
    validate_checkpoint(checkpoint, corpus)
    return checkpoint


def save_checkpoint(path: Path | str, checkpoint: ResearchCheckpoint) -> None:
    """Write one checkpoint atomically using a same-directory, private temporary file."""
    target = Path(path)
    if checkpoint.version != checkpoint_version(checkpoint.plan, checkpoint.runs, bool(checkpoint.verification_runs)):
        raise CheckpointError("Checkpoint version differs from its recorded history.")
    exclude = {} if checkpoint.verification_runs else {"verification_runs": True}
    if checkpoint.version < 4:
        exclude["plan"] = {"intent": {"required_operands"}}
        outcome = {"invocation": {"required_operands"}, "conclusions": True,
                   "withheld_conclusions": True, "acknowledged_local_finding_ids": True}
        exclude["runs"] = {"__all__": {"coverage": {"invocations": {"__all__": outcome}}}}
    if checkpoint.version < 5:
        exclude.setdefault("plan", {})["additional_locations"] = True
        exclude.setdefault("runs", {}).setdefault("__all__", {}).setdefault("coverage", {})["optional_targets"] = True
    if checkpoint.discovery_cache is None:
        exclude["discovery_cache"] = True
    if checkpoint.retrieval is None:
        exclude["retrieval"] = True
    if checkpoint.version < 6:
        exclude.setdefault("runs", {}).setdefault("__all__", {}).update({
            "obligations": True, "synthesis": True, "synthesis_usage": True, "work_targets": True,
            "batches": {"__all__": {"partitions"}},
        })
    payload = checkpoint.model_dump_json(exclude=exclude).encode("utf-8")
    _decode_checkpoint(payload)
    temporary = None
    try:
        with NamedTemporaryFile(mode="wb", dir=target.parent, prefix=f".{target.name}.", suffix=".tmp",
                                delete=False) as pending:
            temporary = Path(pending.name)
            pending.write(payload)
            pending.flush()
            os.fsync(pending.fileno())
        os.replace(temporary, target)
        temporary = None
        if os.name == "posix":
            directory = os.open(target.parent, os.O_RDONLY | os.O_DIRECTORY)
            try:
                os.fsync(directory)
            finally:
                os.close(directory)
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)
