"""Check durable research state against scope, canonical evidence and recorded delivery."""

from __future__ import annotations

import math

import re
from collections import defaultdict
from dataclasses import fields
from math import isfinite
from typing import TYPE_CHECKING

from evidenceroute.research.rlm.budget import BudgetUsage
from evidenceroute.research.rlm.comparison import Comparison, ResolvedReferenceAssessment
from evidenceroute.research.rlm.corpus_research import CorpusUsage
from evidenceroute.research.rlm.coverage import SectionTarget
from evidenceroute.research.rlm.environment import CorpusEnvironment
from evidenceroute.research.rlm.findings import MAX_FINDINGS, Finding, FindingEvidence, evidence_passages, unsupported_amount
from evidenceroute.research.rlm.planning import ResearchPlan, resolve_research_plan
from evidenceroute.research.rlm.research_coverage import InvocationOutcome, _Access, _target_coverage
from evidenceroute.research.rlm.synthesis import conclusion_base_statement, validate_conclusion
from evidenceroute.research.rlm.spans import passage_spans
from evidenceroute.research.rlm.tools import EvidenceRef
from evidenceroute.research.rlm.verification_records import comparison_id, relationship_review_id, validate_review_evidence
from evidenceroute.schemas import Chunk

if TYPE_CHECKING:
    from evidenceroute.research.rlm.checkpoint import CheckpointRun, ResearchCheckpoint

CHECKPOINT_VERSIONS = (1, 2, 3, 4, 5, 6, 7, 8)


def checkpoint_version(plan: ResearchPlan, runs: tuple[CheckpointRun, ...], verified: bool = False) -> int:
    if any(run.synthesis is not None and run.synthesis.information_version >= 3 for run in runs):
        return 8
    if any(run.synthesis is not None and run.synthesis.information is not None for run in runs):
        return 7
    if any(run.synthesis is not None for run in runs):
        return 6
    if plan.additional_locations is not None:
        return 5
    if plan.intent.required_operands or any(
        node.conclusions or node.withheld_conclusions for run in runs for node in run.coverage.invocations
    ):
        return 4
    return 3 if any(run.comparative_capture for run in runs) else 2 if verified else 1


class CheckpointError(ValueError):
    """A checkpoint is incompatible, malformed or internally inconsistent."""


def _require(condition: object, message: str) -> None:
    if not condition:
        raise CheckpointError(message)


class _CanonicalEvidence:
    def __init__(self, corpus: CorpusEnvironment):
        self.corpus = corpus
        self._chunks: dict[str, Chunk] = {}
        self._spans: dict[str, dict[str, tuple[int, int]]] = {}

    def chunk(self, chunk_id: str, scope: set[SectionTarget]) -> Chunk:
        chunk = self._chunks.get(chunk_id)
        if chunk is None:
            try:
                chunk = self.corpus.get_chunk(chunk_id)
            except KeyError:
                raise CheckpointError("Checkpoint references an unknown chunk.") from None
            self._chunks[chunk_id] = chunk
        _require(SectionTarget(chunk.document_id, chunk.section_id) in scope,
                 "Checkpoint chunk lies outside its authorized scope.")
        return chunk

    def span(self, chunk: Chunk, span_id: str) -> str:
        if chunk.chunk_id not in self._spans:
            self._spans[chunk.chunk_id] = passage_spans(chunk.text)
        bounds = self._spans[chunk.chunk_id].get(span_id)
        if bounds is None:
            raise CheckpointError("Checkpoint references a stale or unknown span.")
        return chunk.text[slice(*bounds)]

    def finding(self, finding: Finding, scope: set[SectionTarget]) -> None:
        _require(
            1 <= len(finding.evidence) <= 3 and len(set(finding.evidence)) == len(finding.evidence)
            and 0 < len(finding.claim.strip()) <= 700
            and all(note is None or len(note) <= 400 for note in (finding.uncertainty, finding.conflict)),
            "Checkpoint finding has an invalid claim or evidence shape.",
        )
        targets = set()
        for item in finding.evidence:
            chunk = self.chunk(item.source.chunk_id, scope)
            _require(item.source == EvidenceRef.from_chunk(chunk) and finding.company_name == chunk.company_name,
                     "Checkpoint finding metadata differs from its canonical source.")
            valid_quote = (item.quote == self.span(chunk, item.span_id) if item.span_id is not None
                           else 0 < len(item.quote) <= 500 and bool(item.quote.strip()) and item.quote in chunk.text)
            _require(valid_quote, "Checkpoint finding excerpt differs from canonical text.")
            targets.add(SectionTarget(chunk.document_id, chunk.section_id))
        _require(len(targets) == 1, "Checkpoint finding spans multiple filing sections.")


def _validate_usage(usage: CorpusUsage | BudgetUsage) -> None:
    for field in fields(usage):
        value = getattr(usage, field.name)
        _require(value >= 0 and (not isinstance(value, float) or isfinite(value)), "Checkpoint has invalid usage counters.")
    _require(usage.finding_submission_attempts <= usage.corpus_attempts
             and usage.attempts_with_missing_usage <= usage.provider_attempts,
             "Checkpoint has inconsistent usage counters.")
    if isinstance(usage, BudgetUsage):
        _require(usage.investigation_provider_attempts + usage.finalization_provider_attempts == usage.provider_attempts,
                 "Checkpoint provider phase counts differ from total attempts.")
    else:
        _require(usage.attempts_with_missing_estimate <= usage.provider_attempts, "Checkpoint has invalid estimate counters.")


def _validate_budget(run: CheckpointRun) -> None:
    _validate_usage(run.usage)
    _require(len(run.batches) <= run.limits.max_batches, "Checkpoint exceeds its authorized batch allowance.")
    for index, batch in enumerate(run.batches, 1):
        _require(batch.number == index and bool(batch.companies), "Checkpoint batch numbering or scope is invalid.")
        _validate_usage(batch.usage)
    for field in ("provider_attempts", "reported_tokens", "corpus_attempts", "partition_assignments",
                  "delegated_invocations", "attempts_with_missing_usage", "finding_submission_attempts"):
        extra = getattr(run.synthesis_usage, field) if run.synthesis_usage else 0
        _require(getattr(run.usage, field) == sum(getattr(batch.usage, field) for batch in run.batches) + extra,
                 "Checkpoint batch usage differs from run usage.")
    if run.synthesis_usage:
        _validate_usage(run.synthesis_usage)
        _require(run.synthesis_usage.corpus_attempts <= 2
                 and not run.synthesis_usage.delegated_invocations
                 and not run.synthesis_usage.partition_assignments,
                 "Synthesis recorded unauthorized corpus work.")
    limits = run.limits
    _require(run.usage.provider_attempts <= limits.max_provider_attempts
             and run.usage.corpus_attempts <= limits.max_corpus_attempts
             and run.usage.delegated_invocations <= limits.max_delegations
             and run.usage.partition_assignments <= limits.max_partitions
             and run.usage.lexical_chunks_scanned <= limits.max_scan_chunks
             and (limits.max_scan_pages is None or run.usage.lexical_pages_read <= limits.max_scan_pages)
             and run.usage.semantic_discovery_queries <= (
                 limits.max_semantic_queries if limits.max_semantic_queries is not None else
                 (limits.max_scan_pages if limits.max_scan_pages is not None else limits.max_scan_chunks) // 3
             ),
             "Checkpoint usage exceeds an authorized hard limit.")


def _record_delivered(finding: Finding, access: dict[SectionTarget, _Access], used: bool) -> None:
    for item in finding.evidence:
        source = item.source
        seen = access[SectionTarget(source.document_id, source.section_id)]
        seen.acknowledged.add(finding.finding_id)
        seen.excerpts.add(source.chunk_id)
        if item.span_id is not None:
            seen.spans.add((source.chunk_id, item.span_id))
        if used:
            seen.used.add(finding.finding_id)


def _has_evidence(item: FindingEvidence, node: InvocationOutcome, excerpts: tuple[FindingEvidence, ...]) -> bool:
    chunk = item.source.chunk_id
    if chunk in node.whole_chunk_ids:
        return True
    if item.span_id is not None:
        return ((chunk, item.span_id) in node.direct_span_ids
                or any(other.source.chunk_id == chunk and other.span_id == item.span_id for other in excerpts))
    return any(other.source.chunk_id == chunk and item.quote in other.quote for other in excerpts)


def _validate_coverage(
    run: CheckpointRun, plan: ResearchPlan, canonical: _CanonicalEvidence, previous: dict[str, Finding],
) -> tuple[dict[str, InvocationOutcome], dict[str, Finding]]:
    coverage = run.coverage
    _require(tuple(row.pair for row in coverage.targets) == plan.resolved_targets
             and coverage.missing_requirements == plan.missing_requirements
             and coverage.optional_targets == plan.optional_targets,
             "Checkpoint coverage differs from the original plan denominator.")
    nodes = {node.invocation.invocation_id: node for node in coverage.invocations}
    _require(len(nodes) == len(coverage.invocations), "Checkpoint contains duplicate invocation IDs.")
    _require(all(invocation_id in nodes for invocation_id, _ in coverage.rejected_delegations),
             "Checkpoint rejected-delegation history references an unknown invocation.")
    access = {pair: _Access() for pair in plan.resolved_targets}
    authorized = set(run.work_targets) if run.work_targets is not None else set(plan.resolved_targets)
    groups = {group.ticker: tuple(pair for pair in group.targets if pair in authorized) for group in plan.groups}
    batches = {batch.number: batch for batch in run.batches}
    roots = {}
    children = defaultdict(list)
    findings = {}
    admitted: set[SectionTarget] = set()

    for invocation_id, node in nodes.items():
        inv = node.invocation
        match = re.fullmatch(rf"{run.run_id}\.batch-([1-9][0-9]{{0,8}})\.(root|child-[1-9][0-9]{{0,8}})", invocation_id)
        _require(match is not None, "Checkpoint invocation ID lies outside its run namespace.")
        batch = batches.get(int(match.group(1)))
        _require(batch is not None and batch.stop_reason != "batch_error", "Checkpoint invocation has no executed batch.")
        scope = set(inv.partitions or ())
        permitted = {pair for ticker in batch.companies for pair in groups[ticker]}
        batch_scope = set(batch.partitions) if batch.partitions is not None else permitted
        _require(batch_scope.issubset(permitted), "Checkpoint batch partitions exceed their authorized scope.")
        _require(bool(scope) and len(scope) == len(inv.partitions) and scope.issubset(batch_scope),
                 "Checkpoint invocation scope differs from its authorized batch.")
        if inv.parent_id is None:
            _require(match.group(2) == "root" and inv.depth == 0 and scope == batch_scope
                     and node.stop_reason == batch.stop_reason and not node.parent_acknowledged
                     and inv.question.startswith(f"{plan.intent.question}\nObjective: {plan.intent.objective}. Topic: {plan.intent.topic}\n"),
                     "Checkpoint root does not match its scheduled batch.")
            roots[batch.number] = node
            admitted.update(scope)
        else:
            parent = nodes.get(inv.parent_id)
            if inv.recovery_slot_id is not None:
                _require(run.synthesis is not None and run.synthesis.information_version >= 6
                         and run.synthesis.information is not None,
                         "Checkpoint recovery is missing its compiled requirement graph.")
            _require(parent is not None and match.group(2) != "root"
                     and inv.parent_id.startswith(f"{run.run_id}.batch-{batch.number}.")
                     and inv.run_id == parent.invocation.run_id and inv.depth == parent.invocation.depth + 1
                     and scope.issubset(parent.invocation.partitions or ())
                     and (inv.depth == 1 or inv.recovery_slot_id or scope != set(parent.invocation.partitions or ())),
                     "Checkpoint child authorization is inconsistent with its parent.")
            if inv.depth == 1:
                _require(any(scope == set(groups[ticker]).intersection(batch_scope) for ticker in batch.companies),
                         "Checkpoint initial child must match an authorized whole company group.")
            children[inv.parent_id].append(node)
            for pair in scope:
                access[pair].assigned.append(invocation_id)
        if node.stop_reason != "finished":
            for pair in scope:
                access[pair].failed.append(invocation_id)
        _require(len(node.findings) <= MAX_FINDINGS, "Checkpoint invocation exceeds its finding limit.")
        for index, finding in enumerate(node.findings, 1):
            _require(finding.finding_id == f"{invocation_id}:finding-{index}" and finding.finding_id not in previous,
                     "Checkpoint finding ID is inconsistent with its originating invocation.")
            canonical.finding(finding, scope)
            findings[finding.finding_id] = finding
            pair = SectionTarget(finding.evidence[0].source.document_id, finding.evidence[0].source.section_id)
            access[pair].generated.add(finding.finding_id)

        for chunk_id in node.whole_chunk_ids:
            chunk = canonical.chunk(chunk_id, scope)
            access[SectionTarget(chunk.document_id, chunk.section_id)].chunks.add(chunk_id)
        _require({(chunk_id, span_id) for _, chunk_id, span_id in node.reviewed_nonresponsive_spans}
                 .issubset(node.direct_span_ids)
                 and len(set(node.reviewed_nonresponsive_spans)) == len(node.reviewed_nonresponsive_spans),
                 "Investigator assessment refers to evidence outside its delivered spans.")
        for chunk_id, span_id in node.direct_span_ids:
            chunk = canonical.chunk(chunk_id, scope)
            canonical.span(chunk, span_id)
            seen = access[SectionTarget(chunk.document_id, chunk.section_id)]
            seen.direct_spans.add(chunk_id)
            seen.spans.add((chunk_id, span_id))
        for window in node.section_windows:
            _require(window.pair in scope, "Checkpoint coverage window lies outside its authorized scope.")
            meta = canonical.corpus.get_section(window.pair.document_id, window.pair.section_id, limit=1).metadata
            _require(0 <= window.start < window.end <= meta.char_count, "Checkpoint coverage window is out of bounds.")
            access[window.pair].ranges.append((window.start, window.end))

    _require(set(roots) == {batch.number for batch in run.batches if batch.stop_reason != "batch_error"},
             "Checkpoint is missing an executed root.")
    known = previous | findings
    for invocation_id, node in nodes.items():
        inv = node.invocation
        own = {item.finding_id for item in node.findings}
        available = set(node.acknowledged_prior_finding_ids)
        _require(available.issubset(previous), "Checkpoint references a prior finding outside earlier runs.")
        scope = set(inv.partitions)
        for fid in available:
            canonical.finding(previous[fid], scope)
            _record_delivered(previous[fid], access, fid in node.used_finding_ids)
        available.update(fid for child in children[invocation_id] for fid in child.findings_acknowledged_by_parent)
        _require(available.issubset(known) and set(node.used_finding_ids).issubset(available),
                 "Checkpoint references a finding without recorded delivery.")
        inherited = set(node.selected_inherited_finding_ids)
        _require(inherited.issubset(node.used_finding_ids) and set(node.selected_local_finding_ids).issubset(own)
                 and (node.stop_reason == "finished" or not (
                     inherited or node.selected_local_finding_ids or node.used_finding_ids or node.cited_chunk_ids)),
                 "Checkpoint terminal selection is inconsistent with its invocation.")
        _require(inv.required_operands == (plan.intent.required_operands if inv.parent_id is None else ()),
                 "Checkpoint required operands differ from the original plan.")
        receipts = set(node.acknowledged_local_finding_ids)
        _require(receipts.issubset(own) and (not receipts or node.conclusions), "Invalid local conclusion receipts.")
        if node.conclusions or node.withheld_conclusions:
            _require(inv.parent_id is None and node.stop_reason == "finished" and not run.comparative_capture
                     and len(node.conclusions) <= 3, "Checkpoint conclusion has no eligible finished root.")
            selected = {fid: known[fid] for fid in inherited | (set(node.selected_local_finding_ids) & receipts)}
            for record in node.conclusions:
                try:
                    # Older ledgers retain investigator statements for inspection.
                    # Publication applies the current assertion guard.
                    validate_conclusion(record, selected, inv.required_operands, inv.partitions, check_assertions=False)
                except ValueError as exc:
                    raise CheckpointError(f"Invalid checkpoint conclusion: {exc}") from exc
                _require(all(item.source.chunk_id in node.cited_chunk_ids for binding in record.bindings
                             for item in selected[binding.finding_id].evidence), "Missing conclusion citation.")
        expected_forwarded = inherited if inv.parent_id is not None else set()
        _require(len(node.forwarded_findings) == len(expected_forwarded)
                 and {item.finding_id for item in node.forwarded_findings} == expected_forwarded
                 and all(known[item.finding_id] == item for item in node.forwarded_findings),
                 "Checkpoint forwarded finding differs from the retained record.")
        delivered = set(node.findings_acknowledged_by_parent)
        _require(delivered.issubset(own | expected_forwarded)
                 and (not delivered or inv.parent_id is not None and node.parent_acknowledged),
                 "Checkpoint child acknowledgement is inconsistent with its retained findings.")
        if delivered:
            used = nodes[inv.parent_id].used_finding_ids
            for fid in delivered:
                _record_delivered(known[fid], access, fid in used)
        excerpts = tuple(item for fid in available for item in known[fid].evidence)
        for finding in node.findings:
            _require(all(_has_evidence(item, node, excerpts) for item in finding.evidence),
                     "Checkpoint finding lacks recorded evidence access in its originating invocation.")
        citation_ids = set(node.whole_chunk_ids) | {chunk_id for chunk_id, _ in node.direct_span_ids}
        citation_ids.update(item.source.chunk_id for fid in node.used_finding_ids for item in known[fid].evidence)
        _require(set(node.cited_chunk_ids).issubset(citation_ids),
                 "Checkpoint citation lacks recorded evidence access in its invocation.")

    for row in coverage.targets:
        for chunk_id in row.discovered_chunk_ids:
            canonical.chunk(chunk_id, {row.pair})
            access[row.pair].discovered.add(chunk_id)
    _require(coverage.targets == _target_coverage(canonical.corpus, access, admitted),
             "Checkpoint coverage summary differs from its access records.")
    return nodes, findings


def _validate_results(run: CheckpointRun, plan: ResearchPlan, canonical: _CanonicalEvidence,
                      nodes: dict[str, InvocationOutcome], known: dict[str, Finding]) -> None:
    cited = {chunk_id for node in nodes.values() if node.invocation.parent_id is None for chunk_id in node.cited_chunk_ids}
    if run.synthesis is not None:
        _validate_coordinated(run, plan, canonical, known)
        cited.update(item.source.chunk_id for fid in run.synthesis.selected for item in known[fid].evidence)
    scope = set(plan.resolved_targets)
    refs = tuple(EvidenceRef.from_chunk(canonical.chunk(chunk_id, scope)) for chunk_id in sorted(cited))
    _require(run.citations == refs, "Checkpoint citations differ from the recorded root selections.")

    years = tuple(sorted(set(plan.intent.fiscal_years)))
    selected = set(run.target_companies)
    root_selections = [set(node.selected_local_finding_ids) | set(node.selected_inherited_finding_ids)
                       for node in nodes.values() if node.invocation.depth == 0 and node.stop_reason == "finished"]
    child_selections = [set(node.findings_acknowledged_by_parent)
                        for node in nodes.values() if node.invocation.depth == 1 and node.stop_reason == "finished"]
    if run.synthesis is not None:
        root_selections.append(set(run.synthesis.selected))
        _require(run.root_comparisons == run.synthesis.comparisons, "Synthesis comparisons differ from the research report.")
    for comparisons, permitted in ((run.root_comparisons, root_selections),
                                    (run.acknowledged_child_comparisons, child_selections)):
        for comparison in comparisons:
            _validate_comparison(comparison, plan.intent.objective, selected, years, known, permitted)

    _validate_assignments(run, plan, nodes, selected)


def _validate_coordinated(run, plan, canonical, known: dict[str, Finding]) -> None:
    from evidenceroute.research.rlm.coordination import _AGGREGATION_LEAVES, aggregation_jobs, apply_aggregation_progress
    from evidenceroute.research.rlm.obligations import ObligationLedger, compile_information, compile_obligations, required_for_answer, slot_id

    record = run.synthesis
    scope = set(plan.resolved_targets)
    _require(len(set(run.work_targets)) == len(run.work_targets)
             and set(run.work_targets).issubset({pair for group in plan.groups if group.ticker in run.target_companies
                                                 for pair in group.targets}),
             "Checkpoint work targets exceed authorized scope.")
    _require(tuple(row.obligation for row in run.obligations) == compile_obligations(plan, canonical.corpus, version=record.information_version),
             "Checkpoint source obligations differ from its canonical plan.")
    acknowledged, selected = set(record.acknowledged), set(record.selected)
    _require(len(acknowledged) == len(record.acknowledged) and len(selected) == len(record.selected)
             and selected.issubset(acknowledged) and acknowledged.issubset(known),
             "Synthesis selection lacks acknowledged canonical evidence.")
    attempted_packets = [packet for packet in record.packets if packet.finding_ids]
    _require(not attempted_packets or run.synthesis_usage is not None
             and len(attempted_packets) <= run.synthesis_usage.model_decisions,
             "Synthesis packet has no recorded decision.")
    for fid in acknowledged:
        canonical.finding(known[fid], scope)
    expected = {binding.finding_id for item in record.conclusions for binding in item.bindings}
    expected.update(fid for item in record.comparisons for fid in item.finding_ids)
    if record.information_version >= 6:
        expected.update(fid for item in record.relationships for fid in item.finding_ids)
    _require(selected == expected, "Synthesis selected findings differ from its answer records.")
    packet_sets = [set(packet.finding_ids) for packet in record.packets if packet.acknowledged]
    _require(all((bool(packet.finding_ids) or record.information_version >= 3 and not packet.acknowledged)
                 and len(packet.finding_ids) <= 32 and set(packet.finding_ids).issubset(known)
                 and len(set(packet.finding_ids)) == len(packet.finding_ids) for packet in record.packets)
             and acknowledged == set().union(*packet_sets),
             "Synthesis acknowledgement differs from the captured packets.")
    _require(all(any(set(comparison.finding_ids).issubset(packet) for packet in packet_sets)
                 for comparison in record.comparisons),
             "Comparison cites evidence outside its synthesis packet.")
    required = required_for_answer(plan, tuple(row.obligation for row in run.obligations))
    for conclusion in record.conclusions:
        _require(plan.intent.objective == "review" or record.information_version >= 3,
                 "Generic synthesis requires a review or scoped comparison plan.")
        bound = {binding.finding_id for binding in conclusion.bindings}
        abstains = (not bound and conclusion.disposition == "insufficient_evidence"
                    and conclusion.difference is None and not conclusion.requirement_assessments)
        _require(abstains or bool(bound) and any(bound <= packet for packet in packet_sets),
                 "Conclusion cites evidence outside its synthesis packet.")
        try:
            validate_conclusion(conclusion, {fid: known[fid] for fid in acknowledged},
                                required if conclusion.disposition == "answered" else (), tuple(scope))
        except ValueError as exc:
            raise CheckpointError(f"Invalid coordinated conclusion: {exc}") from exc
    _require(not record.assessed_information or record.information is not None,
             "Checkpoint omits assessed information progress.")
    if record.information is not None:
        obligations = tuple(row.obligation for row in run.obligations)
        information = compile_information(plan, obligations, legacy=record.information_version == 1, version=record.information_version)
        by_slot_id = {slot_id(slot): slot for slot in information}
        for node in run.coverage.invocations:
            inv = node.invocation
            if inv.recovery_slot_id is not None:
                slot = by_slot_id.get(inv.recovery_slot_id)
                _require(record.information_version >= 6 and inv.depth == 2 and len(inv.partitions or ()) == 1
                         and slot is not None and set(inv.partitions) <= set(slot.locations),
                         "Checkpoint focused recovery exceeds its compiled requirement scope.")
        relationships = {item.result_id: item for item in record.relationships}
        _require(len(relationships) == len(record.relationships), "Duplicate company relationship.")
        if relationships:
            from evidenceroute.research.rlm.comparison import validate_company_relationship

            slots_by_id = {slot_id(slot): slot for slot in information if slot.company or slot.requires_relationship}
            for item in relationships.values():
                slot = slots_by_id.get(item.requirement_id)
                _require(slot is not None and (item.company in run.target_companies or
                                              slot.requires_relationship and item.company is None),
                         "Company relationship lies outside its authorized scope.")
                nodes = [node for node in run.coverage.invocations if node.invocation.parent_id is not None
                         and set(slot.locations).intersection(node.invocation.partitions or ())]
                if slot.requires_relationship:
                    available = {finding.finding_id for node in nodes for finding in node.findings}
                    available.update(fid for node in nodes for fid in node.acknowledged_prior_finding_ids)
                    reviewed = {entry for node in nodes for entry in node.reviewed_nonresponsive_spans}
                    _require(set(item.finding_ids) <= available
                             and (not item.finding_ids or any(set(item.finding_ids) <= packet for packet in packet_sets))
                             and {(item.requirement_id, row.chunk_id, row.span_id) for row in item.reviewed} <= reviewed,
                             "Relationship proof lacks acknowledged investigator evidence.")
                else:
                    _require(any(set(item.finding_ids) <= (
                                 {finding.finding_id for finding in node.findings} | set(node.acknowledged_prior_finding_ids)
                             )
                             and {(item.requirement_id, row.chunk_id, row.span_id)
                                  for row in item.reviewed} <= set(node.reviewed_nonresponsive_spans)
                             for node in nodes), "Company relationship lacks investigator evidence.")
                try:
                    validate_company_relationship(item, slot, known, canonical.corpus,
                        dependencies=tuple(dep for dep in information if slot_id(dep) in slot.dependencies))
                except ValueError as exc:
                    raise CheckpointError(f"Invalid company relationship: {exc}") from exc
        ledger = ObligationLedger(obligations, findings=known, synthesis_acknowledged=acknowledged,
                                  selected=selected, information=information, relationships=relationships,
                                  admitted_locations={pair for batch in run.batches for pair in batch.partitions or ()}
                                  if record.information_version >= 4 else None)
        jobs = {result_id: (slot_id(slot), inputs, members)
                for slot, result_id, inputs, members in aggregation_jobs(information)}
        reductions = {}
        provider_reductions = 0
        outcomes = defaultdict(list)
        for item in relationships.values():
            outcomes[item.requirement_id].append(item)
        settled = ledger.resolved_relationships()
        for result in record.aggregates:
            _require(record.information_version >= 6 and result.result_id not in reductions
                     and jobs.get(result.result_id) == (result.criterion_id, result.inputs, result.members)
                     and all(key in reductions and reductions[key].outcome != "unresolved"
                             or key in settled and len(outcomes.get(key, ())) == 1
                             and outcomes[key][0].status in _AGGREGATION_LEAVES
                             for key in result.inputs),
                     "Checkpoint aggregation lacks its complete, validated inputs.")
            inherited = any(key in reductions and reductions[key].outcome == "different_mechanisms"
                            for key in result.inputs)
            _require(not inherited or result.outcome == "different_mechanisms",
                     "Checkpoint aggregation contradicts a prior outcome.")
            provider_reductions += not inherited
            reductions[result.result_id] = result
        _require(not provider_reductions or run.synthesis_usage is not None
                 and len(attempted_packets) + provider_reductions <= run.synthesis_usage.model_decisions,
                 "Checkpoint aggregation lacks recorded provider decisions.")
        expected = apply_aggregation_progress(ledger.information_progress(record.conclusions), record.aggregates)
        _require(tuple(row.slot for row in record.information) == information,
                 "Checkpoint information requirements differ from its canonical plan.")
        if record.assessed_information and record.information_version >= 2:
            _require(all(
                a.gap == b.gap and set(a.validated_findings) == set(b.validated_findings)
                and set(a.synthesis_acknowledged) == set(b.synthesis_acknowledged)
                and set(a.selected_findings) == set(b.selected_findings) for a, b in zip(expected, record.information)
            ), "Checkpoint information progress disagrees with accepted evidence.")
        else:
            # Legacy rows recorded lexical coverage. Publication recomputes their gaps.
            _require(all(
                set(row.validated_findings).issubset(known)
                and set(row.synthesis_acknowledged) == set(row.validated_findings) & acknowledged
                and set(row.selected_findings) == set(row.synthesis_acknowledged) & selected
                and all(row.slot.in_scope(known[fid]) for fid in row.validated_findings)
                for row in record.information
            ), "Checkpoint information rows cite evidence outside their source or packet.")
        slots = {slot_id(slot): slot for slot in information}
        for conclusion in record.conclusions:
            bound = {binding.finding_id: known[binding.finding_id] for binding in conclusion.bindings}
            assessments = conclusion.requirement_assessments
            _require(len({item.requirement_id for item in assessments}) == len(assessments),
                     "Checkpoint has duplicate requirement assessments.")
            for item in assessments:
                slot = slots.get(item.requirement_id)
                _require(slot is not None and item.rationale.strip() and len(set(item.finding_ids)) == len(item.finding_ids)
                         and all(fid in bound and slot.in_scope(bound[fid]) for fid in item.finding_ids)
                         and (item.answer is None or item.answer in conclusion.statement)
                         and (item.entailment != "supports" or slot.covered(
                             tuple(bound.values()), conclusion.statement, assessments
                         )), "Checkpoint requirement assessment lacks its cited evidence.")
            if conclusion.difference is not None and information:
                operands = {conclusion.difference.left.finding_id, conclusion.difference.right.finding_id}
                _require(any(item.entailment == "supports" and set(item.finding_ids) == operands
                             and (slot := slots[item.requirement_id]).requirement.kind in {"change", "difference"}
                             and (not slot.check_measurement_scope or slot.binds_derived_operands(conclusion.difference, bound))
                             for item in assessments), "Checkpoint difference lacks a supported measurement comparison.")
            if record.assessed_information and information and conclusion.disposition == "answered":
                _require(any(item.entailment == "supports" for item in assessments),
                         "Checkpoint whole answer lacks a supported requirement assessment.")
        for conclusion in record.conclusions:
            if conclusion.disposition != "insufficient_evidence":
                quotes = evidence_passages(item for binding in conclusion.bindings
                                           for item in known[binding.finding_id].evidence)
                _require(not any(unsupported_amount(text, quotes) for text in
                                 (conclusion_base_statement(conclusion, known), conclusion.qualification) if text),
                         "Checkpoint conclusion asserts an unsupported quantity.")
    for row in run.obligations:
        permitted = set(row.obligation.locations)
        for chunk in row.retrieved_chunks:
            canonical.chunk(chunk, permitted)
        _require(set(row.acknowledged_chunks).issubset(row.retrieved_chunks)
                 and set(row.validated_findings) == {fid for fid, finding in known.items() if row.obligation.accepts(finding)}
                 and set(row.synthesis_acknowledged) == set(row.validated_findings) & acknowledged
                 and set(row.selected_findings) == set(row.synthesis_acknowledged) & selected,
                 "Checkpoint obligation progress disagrees with accepted evidence.")
        expected_gap = row.obligation.unavailable or (
            None if row.selected_findings else "unselected" if row.synthesis_acknowledged
            else "not_delivered_to_synthesis" if row.validated_findings else "no_validated_evidence"
            if row.acknowledged_chunks else "not_acknowledged" if row.retrieved_chunks else "not_retrieved"
        )
        _require(row.gap == expected_gap, "Checkpoint obligation gap disagrees with its progress.")


def _validate_comparison(
    comparison: Comparison, objective: str, companies: set[str], years: tuple[int, ...],
    known: dict[str, Finding], permitted: list[set[str]],
) -> None:
    _require(objective == "year_over_year" and comparison.years == years
             and comparison.ticker in companies and bool(comparison.finding_ids)
             and 1 <= len(comparison.assessments) <= 8
             and len(set(comparison.finding_ids)) == len(comparison.finding_ids)
             and any(group.issuperset(comparison.finding_ids) for group in permitted),
             "Checkpoint comparison has incompatible scope or finding references.")
    sources = [item.source for fid in comparison.finding_ids for item in known[fid].evidence]
    evidence_years = tuple(sorted({source.fiscal_year for source in sources}))
    _require(all(source.ticker == comparison.ticker and source.fiscal_year in years for source in sources)
             and all(item.span_id is not None for fid in comparison.finding_ids for item in known[fid].evidence)
             and comparison.assessed_chunk_ids == tuple(sorted({source.chunk_id for source in sources}))
             and evidence_years == comparison.evidence_years
             and comparison.both_years_contributed == (evidence_years == years)
             and set(comparison.ai_specific_years + comparison.ai_contextual_years).issubset(evidence_years),
             "Checkpoint comparison evidence differs from its retained findings.")
    for item in comparison.assessments:
        if isinstance(item, ResolvedReferenceAssessment):
            _require(item.finding_id in comparison.finding_ids and (
                item.context_finding_id is None or item.context_finding_id in comparison.finding_ids),
                "Checkpoint comparison assessment references an unknown finding.")


def _validate_assignments(run: CheckpointRun, plan: ResearchPlan,
                          nodes: dict[str, InvocationOutcome], selected: set[str]) -> None:
    _require(tuple(group.ticker for group in run.groups) == plan.requested_companies,
             "Checkpoint assignment history differs from the original plan.")
    assigned = {ticker: batch.number for batch in run.batches for ticker in batch.companies}
    authorized = set(run.work_targets) if run.work_targets is not None else set(plan.resolved_targets)
    scopes = {group.ticker: set(group.targets).intersection(authorized) for group in plan.groups}
    targets = {row.pair: row for row in run.coverage.targets}
    information_version = run.synthesis.information_version if run.synthesis else 0
    if information_version >= 4:
        from evidenceroute.research.rlm.obligations import omitted_dependencies

        dependencies = tuple(row.obligation for row in run.obligations) + tuple(
            row.slot for row in run.synthesis.information or ()
        )
    for group in run.groups:
        if group.ticker not in selected:
            _require(group.pending_reason == "not_selected" and group.outcome is None and group.batch_number is None,
                     "Checkpoint records work for an unselected assignment.")
            continue
        outcome = group.outcome
        if outcome is None:
            _require(group.pending_reason is not None, "Checkpoint marks an unattempted assignment as complete.")
            continue
        requested = scopes.get(group.ticker, set())
        batch = next((item for item in run.batches if item.number == group.batch_number), None)
        _require(batch is not None, "Checkpoint assignment has no recorded batch.")
        tick_scope = requested.intersection(batch.partitions) if batch.partitions is not None else requested
        root_id = f"{run.run_id}.batch-{group.batch_number}.root"
        expected_children = tuple(node for node in nodes.values()
                                  if node.invocation.depth == 1 and set(node.invocation.partitions) == tick_scope)
        _require(root_id in nodes and outcome.ticker == group.ticker and group.batch_number == assigned.get(group.ticker)
                 and outcome.root_delegate_ids == tuple(node.invocation.invocation_id for node in expected_children)
                 and outcome.findings_acknowledged_by_root == tuple(fid for node in expected_children
                                                                   for fid in node.findings_acknowledged_by_parent),
                 "Checkpoint assignment does not match its recorded invocations.")
        first = expected_children[0] if expected_children else None
        acknowledged = [node for node in expected_children if node.parent_acknowledged
                        and node.delegation_status in {"finished", "incomplete"}
                        and (not (node.findings or node.forwarded_findings) or node.findings_acknowledged_by_parent)]
        status = ("completed" if first.stop_reason == "finished" else "failed") if first else "unassigned"
        rows = [targets[pair] for pair in tick_scope if pair not in run.coverage.optional_targets]
        failed = {entry for row in rows for entry in row.failed_invocation_ids}
        access_status = ("complete" if rows and all(row.status == "complete" for row in rows)
                         else "partial" if any(row.status != "none" for row in rows) else "none")
        _require(outcome.assignment_status == status and outcome.admitted
                 and outcome.access_status == access_status
                 and outcome.initial_invocation_id == (first.invocation.invocation_id if first else None)
                 and outcome.initial_result_acknowledged == (first in acknowledged)
                 and outcome.result_acknowledged == bool(acknowledged)
                 and set(outcome.failed_invocation_ids) == failed,
                 "Checkpoint assignment status differs from its delivery records.")
        if status == "failed" and (run.comparative_capture or not acknowledged):
            pending = "child_failed"
        elif not acknowledged:
            pending = outcome.assignment_pending_reason or "child_result_unacknowledged"
        else:
            partial = (omitted_dependencies(tuple(requested), tuple(tick_scope), dependencies)
                       if information_version >= 4 else tick_scope != requested)
            pending = ("batch_root_unfinished" if nodes[root_id].stop_reason != "finished"
                       else "partial_collection_scope" if partial else None)
        _require(group.pending_reason == pending, "Checkpoint pending assignment status differs from execution.")
    expected = "finished" if run.batches and all(group.pending_reason is None for group in run.groups) else "incomplete"
    represented = (all(row.gap is None for row in run.obligations) if run.obligations is not None else
                   all(row.status == "complete" for row in run.coverage.targets if row.pair not in run.coverage.optional_targets))
    if run.synthesis is not None:
        semantic = all(row.gap is None for row in run.synthesis.information or ())
        if run.synthesis.information_version >= 3:
            represented = semantic and (bool(run.synthesis.information) or represented)
        else:
            represented &= semantic
    synthesis_failed = run.synthesis is not None and run.synthesis.stop_reason not in {"finished", "no_evidence"}
    # Early v6 files recorded collection status here even when synthesis failed.
    accepted_statuses = {expected, "incomplete"} if synthesis_failed else {expected}
    _require(run.execution_status in accepted_statuses and (
        run.research_status == "incomplete" or expected == "finished" and represented and not synthesis_failed),
        "Checkpoint marks incomplete coverage or execution as complete.")


def validate_checkpoint(checkpoint: ResearchCheckpoint, corpus: CorpusEnvironment) -> None:
    _require(type(checkpoint.version) is int and checkpoint.version in CHECKPOINT_VERSIONS,
             "Unsupported checkpoint schema version.")
    compact = any(run.comparative_capture for run in checkpoint.runs)
    expected_version = checkpoint_version(checkpoint.plan, checkpoint.runs, bool(checkpoint.verification_runs))
    _require(checkpoint.version == expected_version and (compact or checkpoint.version >= 6 or checkpoint.discovery_cache is None),
             "Checkpoint version does not match its research or verification history.")
    _require(checkpoint.corpus_identity == corpus.snapshot_identity, "Checkpoint corpus identity does not match the loaded snapshot.")
    plan = checkpoint.plan
    try:
        canonical_plan = resolve_research_plan(plan.intent, corpus, additional_locations=plan.additional_locations)
    except ValueError as exc:
        raise CheckpointError("Checkpoint plan differs from its canonical original scope.") from exc
    _require(plan == canonical_plan, "Checkpoint plan differs from its canonical original scope.")
    _require(not (checkpoint.discovery and checkpoint.scan_terms), "Checkpoint has conflicting discovery policies.")
    if checkpoint.scan_terms or checkpoint.version < 8 and checkpoint.discovery and plan.intent.objective == "year_over_year":
        _require(plan.intent.objective == "year_over_year" and len(set(plan.intent.fiscal_years)) == 2,
                 "Historical comparative discovery requires a two-year plan.")
    scan = checkpoint.discovery_cache
    if scan is not None:
        from evidenceroute.research.rlm.obligations import compile_information, compile_obligations, slot_id

        compiled = {slot_id(slot): slot for slot in compile_information(plan, compile_obligations(plan, corpus))}
        planned = plan.resolved_targets
        visited = tuple(row.pair for row in scan.sections)
        _require(checkpoint.discovery is not None and scan.discovery == checkpoint.discovery
                 and scan.years == tuple(sorted(set(plan.intent.fiscal_years)))
                 and visited == tuple(pair for pair in planned if pair not in scan.unvisited_targets)
                 and scan.unvisited_targets == tuple(pair for pair in planned if pair not in visited)
                 and (checkpoint.version >= 8 or (scan.stop_reason is None and scan.canonical_complete)),
                 "Checkpoint discovery cache differs from its original scope or policy.")
        hybrid = checkpoint.retrieval is not None and checkpoint.retrieval.mode == "hybrid"
        for row in scan.sections:
            pair = row.pair
            metadata = corpus.get_section(pair.document_id, pair.section_id, limit=1).metadata
            # Hybrid discovery adds candidates outside the lexical match inventory.
            lexical_candidates = sum(not hit.semantic for hit in row.candidates) if hybrid else len(row.candidates)
            _require(row.ticker == metadata.ticker and row.fiscal_year == metadata.fiscal_year
                     and row.inventory_chunks == metadata.chunk_count
                     and 0 <= row.scanned_chunks <= row.inventory_chunks
                     and (checkpoint.version >= 8 or row.scanned_chunks == row.inventory_chunks)
                     and len({hit.chunk_id for hit in row.candidates}) == len(row.candidates)
                     <= min(row.inventory_chunks, scan.discovery.max_candidates_per_section)
                     and lexical_candidates <= row.matched_chunks <= row.scanned_chunks,
                     "Checkpoint discovery cache has an invalid candidate inventory.")
            for hit in row.candidates:
                ranks = dict(hit.ranks)
                if hit.rerank_score is not None or "reranked" in ranks:
                    _require(hybrid and checkpoint.retrieval.reranking_mode == "cross-encoder"
                             and hit.rerank_score is not None and math.isfinite(hit.rerank_score)
                             and 1 <= ranks.get("reranked", 0) <= checkpoint.retrieval.candidate_k
                             and 1 <= ranks.get("fused", 0) <= checkpoint.retrieval.candidate_k,
                             "Checkpoint candidate has invalid cross-encoder ranking metadata.")
                try:
                    chunk = corpus.get_chunk(hit.chunk_id)
                except KeyError:
                    raise CheckpointError("Checkpoint candidate chunk does not exist.") from None
                _require((chunk.document_id, chunk.section_id) == (pair.document_id, pair.section_id)
                         and set(hit.matching_span_ids).issubset(passage_spans(chunk.text))
                         and all((match.method == "lexical" and (match.requirement_index is not None or match.dependency_id)
                                  or match.method == "semantic" and match.query in row.searched_queries
                                  or match.method == "ranking" and match.dependency_id is not None
                                  and match.passage_rank is not None and match.passage_rank >= 1
                                  and match.passage_score is not None and math.isfinite(match.passage_score))
                                 and match.rank >= 1
                                 and set(match.span_ids).issubset(passage_spans(chunk.text))
                                 and (match.dependency_id is None or (
                                     match.dependency_id in compiled
                                     and pair in compiled[match.dependency_id].locations
                                     and compiled[match.dependency_id].requirement.effective_scope == "source_local"))
                                 and (match.requirement_index is None
                                      or 1 <= match.requirement_index <= len(plan.intent.information_requirements))
                                 for match in hit.queries),
                         "Checkpoint candidate evidence lies outside its canonical section.")
    if checkpoint.interpretation is not None:
        usage = checkpoint.interpretation.usage
        _validate_usage(usage)
        _require(usage.provider_attempts <= checkpoint.interpretation.limits.max_provider_attempts
                 and checkpoint.interpretation.charged_tokens >= usage.reported_tokens
                 and checkpoint.runs[0].limits.max_provider_attempts + usage.provider_attempts
                 == checkpoint.interpretation.overall_limits.max_provider_attempts
                 and checkpoint.runs[0].limits.max_reported_tokens + checkpoint.interpretation.charged_tokens
                 == checkpoint.interpretation.overall_limits.max_reported_tokens,
                 "Checkpoint interpretation usage does not settle against its authorized limits.")
    canonical = _CanonicalEvidence(corpus)
    findings: dict[str, Finding] = {}
    seen_runs = set()
    complete_groups = {group.ticker for group in plan.groups if group.targets} - {row.company for row in plan.missing_requirements}
    for index, run in enumerate(checkpoint.runs):
        _require(run.run_id not in seen_runs, "Checkpoint contains duplicate run IDs.")
        seen_runs.add(run.run_id)
        selected = set(run.target_companies)
        coordinated = run.synthesis is not None
        _require(coordinated == (run.obligations is not None) == (run.work_targets is not None),
                 "Checkpoint coordinated state is incomplete.")
        if not coordinated:
            _require(run.synthesis_usage is None and all(batch.partitions is None for batch in run.batches),
                     "Legacy run contains coordinated state.")
        else:
            _require(all(batch.partitions is not None and len(set(batch.partitions)) == len(batch.partitions)
                         and batch.partitions for batch in run.batches), "Coordinated batch has invalid scope.")
        available_groups = ({group.ticker for group in plan.groups if group.targets}
                            if coordinated else complete_groups)
        _require(tuple(sorted(selected)) == run.target_companies and (
            selected == set(plan.requested_companies) if index == 0 else bool(selected) and selected.issubset(available_groups)),
            "Checkpoint continuation selection lies outside its authorized scope.")
        scheduled = [ticker for batch in run.batches for ticker in batch.companies]
        _require(len(set(scheduled)) == len(scheduled) and set(scheduled).issubset(selected & available_groups),
                 "Checkpoint batch scope exceeds the selected assignments.")
        _validate_budget(run)
        nodes, new = _validate_coverage(run, plan, canonical, findings)
        if checkpoint.scan_terms or (checkpoint.discovery and plan.intent.objective == "year_over_year"):
            _require(not any(n.conclusions or n.withheld_conclusions for n in nodes.values()),
                     "Generic conclusions require a generic research run.")
        metrics_ids = {item.invocation_id for item in run.invocation_metrics}
        _require(not metrics_ids or metrics_ids == set(nodes) and len(metrics_ids) == len(run.invocation_metrics),
                 "Checkpoint invocation metrics differ from its invocation inventory.")
        findings.update(new)
        _validate_results(run, plan, canonical, nodes, findings)
    _validate_verification_history(checkpoint)


def _validate_verification_history(checkpoint: ResearchCheckpoint) -> None:
    research_ids = tuple(run.run_id for run in checkpoint.runs)
    seen = set()
    for verification in checkpoint.verification_runs:
        count = len(verification.research_run_ids)
        _require(verification.run_id not in seen and verification.corpus_identity == checkpoint.corpus_identity
                 and verification.research_run_ids == research_ids[:count],
                 "Verification history does not match its source research runs.")
        seen.add(verification.run_id)
        source_runs = checkpoint.runs[:count]
        findings = {finding.finding_id: finding for run in source_runs
                    for node in run.coverage.invocations for finding in node.findings}
        comparisons = {comparison_id(item): item for run in source_runs
                       for item in (*run.root_comparisons, *run.acknowledged_child_comparisons)}
        relationships = {relationship_review_id(item): item for run in source_runs
                         if run.synthesis and run.synthesis.information_version >= 6
                         for item in run.synthesis.relationships if item.finding_ids}
        proposals = {item.target_id: item for item in verification.proposals}
        validate_recovery_proposals(checkpoint, verification.proposals, findings)
        inventory = {"comparison": comparisons, "relationship": relationships, "recovery": proposals, "finding": {}}
        for item in verification.items:
            comparison = inventory[item.kind].get(item.target_id)
            _require(set(item.finding_ids).issubset(findings)
                     and (item.kind == "finding" or comparison is not None and item.finding_ids == comparison.finding_ids),
                     "Verification references a finding or comparison outside its source runs.")
            try:
                validate_review_evidence(item, findings, comparison)
            except ValueError as exc:
                raise CheckpointError(str(exc)) from None


def validate_recovery_proposals(checkpoint, proposals, findings):
    groups = {group.ticker: set(group.targets) for group in checkpoint.plan.groups}
    for proposal in proposals:
        _require(checkpoint.plan.intent.objective == "year_over_year"
                 and proposal.years == tuple(sorted(set(checkpoint.plan.intent.fiscal_years)))
                 and proposal.ticker in groups and set(proposal.finding_ids).issubset(findings),
                 "Recovery proposal is outside the original research scope.")
        for year, fid in zip(proposal.years, proposal.finding_ids):
            _require(all(e.source.ticker == proposal.ticker and e.source.fiscal_year == year
                         and SectionTarget(e.source.document_id, e.source.section_id) in groups[proposal.ticker]
                         and e.span_id is not None for e in findings[fid].evidence),
                     "Recovery evidence differs from its proposed fiscal year or scope.")
