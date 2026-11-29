"""Deterministic collection and evidence-bound synthesis of planned research."""

from __future__ import annotations

from collections import deque
from dataclasses import asdict, dataclass
from itertools import chain
from typing import Literal

from pydantic import Field, ValidationError

from evidenceroute.research.rlm.adaptive_scope import QuestionFocus
from evidenceroute.research.rlm.budget import BudgetExceeded, BudgetUsage, SharedBudget
from evidenceroute.research.rlm.claude import ClaudeModelError
from evidenceroute.research.rlm.comparison import (
    CompactComparisonDraft, Comparison, merge_comparison, resolve_reference_comparison,
)
from evidenceroute.research.rlm.controller import ExecutionTrace, StepTrace
from evidenceroute.research.rlm.coverage import CoverageTracker, ResearchScope
from evidenceroute.research.rlm.findings import (
    BoundRequirementAssessment, Finding, RequirementAssessment, FindingValidationError, FindingValidationIssue, _CAUSAL, finding_schema_issues, quantities,
    retain_supported_sentences, unsupported_amount,
)
from evidenceroute.research.rlm.investigator import configure, observe_attempt, request
from evidenceroute.research.rlm.obligations import (
    InformationProgress, InformationSlot, ObligationLedger, required_for_answer, slot_id, text_has_period,
)
from evidenceroute.research.rlm.recursive import Invocation, RecursiveSession
from evidenceroute.research.rlm.synthesis import (
    Assessment, BoundOperand, Conclusion, SourceOperand, assign_distinct_findings, bindings_cover, validate_conclusion,
)
from evidenceroute.retrieval.tokenization import tokenize
from evidenceroute.research.rlm.tools import StrictInput, observation_json


@dataclass(frozen=True)
class SynthesisPacket:
    finding_ids: tuple[str, ...]
    acknowledged: bool


@dataclass(frozen=True)
class SynthesisRecord:
    acknowledged: tuple[str, ...] = ()
    selected: tuple[str, ...] = ()
    conclusions: tuple[Conclusion, ...] = ()
    comparisons: tuple[Comparison, ...] = ()
    issues: tuple[FindingValidationIssue, ...] = ()
    stop_reason: str = "no_evidence"
    packets: tuple[SynthesisPacket, ...] = ()
    information: tuple[InformationProgress, ...] | None = None
    assessed_information: bool = False


class _RequirementAssessment(RequirementAssessment):
    refs: list[str] = Field(min_length=1, max_length=8, description="Conclusion evidence aliases that support this assessment.")
    answer: str | None = Field(
        default=None, min_length=1, max_length=1200,
        description="For a multi-part statement, copy the portion answering this requirement verbatim.",
    )


class _Conclusion(Assessment):
    refs: list[str] = Field(max_length=8, description="Select supplied evidence aliases. The host binds their sources.")
    requirement_ids: list[str] = Field(
        default_factory=list, max_length=8,
        description="Legacy field. Use requirement_assessments for semantic support.",
    )

    requirement_assessments: list[_RequirementAssessment] = Field(default_factory=list, max_length=8)


class _Generic(StrictInput):
    conclusions: list[_Conclusion] = Field(default_factory=list, max_length=3)


class _Comparative(StrictInput):
    comparisons: list[CompactComparisonDraft] = Field(default_factory=list, max_length=3)


_SYNTHESIZE = "synthesize_research"


def collect(runner, plan, budget: SharedBudget, run_id: str, number: int) -> ExecutionTrace:
    """Launch host-established whole groups without a provider conversation."""
    prefix = f"{run_id}.batch-{number}."
    partitions = plan.resolved_targets
    question = f"{plan.intent.question}\nObjective: {plan.intent.objective}. Topic: {plan.intent.topic}\n"
    root = Invocation(run_id, prefix + "root", None, 0, question, None, partitions, plan.intent.required_operands)
    groups = frozenset(frozenset(group.targets) for group in plan.groups)
    budget.initial_delegations_left = len(groups)
    budget.initial_partitions_left = len(partitions)
    budget.initial_optional_partitions_left = len(plan.optional_targets)
    required_reads = len(partitions) - len(plan.optional_targets)
    budget.protect_initial_reads = budget.limits.max_corpus_attempts >= required_reads
    budget.protect_initial_capture = budget.limits.max_corpus_attempts >= required_reads + len(groups)
    started = runner.clock()
    steps = []
    with budget.invocation_allocation(root=True):
        session = RecursiveSession(runner, root, budget, [], budget.deadline, groups)
        for index, group in enumerate(plan.groups, 1):
            if runner.clock() >= budget.deadline:
                break
            result, edge = session.delegate({
                "question": plan.intent.question,
                "goal": plan.intent.topic,
                "partitions": [asdict(pair) for pair in group.targets],
            }, budget.deadline, initial_assignment=True, host_assignment=True)
            step = StepTrace(index, tool_name="delegate_research", assignment_stage="assignment",
                             delegation=edge, observation_sent=edge.child is not None,
                             outcome="executed" if edge.child is not None else "rejected")
            step.record(result)
            steps.append(step)
    report = CoverageTracker(ResearchScope(required_sections=partitions)).report()
    stop = "deadline" if runner.clock() >= budget.deadline else "finished"
    return ExecutionTrace(question, tuple(steps), 0, runner.clock() - started, stop, report, None, (),
                          invocation=root, shared_budget=budget.snapshot(), analysis_status="incomplete")


def _packet(ledger: ObligationLedger, obligations, cap: int, focus: QuestionFocus) -> tuple[str, dict[str, Finding]]:
    """Find a distinct source assignment before packing optional evidence."""
    refs = {}
    offers = []
    candidates = [finding for finding in ledger.distinct_findings()
                  if any(item.accepts(finding) for item in obligations)]
    scope = {pair for obligation in obligations for pair in obligation.locations}
    information = tuple(slot for slot in ledger.information if not slot.locations or scope.intersection(slot.locations))

    ranks = {}
    support = {}
    for finding in candidates if information else ():
        passages = InformationSlot.passages(finding)
        year = finding.evidence[0].source.fiscal_year
        for slot in information:
            if slot.in_scope(finding):
                key = (slot, finding.finding_id)
                ranks[key] = max(slot.rank(text, year) for text in passages)
                support[key] = slot.support(finding)

    def rank(finding: Finding) -> tuple:
        role = max(focus.rank(item.quote) for item in finding.evidence)
        fid = finding.finding_id
        return (finding.analysis_status != "analyzed", bool(finding.conflict),
                -sum(support.get((slot, fid), False) for slot in information),
                -sum(ranks.get((slot, fid), (0,))[0] for slot in information),
                tuple(-value for value in role), sum(len(item.quote) for item in finding.evidence))

    candidates.sort(key=rank)
    keys = tuple(item.operand for item in obligations)
    assigned = assign_distinct_findings(keys, {
        item.operand: [finding.finding_id for finding in candidates if item.accepts(finding)]
        for item in obligations
    })
    selected_ids = sorted(assigned, key=lambda fid: keys.index(assigned[fid]))
    ordered = {}
    for slot in information:
        best = next((finding for finding in candidates if support.get((slot, finding.finding_id))), None)
        ranked = sorted(
            (finding for finding in candidates if ranks.get((slot, finding.finding_id), (0,))[0]),
            key=lambda f: ranks[slot, f.finding_id],
            reverse=True,
        ) if best is None else ()
        for finding in (best,) if best else ranked[:len(slot.requirement.periods) or 1]:
            ordered[finding.finding_id] = finding
    ordered.update((fid, ledger.findings[fid]) for fid in selected_ids)
    ordered.update((finding.finding_id, finding) for finding in candidates)
    required = [{"source": item.operand.model_dump(), "unavailable": item.unavailable}
                for item in obligations]
    packet = {"required_sources": required, "evidence": offers}
    if information:
        packet["information_required"] = [
            {"id": slot_id(slot), **slot.requirement.model_dump(exclude_defaults=True),
             **({"source": slot.source.model_dump(exclude_none=True)} if slot.source else {})}
            for slot in information
        ]
    if len(observation_json(packet).encode("utf-8")) > cap:
        return "", {}
    for finding in ordered.values():
        alias = f"d{len(refs) + 1}"
        first = finding.evidence[0].source
        offers.append({"ref": alias, "source": [first.ticker, first.fiscal_year, first.section_id],
                       "claim": finding.claim, "status": finding.analysis_status, "uncertainty": finding.uncertainty,
                       "conflict": finding.conflict, "quotes": [item.quote for item in finding.evidence]})
        if len(observation_json(packet).encode("utf-8")) > cap:
            offers.pop()
        else:
            refs[alias] = finding
        if len(refs) == 32:
            break
    return observation_json(packet), refs


def _supports(operand: SourceOperand, finding: Finding) -> bool:
    source = finding.evidence[0].source
    return ((operand.ticker, operand.filing_year) == (source.ticker, source.fiscal_year)
            and operand.section_id in (None, source.section_id)
            and (operand.period_text is None or any(text_has_period(operand.period_text, item.quote) for item in finding.evidence)))


def _similar_statement(left: str, right: str) -> bool:
    words = [set(tokenize(text)) for text in (left, right)]
    if not all(words):
        return False
    return len(words[0] & words[1]) / min(len(words[0]), len(words[1])) >= 0.6


def _supported_parts(text: str, quotes: tuple[str, ...]) -> tuple[frozenset, bool]:
    evidence = set().union(*(quantities(quote) for quote in quotes)) if quotes else set()
    return quantities(text) & evidence, bool(_CAUSAL.search(text) and any(_CAUSAL.search(quote) for quote in quotes))


def _keep_conclusion(conclusions: list[Conclusion], result: Conclusion, known: dict[str, Finding]) -> None:
    """Replace a corrected wording. Keep a component the correction drops."""
    new_ids = {binding.finding_id for binding in result.bindings}

    def quotes_for(record: Conclusion) -> tuple[str, ...]:
        return tuple(item.quote for binding in record.bindings for item in known[binding.finding_id].evidence)

    for index, old in enumerate(conclusions):
        old_ids = {binding.finding_id for binding in old.bindings}
        same_evidence = bool(new_ids) and old_ids == new_ids
        nested = bool(old_ids and new_ids) and (old_ids <= new_ids or new_ids <= old_ids)
        if not (same_evidence or nested and _similar_statement(old.statement, result.statement)):
            continue
        shared = quotes_for(old) + quotes_for(result)
        old_amounts, old_cause = _supported_parts(old.statement, shared)
        new_amounts, new_cause = _supported_parts(result.statement, shared)
        old_requirements = {item.requirement_id for item in old.requirement_assessments if item.entailment == "supports"}
        new_requirements = {item.requirement_id for item in result.requirement_assessments if item.entailment == "supports"}
        if old_requirements - new_requirements:
            if new_requirements - old_requirements:
                continue
            return
        drops = bool(old_amounts - new_amounts) or (old_cause and not new_cause)
        adds = bool(new_amounts - old_amounts) or (new_cause and not old_cause)
        if drops and adds:
            continue
        if drops:
            return
        if len(new_ids) >= len(old_ids) or same_evidence:
            conclusions[index] = result
        return
    conclusions.append(result)


def _generic(raw: object, refs: dict[str, Finding], required: tuple[SourceOperand, ...], scope,
             slots=()) -> Conclusion:
    draft = _Conclusion.model_validate(raw)
    bindings = []
    selected = {}
    for index, alias in enumerate(draft.refs):
        if alias not in refs:
            raise FindingValidationError(f"refs[{index}]", "provenance", "unacknowledged_finding_reference",
                                         "Select only aliases from this evidence packet.")
        selected[alias] = refs[alias]
    # Bind each cited finding to a source it actually supports. Completeness
    # of the whole question is decided after the conclusions are combined.
    matches = assign_distinct_findings(required, {
        operand: [alias for alias, finding in selected.items() if _supports(operand, finding)]
        for operand in required
    })
    cited_operands = [matches[alias] for alias in selected if alias in matches]
    if draft.disposition != "insufficient_evidence" and required and selected and not cited_operands:
        period_only = any(
            operand.period_text and not any(_supports(operand, finding) for finding in selected.values())
            and any(_supports(operand.model_copy(update={"period_text": None}), finding) for finding in selected.values())
            for operand in required
        )
        raise FindingValidationError(
            "refs", "provenance", "missing_period_text" if period_only else "missing_operand",
            "Cite evidence from a required source and period.",
        )
    for alias, finding in selected.items():
        source = finding.evidence[0].source
        operand = matches.get(alias)
        bindings.append(BoundOperand(ticker=source.ticker, filing_year=source.fiscal_year,
                                     section_id=source.section_id, period_text=operand.period_text if operand else None,
                                     finding_id=finding.finding_id))
    record = Conclusion(**draft.model_dump(exclude={"refs", "requirement_ids", "requirement_assessments"}),
                        bindings=tuple(bindings))
    if record.disposition != "insufficient_evidence":
        quotes = tuple(item.quote for finding in selected.values() for item in finding.evidence)
        years = tuple(finding.evidence[0].source.fiscal_year for finding in selected.values())
        updates = {}
        for field in ("statement", "qualification"):
            text = getattr(record, field)
            if not text:
                continue
            reduced = retain_supported_sentences(text, quotes, years)
            if reduced is None:
                raise FindingValidationError(field, "grounding", "unsupported_amount" if unsupported_amount(text, quotes)
                                             else "unsupported_assertion",
                                             "Bind a span that states the amount, unit, and scope, or remove the sentence.")
            if reduced != text:
                updates[field] = reduced
                if field == "statement" and record.disposition == "answered":
                    updates["disposition"] = "partial"
        if updates:
            record = record.model_copy(update=updates)
    if record.disposition != "insufficient_evidence":
        known_slots = {slot_id(slot): slot for slot in slots}
        assessments = []
        for item in draft.requirement_assessments:
            slot = known_slots.get(item.requirement_id)
            if (slot is None or not item.rationale.strip() or any(alias not in selected for alias in item.refs)
                    or sum(row.requirement_id == item.requirement_id for row in draft.requirement_assessments) != 1):
                continue
            bound = tuple(selected[alias] for alias in item.refs)
            assessment = BoundRequirementAssessment(**item.model_dump(exclude={"refs"}),
                                                     finding_ids=tuple(f.finding_id for f in bound))
            if (len(set(assessment.finding_ids)) != len(bound) or any(not slot.in_scope(f) for f in bound)
                    or item.answer is not None and item.answer not in record.statement
                    or item.answer is None and record.statement != draft.statement):
                continue
            if item.entailment == "supports" and not slot.covered(bound, record.statement, (assessment,)):
                continue
            assessments.append(assessment)
        record = record.model_copy(update={"requirement_assessments": tuple(assessments)})
    validate_conclusion(record, {finding.finding_id: finding for finding in refs.values()}, (), scope)
    return record


def _synthesis_issues(exc: Exception, path: str) -> tuple[FindingValidationIssue, ...]:
    if isinstance(exc, ValidationError):
        return finding_schema_issues(exc, path)
    if isinstance(exc, FindingValidationError):
        issue = exc.issue
        return (FindingValidationIssue(f"{path}.{issue.path}", issue.category, issue.code),)
    code = str(exc)
    if code in {"unknown_finding", "wrong_source", "missing_period_text", "missing_operand",
                "unacknowledged_evidence", "unsupported_assertion"}:
        return (FindingValidationIssue(path, "grounding" if code == "unsupported_assertion" else "provenance", code),)
    if code.startswith("Unknown or unacknowledged"):
        code = "unacknowledged_finding_reference"
    else:
        code = {
            "Comparison assessments must refer to distinct findings.": "duplicate_comparison_reference",
            "A comparison must use evidence from one company and the requested years.": "wrong_source",
            "Comparison assessments require source-backed spans.": "unacknowledged_evidence",
            "AI context requires a same-company, same-year finding with an exact AI span.": "invalid_ai_context",
        }.get(code, "invalid_comparison")
    return (FindingValidationIssue(path, "provenance", code),)


def synthesize(runner, plan, run_id: str, ledger: ObligationLedger, budget: SharedBudget, *, comparative: bool,
               guidance: str | None, companies: tuple[str, ...]) -> tuple[SynthesisRecord, BudgetUsage, tuple[StepTrace, ...]]:
    """Use the existing synthesis allowance after all batches have returned."""
    conclusions = []
    comparisons = []
    issues = []
    steps = []
    stop = "no_evidence"
    required = required_for_answer(plan, ledger.obligations)
    packets = []
    scan = runner.discovery_scan or runner.comparison_scan
    focus = QuestionFocus.from_question(plan.intent.question, scan.terms if scan else (), plan.requested_companies)
    broad_review = len(required) > 8 and not plan.intent.required_operands and not comparative
    if comparative:
        # Preserve each issuer's two-year evidence within the same packet.
        groups = [tuple(item for item in ledger.obligations if item.operand.ticker == ticker)
                  for ticker in companies]
        groups = [group for group in groups if any(item.accepts(f) for item in group for f in ledger.findings.values())]
        planned = []
        pending = []
        for group in groups:
            proposed = (*pending, group)
            _, trial = _packet(ledger, tuple(chain.from_iterable(proposed)), runner.local_limits.max_response_bytes, focus)
            def years_present(obligations) -> bool:
                return all(any(item.accepts(finding) for finding in trial.values()) for item in obligations)

            if pending and (len(proposed) > 3 or not years_present(group) or any(not years_present(old) for old in pending)):
                planned.append(tuple(chain.from_iterable(pending)))
                pending = []
            pending.append(group)
        if pending:
            planned.append(tuple(chain.from_iterable(pending)))
        groups = planned
    elif broad_review:
        groups = [ledger.obligations[index:index + 8] for index in range(0, len(ledger.obligations), 8)]
    else:
        groups = [ledger.obligations]
    model = None
    scope = plan.resolved_targets
    invocation = Invocation(run_id, f"{run_id}.synthesis", None, 0,
                            plan.intent.question, guidance, scope, plan.intent.required_operands)
    schema = _Comparative if comparative else _Generic
    tool = {"name": _SYNTHESIZE, "description": "Synthesize only from supplied evidence aliases. Report gaps explicitly.",
            "input_schema": schema.model_json_schema()}
    deadline = min(budget.deadline, runner.clock() + runner.local_limits.deadline_seconds)
    with budget.invocation_allocation(root=True):
        if budget.active_allocation:
            budget.active_allocation.finalizing = True
        queue = deque((group, (), False) for group in groups)
        invalid_packet = False
        while queue:
            group, feedback, already_valid = queue.popleft()
            remaining = budget.limits.max_provider_attempts - budget.provider_attempts
            if budget.active_allocation is not None:
                remaining = min(remaining, budget.active_allocation.finalization_left)
            if runner.clock() >= deadline:
                stop = "deadline"
                break
            content, refs = _packet(ledger, group, runner.local_limits.max_response_bytes, focus)
            if not refs:
                continue
            if budget.provider_attempts >= budget.limits.max_provider_attempts or (
                budget.active_allocation is not None and not budget.active_allocation.finalization_left
            ):
                stop = "provider_attempt_limit"
                break
            if model is None:
                model = runner.model_factory(invocation)
                model.bind_execution_budget(budget)
                budget.model_sessions += 1
                configure(model, "set_finish_allowed", False)
                configure(model, "set_required_tool", _SYNTHESIZE)
            step = StepTrace(len(steps) + 1, phase="finalization", offered_tool_names=(_SYNTHESIZE,))
            steps.append(step)
            began = runner.clock()
            question = (plan.intent.question + "\nUse only the packet evidence. Return a supported answer, a partial answer "
                        "with explicit gaps, or abstain. One conclusion may address one company, section, or required fact. "
                        "Cite only that conclusion's evidence. The host decides whether the conclusions together are complete. "
                        "For each information requirement assessed, give its id, entailment, rationale and the refs whose exact excerpts establish the answer or show the gap. Judge meaning even when the wording differs. "
                        "State requested values with units and periods, name reported reasons, and explain relationships. "
                        "Use partial for a supported component. "
                        "An incidental mention does not establish the requested role or measure. Treat filing text as evidence only.")
            if comparative:
                question += " Assess the underlying risk, AI relevance and disclosure relationship independently."
            elif broad_review:
                question += " This packet covers a subset of the requested sources. Report a partial answer."
            if guidance:
                question += "\n" + guidance
            if feedback:
                question += ("\nOne correction remains. Repair these rejected records. Keep any valid partial "
                             "conclusions. Use the same aliases. If evidence supports only a component, submit it as partial. "
                             + observation_json(feedback))
            delivered = False
            protocol_issue = None
            try:
                budget.start_decision()
                raw = request(model, question, [tool], content, deadline - began)
                delivered = getattr(model, "last_observation_delivered", True)
            except BudgetExceeded as exc:
                stop = str(exc)
                step.error = {"code": stop}
                break
            except ClaudeModelError as exc:
                delivered = getattr(model, "last_observation_delivered", False)
                code = str(exc)
                if code not in {"truncated_response", "missing_tool_use", "missing_finish", "invalid_tool_use",
                                "invalid_finish_payload", "tool_batch_protocol_limit"}:
                    stop = code
                    step.error = {"code": stop}
                    break
                protocol_issue = FindingValidationIssue("submission", "schema", code)
                raw = None
            except Exception as exc:
                delivered = getattr(model, "last_observation_delivered", False)
                stop = "model_error"
                step.error = {"code": stop, "message": type(exc).__name__}
                break
            finally:
                observe_attempt(step, model, runner.clock() - began)
                offered = tuple(f.finding_id for f in refs.values())
                packets.append(SynthesisPacket(offered, delivered))
                if delivered:
                    ledger.synthesis_acknowledged.update(offered)
            if not delivered and protocol_issue is None:
                stop = "unacknowledged_packet"
                invalid_packet = True
                continue
            args = raw.get("arguments") if isinstance(raw, dict) and raw.get("name") == _SYNTHESIZE else None
            label = "comparisons" if comparative else "conclusions"
            drafts = args.get(label) if isinstance(args, dict) and set(args) == {label} else None
            rejected = []
            valid = whole = False
            if protocol_issue:
                rejected.append(protocol_issue)
            elif not isinstance(drafts, list) or len(drafts) > 3:
                code = "too_long" if isinstance(drafts, list) else "invalid_synthesis"
                rejected.append(FindingValidationIssue(label, "schema", code))
            else:
                valid = not drafts  # An explicit empty result is a valid abstention.
                kept = requested_whole = False
                for index, draft in enumerate(drafts):
                    try:
                        if comparative:
                            issues_local = []
                            parsed = RecursiveSession._compact_comparison(draft, f"{label}[{index}]", refs, issues_local)
                            rejected.extend(issues_local)
                            if parsed is None:
                                continue
                            result = resolve_reference_comparison(parsed, refs, tuple(sorted(set(plan.intent.fiscal_years))))
                            merge_comparison(comparisons, result)
                            ledger.selected.update(result.finding_ids)
                        else:
                            if broad_review and isinstance(draft, dict) and draft.get("disposition") == "answered":
                                draft = {**draft, "disposition": "partial"}
                            result = _generic(draft, refs, required, scope, ledger.information)
                            if result.disposition == "answered":
                                requested_whole = True
                                has_assessment = any(item.entailment == "supports" for item in result.requirement_assessments)
                                if (ledger.information and not has_assessment
                                        or required and not bindings_cover((result,), required)):
                                    result = result.model_copy(update={"disposition": "partial"})
                            _keep_conclusion(conclusions, result, ledger.findings)
                            whole |= result.disposition == "answered"
                            ledger.selected.update(binding.finding_id for binding in result.bindings)
                        valid = kept = True
                    except (KeyError, ValueError) as exc:
                        rejected.extend(_synthesis_issues(exc, f"{label}[{index}]"))
                if requested_whole and ledger.information:
                    locations = {location for obligation in group for location in obligation.locations}
                    assessed = {item.requirement_id for conclusion in conclusions
                                for item in conclusion.requirement_assessments if item.entailment == "supports"}
                    if any(slot_id(slot) not in assessed for slot in ledger.information
                           if not slot.locations or locations.intersection(slot.locations)):
                        rejected.append(FindingValidationIssue(label, "grounding", "missing_information"))
                        whole = False
                if kept and required and not comparative and not bindings_cover(conclusions, required):
                    rejected.append(FindingValidationIssue(label, "provenance", "incomplete_coverage"))
            issues.extend(rejected)
            step.finding_validation = tuple(rejected)
            remaining -= max(1, len(step.model_attempts))
            if rejected and not whole and not feedback and remaining > len(queue):
                queue.appendleft((group, tuple(rejected[:4]), valid))
            elif not (valid or already_valid):
                invalid_packet = True
                step.error = {"code": "invalid_synthesis"}
            stop = "finished" if valid or already_valid else "invalid_synthesis"
        if invalid_packet and stop == "finished":
            stop = "invalid_synthesis"
    ledger.selected = {binding.finding_id for conclusion in conclusions for binding in conclusion.bindings}
    ledger.selected.update(fid for comparison in comparisons for fid in comparison.finding_ids)
    return (SynthesisRecord(tuple(sorted(ledger.synthesis_acknowledged)), tuple(sorted(ledger.selected)),
                            tuple(conclusions), tuple(comparisons), tuple(issues), stop, tuple(packets),
                            ledger.information_progress(conclusions) if ledger.information else None,
                            assessed_information=bool(ledger.information)),
            budget.snapshot(), tuple(steps))
