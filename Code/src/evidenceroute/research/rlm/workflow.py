"""Bounded recursive research over a read-only SEC corpus.

Planning and aggregation spend provider attempts. Investigation depth starts at
1 for each partition. Follow-ups are the next breadth-first wave, so every
assigned partition is visited before a follow-up from an earlier partition.
"""

from __future__ import annotations

import re
from collections import Counter, defaultdict
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field, replace
from hashlib import sha256
from time import perf_counter
from typing import TypeVar

from evidenceroute.research.citations import CITATION_PATTERN, extract_citation_ids
from evidenceroute.research.rlm.corpus import CorpusView
from evidenceroute.research.rlm.findings import (
    Finding,
    REJECTED_CALCULATION,
    dedupe,
    evidence_aliases,
    finding_record,
    findings_from_payload,
    number_in_text,
    parse_payload,
    resolve_evidence_id,
    working_text,
)
from evidenceroute.research.rlm.limits import Budget, BudgetExceeded, ResourceLimits
from evidenceroute.research.rlm.partition import partition_filings
from evidenceroute.research.rlm.prompts import ANALYSIS_SYSTEM, final_retry_prompt, investigate_prompt, plan_prompt, synthesize_prompt
from evidenceroute.research.rlm.provider import JsonClient, TextCompletion, Transport, estimate_input_tokens
from evidenceroute.research.rlm.report import write_json, write_jsonl
from evidenceroute.research.rlm.scope import ResolvedScope, _named_tickers, resolve_scope
from evidenceroute.retrieval.hybrid import reciprocal_rank_fusion
from evidenceroute.schemas import Chunk, Filing, ResearchResponse

_AGGREGATION_INPUT_CAP = 6000
_RETRY_INPUT_MARGIN = 100
_WIDEN_MAX_FILINGS = 6  # larger runs widen only when preferred sections return nothing
_FALLBACK = "The research did not produce cited findings for this question."
_GROUPED_ALIASES = re.compile(r"\[[ \t]*(E[0-9]+(?:[ \t]*,[ \t]*E[0-9]+)*)[ \t]*\]")
_NUMBER_LITERAL = re.compile(r"\d+(?:,\d{3})*(?:\.\d+)?")
_TABLE_SEPARATOR = re.compile(r"\|(?:\s*:?-+:?\s*\|)+")
_HEADING = re.compile(r"^(#{1,6})\s+")
_JSON_SUFFIX = re.compile(
    r'^\s*(?:```json[ \t]*\n)?[ \t]*\{\s*"(?:findings|answer|calculations|unresolved|follow_ups)"\s*:',
    re.MULTILINE,
)
_T = TypeVar("_T")
_ABSENCE = re.compile(
    r"\b(?:(?:do|does|did) not (?:contain|disclose|include|mention|describe)"
    r"|(?:contained|provided|had) no|no disclosures?|not (?:present|mentioned) in|absent from)\b",
    re.IGNORECASE,
)
_PASSAGE_STATES_ABSENCE = re.compile(r"\bnot applicable\b|^\W*none\W*$", re.IGNORECASE | re.MULTILINE)
_SENTENCE_END = re.compile(r"[.;!?](?=\s)")
_HEDGED = re.compile(r"excerpt|reviewed|sampled", re.IGNORECASE)
_SKIPPED = {"skipped_budget", "skipped_depth", "provider_failed", "no_evidence"}


@dataclass
class Task:
    task_id: str
    objective: str
    document_ids: tuple[str, ...]
    queries: tuple[str, ...]
    depth: int
    parent_id: str | None
    reread_ids: tuple[str, ...] = ()
    adjacent: str | None = None
    section_ids: tuple[str, ...] = ()
    assignment_ids: tuple[str, ...] = ()
    retry: bool = False
    passages: int | None = None

    def signature(self) -> tuple:
        return (
            tuple(sorted(self.document_ids)),
            tuple(sorted({query.casefold() for query in self.queries})),
            self.reread_ids,
            self.adjacent,
            tuple(sorted(self.section_ids)),
        )

    def record(self, status: str, evidence_ids: Sequence[str] = ()) -> dict:
        return {
            "task_id": self.task_id,
            "parent_id": self.parent_id,
            "depth": self.depth,
            "objective": self.objective,
            "document_ids": list(self.document_ids),
            "queries": list(self.queries),
            "section_ids": list(self.section_ids),
            "reread_ids": list(self.reread_ids),
            "adjacent": self.adjacent,
            "status": status,
            "evidence_ids": list(evidence_ids),
        }


@dataclass
class RunState:
    tasks: list[dict] = field(default_factory=list)
    findings: list[Finding] = field(default_factory=list)
    unresolved: list[str] = field(default_factory=list)
    trace: list[dict] = field(default_factory=list)
    inspected: dict[str, Chunk] = field(default_factory=dict)
    eligible_chunks: int = 0
    searched: set[str] = field(default_factory=set)
    retrieved: set[str] = field(default_factory=set)
    delivered: set[str] = field(default_factory=set)
    stopped_reason: str | None = None
    corpus_limited: bool = False
    not_reached: list[str] = field(default_factory=list)
    removed_components: list[str] = field(default_factory=list)
    rejected_results: dict[str, set[float]] = field(default_factory=dict)
    local_answers: dict[str, list[Finding]] = field(default_factory=dict)
    local_gaps: dict[str, tuple[str, ...]] = field(default_factory=dict)
    synthesis_findings: list[Finding] = field(default_factory=list)
    synthesis_scope: dict[str, Chunk] = field(default_factory=dict)
    synthesis_aliases: dict[str, str] = field(default_factory=dict)
    synthesis_status: str = "unavailable"
    synthesis_omissions: int = 0
    cache: dict = field(default_factory=dict)
    child_counter: int = 0
    progress: Callable[[str], None] | None = None
    started: float = 0.0
    softened_absences: int = 0
    coverage_status: str = "partial"
    coverage_reasons: list[str] = field(default_factory=list)
    first_pass: dict = field(default_factory=dict)


@dataclass
class ResearchResult:
    response: ResearchResponse
    report: dict
    trace: list


def run_research(
    question: str,
    corpus: CorpusView,
    transport: Transport,
    *,
    limits: ResourceLimits | None = None,
    question_id: str | None = None,
    report_path: str | None = None,
    trace_path: str | None = None,
    clock: Callable[[], float] | None = None,
    model_name: str = "claude-sonnet-4.5",
    retrieval_mode: str = "injected",
    progress: Callable[[str], None] | None = None,
) -> ResearchResult:
    """Run one research question and return the answer, the report, and the trace."""

    if not question or not question.strip():
        raise ValueError("Question cannot be empty.")
    limits = limits or ResourceLimits()
    budget = Budget(limits, clock=clock)
    state = RunState()
    client = JsonClient(transport, model_name)
    started = perf_counter()
    state.progress = progress
    state.started = started
    question_id = question_id or sha256(question.strip().encode("utf-8")).hexdigest()[:16]

    # Hold one small finish while planning, if analysis can still run.
    if limits.max_provider_attempts >= 3:
        budget.tail = ((_synthesis_input_cap(limits, 0) + _RETRY_INPUT_MARGIN, _output_cap(limits, "answer")),)
    scope = _plan(question, corpus, client, budget, state, limits)
    state.eligible_chunks = _eligible_chunks(corpus, scope)
    partitions = partition_filings(
        scope.filings,
        max_partitions=limits.max_partitions,
        objective=scope.objective,
        queries=scope.queries,
    )
    state.trace.append({
        "event": "scope",
        "scope_source": scope.scope_source,
        "documents": [filing.document_id for filing in scope.filings],
        "missing": list(scope.missing),
        "partitions": [partition.partition_id for partition in partitions],
    })
    if scope.queries_omitted:
        state.unresolved.append(f"{scope.queries_omitted} planned queries were not run.")
    if state.stopped_reason is None and not partitions and scope.filings and limits.max_partitions < 1:
        state.unresolved.append("No partitions were allowed by max_partitions.")
    if state.stopped_reason is None and scope.filings:
        _investigate(question, corpus, client, budget, state, limits, scope, partitions)
    state.unresolved.extend(f"{task_id}: {gap}" for task_id, gaps in state.local_gaps.items() for gap in gaps)
    final_text = _aggregate(question, client, budget, state, limits, scope)
    if budget.clock() >= budget.deadline:
        state.stopped_reason = state.stopped_reason or "deadline"
    if state.corpus_limited and state.stopped_reason in (None, "synthesis_reserved"):
        state.stopped_reason = "corpus_operation_limit"
    response = _publish(question, state, scope, final_text, budget)
    report = _report(
        question, question_id, model_name, retrieval_mode, limits, budget, state, scope,
        partitions, response, perf_counter() - started,
    )
    _persist(report, state, report_path, trace_path)
    return ResearchResult(response, report, state.trace)


def _plan(question, corpus, client, budget, state, limits) -> ResolvedScope:
    system, user = plan_prompt(question, corpus.catalog(), max_queries=limits.max_queries)
    data = _complete(
        client, budget, state, stage="plan", task_id=None, system=system, user=user,
        retries=max(0, limits.max_provider_attempts - 3),
    )
    if data is None:
        state.unresolved.append("The planning call did not return a plan. Scope was taken from the question.")
    return resolve_scope(
        question, data, corpus.filings, corpus.section_ids, max_queries=limits.max_queries,
    )


def _investigate(question, corpus, client, budget, state, limits, scope, partitions) -> None:
    queries = scope.queries or (question.strip(),)
    broad = len(scope.filings) > limits.aggregate_threshold
    width = limits.passages_per_call
    batches = []
    for partition in partitions:
        tasks = []
        for start in range(0, len(partition.document_ids), width):
            task_id = partition.partition_id if not start else f"{partition.partition_id}-b{start // width + 1}"
            documents = partition.document_ids[start:start + width]
            issuers = ", ".join(dict.fromkeys(corpus.filing(ident).ticker for ident in documents))
            tasks.append(Task(
                task_id=task_id,
                objective=(
                    f"Determine what the assigned filings for {issuers} establish about the original question. "
                    "Cover material disclosures, changes and explanations within these filings. "
                    "The root combines this contribution with the research on other assignments."
                ),
                document_ids=documents,
                queries=queries[:1] if broad else queries,
                depth=1,
                parent_id=None,
                section_ids=scope.section_ids,
            ))
        batches.append(tasks)
    wave = _interleave(batches)
    retried: set[str] = set()
    passages, task_cost = _size_first_pass(question, corpus, scope, wave, budget, state)
    wave = [replace(task, passages=passages) for task in wave]
    planned_aggregates = (len(wave) + limits.aggregate_threshold - 1) // limits.aggregate_threshold
    _protect_synthesis(budget, scope, required=len(wave), aggregates=planned_aggregates if broad else 0,
                       task_cost=task_cost)
    seen: set[tuple] = set()
    retries: list[Task] = []
    while wave:
        next_wave = []
        for index, task in enumerate(wave):
            if state.stopped_reason is not None:
                state.tasks.append(task.record("skipped_budget"))
                _record_unreached(task, state)
                continue
            initial_remaining = sum(later.depth == 1 for later in wave[index + 1:]) if task.depth == 1 else 0
            next_wave.append(_run_task(task, question, corpus, client, budget, state, scope, seen,
                                       follow_up_limit=1 if broad else 2, initial_remaining=initial_remaining))
            if _needs_retry(task, state, budget, retried):
                # An assigned filing that was never analyzed outranks optional follow-ups.
                retried.add(task.task_id)
                seen.discard(task.signature())
                retries.append(replace(task, task_id=f"{task.task_id}.r1", retry=True))
        wave = [*retries, *_interleave(next_wave)]
        retries = []
        aggregates = len(_aggregation_batches(question, state, scope, limits))
        _protect_synthesis(budget, scope, required=0, aggregates=aggregates)


def _size_first_pass(question, corpus, scope, wave, budget, state) -> tuple[int, int]:
    """Choose passages per first-pass call so every assigned filing is investigated.

    Estimates one call as prompt overhead plus passages at the mean chunk size of the assigned
    filings, plus the investigation output cap. All first-pass calls must fit in what remains after
    one final answer is reserved. The window shrinks to a floor of three passages. Follow-ups use
    whatever is left afterward.
    """

    limits = budget.limits
    requested = limits.passages_per_call
    if not wave:
        return requested, 700
    documents = {filing.document_id for filing in scope.filings}
    sizes = [estimate_input_tokens("", chunk.text) + 30 for chunk in corpus.chunks if chunk.document_id in documents]
    per_passage = (sum(sizes) // len(sizes)) if sizes else 600
    most_filings = max(len(task.document_ids) for task in wave)
    overhead = estimate_input_tokens(ANALYSIS_SYSTEM, question) + 600 + 150 * most_filings
    output = _output_cap(limits, "investigate")
    final = _synthesis_input_cap(limits, len(scope.filings)) + _RETRY_INPUT_MARGIN + _output_cap(limits, "answer")
    available = (limits.max_tokens - budget.input_tokens - budget.output_tokens
                 - budget.unknown_usage_reserved_tokens - final)

    def need(count: int) -> int:
        return overhead + count * per_passage + output

    passages = requested
    while passages > 3 and len(wave) * need(passages) > available:
        passages -= 1
    state.first_pass = {
        "tasks": len(wave), "requested_passages": requested, "passages": passages,
        "estimated_input_per_call": overhead + passages * per_passage,
        "fits": len(wave) * need(passages) <= available, "reduced": passages < requested,
    }
    state.trace.append({"event": "first_pass_sizing", **state.first_pass})
    return passages, overhead + passages * per_passage + output


_RETRYABLE_ERRORS = {"aws_timeout", "aws_throttled", "aws_unavailable", "invalid_model_json", "truncated_model_output"}


def _needs_retry(task: Task, state: RunState, budget: Budget, retried: set[str]) -> bool:
    """True when an initial investigation failed and left its filings unanalyzed."""

    return (
        task.depth == 1 and not task.retry and task.task_id not in retried
        and state.stopped_reason is None and bool(state.tasks)
        and state.tasks[-1]["task_id"] == task.task_id and state.tasks[-1]["status"] == "provider_failed"
        and bool(budget.errors) and budget.errors[-1] in _RETRYABLE_ERRORS
        and any(document_id not in state.delivered for document_id in task.document_ids)
    )


def _task_label(corpus: CorpusView, document_ids: Sequence[str]) -> str:
    years: dict[str, list[int]] = {}
    for document_id in document_ids:
        filing = corpus.filing(document_id)
        if filing is not None:
            years.setdefault(filing.company_name, []).append(filing.fiscal_year)
    return "; ".join(
        f"{name} FY{min(values)}" + (f"-{max(values)}" if max(values) != min(values) else "")
        for name, values in years.items()
    )


def _run_task(task, question, corpus, client, budget, state, scope, seen, *, follow_up_limit, initial_remaining):
    limits = budget.limits
    signature = task.signature()
    if signature in seen:
        state.tasks.append(task.record("skipped_duplicate"))
        return []
    if task.depth > limits.max_depth:
        state.unresolved.append(f"Skipped {task.task_id} because max_depth is {limits.max_depth}.")
        state.tasks.append(task.record("skipped_depth"))
        return []
    try:
        budget.check_reserve(700, _output_cap(limits, "investigate"))
    except BudgetExceeded as exc:
        _stop(state, task, exc.code)
        return []
    seen.add(signature)
    try:
        evidence = _collect_evidence(task, corpus, budget, state, limits)
        spare_operations = limits.max_corpus_operations - budget.corpus_operations - (
            len(scope.filings) - len(state.searched)
        )
        # Planner section choices are preferences. Retrieve once without the filter when the preferred
        # sections found nothing, or when the run is small enough to afford it. Broad runs keep their
        # operations for follow-ups. A section named in the question is never widened.
        if ((not evidence or len(scope.filings) <= _WIDEN_MAX_FILINGS)
                and not state.corpus_limited and task.depth == 1 and task.section_ids
                and not scope.explicit_section_ids and spare_operations >= len(task.document_ids)):
            task = replace(task, section_ids=(), queries=task.queries[:1])
            seen.add(task.signature())
            widened = _collect_evidence(task, corpus, budget, state, limits)
            merged = list({chunk.chunk_id: chunk for chunk in _interleave([evidence, widened])}.values())
            evidence = merged[:task.passages or limits.passages_per_call]
    except BudgetExceeded as exc:
        _stop(state, task, exc.code)
        return []
    except (OSError, RuntimeError) as exc:
        budget.errors.append(f"retrieval_failed:{type(exc).__name__}")
        _stop(state, task, "retrieval_failed")
        return []
    if not evidence:
        state.tasks.append(task.record("skipped_budget" if state.corpus_limited else "no_evidence"))
        if state.corpus_limited:
            _stop(state, task, "corpus_operation_limit", record=False)
        return []
    guidance = (
        "User-restricted sections: " + ", ".join(scope.explicit_section_ids)
        if scope.explicit_section_ids else "Section preferences may be widened if evidence is insufficient."
    )
    root_id = task.task_id.split(".", 1)[0]
    prior = state.local_answers.get(root_id, [])
    prior_gaps = state.local_gaps.get(root_id, ())
    authorized = _authorized(corpus, task.document_ids)
    if task.assignment_ids and set(task.assignment_ids) != set(task.document_ids):
        guidance += " Other filings in this assignment are available for focused follow-ups." + _authorized(
            corpus, tuple(ident for ident in task.assignment_ids if ident not in task.document_ids),
        )
    max_output = _output_cap(limits, "investigate")
    if task.retry:
        max_output = max(512, max_output // 2)
    while True:
        current = {chunk.chunk_id: chunk for chunk in evidence}
        allowed = {**current, **{chunk.chunk_id: chunk for finding in prior for chunk in finding.evidence}}
        aliases = evidence_aliases(allowed)
        system, user = investigate_prompt(
            question, task_id=task.task_id, objective=task.objective, criteria=scope.criteria,
            queries=task.queries, authorized=authorized, section_guidance=guidance,
            passages=evidence, aliases=aliases, prior_findings=prior, prior_gaps=prior_gaps,
            follow_up_limit=follow_up_limit,
        )
        if estimate_input_tokens(system, user) <= budget.input_tokens_available(max_output) - _RETRY_INPUT_MARGIN:
            break
        if len(evidence) <= 1:
            break
        evidence.pop()
    available_attempts = limits.max_provider_attempts - budget.provider_attempts - len(budget.tail)
    data = _complete(
        client, budget, state, stage="investigate", task_id=task.task_id, system=system, user=user,
        aliases=aliases, retries=max(0, available_attempts - initial_remaining - 1),
        max_output=max_output, label=_task_label(corpus, task.document_ids),
    )
    if data is None:
        state.tasks.append(task.record("skipped_budget" if state.stopped_reason else "provider_failed"))
        return []
    state.inspected.update(current)
    state.delivered.update(chunk.document_id for chunk in current.values())
    payload = parse_payload(data)
    corrections: dict[str, list[set[str]]] = {}
    accepted, problems = findings_from_payload(
        payload, allowed, aliases=aliases, rejected_results=state.rejected_results, corrections=corrections,
    )
    _note_problems(state, problems)
    state.findings.extend(accepted)
    if accepted or not prior:
        retained = []
        for index, finding in enumerate(prior, 1):
            original_ids = {chunk.chunk_id for chunk in finding.evidence}
            if not any(original_ids <= ids for ids in corrections.get(f"F{index}", ())):
                retained.append(finding)
        state.local_answers[root_id] = dedupe(retained + accepted)
        state.local_gaps[root_id] = payload.unresolved
    elif payload.unresolved:
        state.local_gaps[root_id] = tuple(dict.fromkeys((*prior_gaps, *payload.unresolved)))
    state.tasks.append({
        **task.record("completed", list(current)),
        "findings": [finding_record(finding) for finding in accepted],
        "unresolved": list(payload.unresolved),
    })
    prior_keys = {finding.key() for finding in prior if not finding.uncertainty}
    made_progress = any(not finding.uncertainty and finding.key() not in prior_keys for finding in accepted)
    return _children(task, payload.follow_ups, allowed, aliases, corpus, state, limits, scope.explicit_section_ids,
                     seen, follow_up_limit, made_progress=made_progress)


def _children(parent: Task, follow_ups: list, evidence: dict[str, Chunk], aliases: dict[str, str],
              corpus: CorpusView, state: RunState, limits: ResourceLimits,
              explicit_sections: tuple[str, ...], seen: set[tuple], follow_up_limit: int, *,
              made_progress: bool) -> list[Task]:
    assignment_ids = parent.assignment_ids or parent.document_ids
    inventory = [filing for document_id in assignment_ids if (filing := corpus.filing(document_id))]
    companies = dict(corpus.companies())

    def outside_scope(text: str, authorized_tickers: set[str]) -> bool:
        mentioned = set(_named_tickers(text, companies))
        return bool(mentioned and mentioned.isdisjoint(authorized_tickers))

    children = []
    for follow_up in follow_ups:
        if not isinstance(follow_up, dict):
            continue
        objective = " ".join(str(follow_up.get("objective") or "").split())
        if not objective:
            continue
        requested = follow_up.get("document_ids")
        if isinstance(requested, list) and any(str(item).strip() for item in requested):
            documents = []
            rejected = []
            for raw in requested:
                reference = str(raw).strip()
                if not reference:
                    continue
                ident = _document_reference(reference, inventory)
                if ident is not None:
                    if ident not in documents:
                        documents.append(ident)
                else:
                    rejected.append(reference)
            if rejected:
                state.trace.append({
                    "event": "follow_up_rejected", "task_id": parent.task_id,
                    "reason": "documents_outside_assignment", "documents": rejected,
                })
            if not documents:
                continue
            document_ids = tuple(documents)
        else:
            document_ids = parent.document_ids
        authorized_tickers = {filing.ticker for filing in inventory if filing.document_id in document_ids}

        if outside_scope(objective, authorized_tickers):
            state.trace.append({
                "event": "follow_up_rejected", "task_id": parent.task_id,
                "reason": "objective_outside_assignment", "objective": objective,
            })
            continue
        queries = []
        has_queries = False
        raw_queries = follow_up.get("queries")
        if isinstance(raw_queries, list):
            for query in raw_queries:
                text = " ".join(str(query).split())
                if not text:
                    continue
                has_queries = True
                if outside_scope(text, authorized_tickers):
                    state.trace.append({
                        "event": "follow_up_rejected", "task_id": parent.task_id,
                        "reason": "query_outside_assignment", "query": text,
                    })
                    continue
                queries.append(text)
        child_sections = _child_sections(
            follow_up, state, corpus, document_ids, explicit_sections,
        )
        reread = []
        adjacent = follow_up.get("adjacent")
        adjacent = adjacent if adjacent in ("before", "after") else None
        raw_reads = follow_up.get("evidence_ids")
        if isinstance(raw_reads, list):
            for raw in raw_reads:
                ident = resolve_evidence_id(raw, aliases)
                chunk = evidence.get(ident)
                if (chunk is None or chunk.document_id not in document_ids
                        or (child_sections and chunk.section_id.lower() not in child_sections)):
                    state.unresolved.append(f"Skipped an unavailable follow-up evidence reference: {raw}")
                    continue
                if ident not in reread:
                    reread.append(ident)
        if adjacent and (
            not isinstance(raw_reads, list) or not raw_reads or resolve_evidence_id(raw_reads[0], aliases) not in reread
        ):
            adjacent = None
        if not queries and not reread:
            if has_queries or raw_reads:
                continue
            queries = [objective]
        state.child_counter += 1
        child = Task(
            task_id=f"{parent.task_id}.{state.child_counter}",
            objective=objective,
            document_ids=document_ids,
            queries=tuple(queries[:limits.max_queries]),
            depth=parent.depth + 1,
            parent_id=parent.task_id,
            reread_ids=tuple(reread[:limits.passages_per_call]),
            adjacent=adjacent,
            section_ids=child_sections,
            assignment_ids=assignment_ids,
        )
        signature = child.signature()
        if signature in seen or any(signature == sibling.signature() for sibling in children):
            state.tasks.append(child.record("skipped_duplicate"))
        elif parent.depth > 1 and not made_progress and not _new_evidence_path(parent, child, corpus, state):
            state.tasks.append(child.record("skipped_no_progress"))
        elif len(children) < follow_up_limit:
            children.append(child)
        else:
            state.tasks.append(child.record("skipped_priority"))
    return children


def _new_evidence_path(parent: Task, child: Task, corpus: CorpusView, state: RunState) -> bool:
    if set(child.document_ids) - set(parent.document_ids):
        return True
    examined_sections = set(parent.section_ids) or {
        chunk.section_id.lower() for chunk in state.inspected.values() if chunk.document_id in parent.document_ids
    }
    if (parent.section_ids and not child.section_ids) or set(child.section_ids) - examined_sections:
        return True
    if child.adjacent and child.reread_ids:
        anchor = corpus.get_chunk(child.reread_ids[0])
        neighbor = corpus.neighbor(anchor, child.adjacent) if anchor is not None else None
        return neighbor is not None and neighbor.chunk_id not in state.inspected
    return False


def _document_reference(reference: str, inventory: Sequence[Filing]) -> str | None:
    """Map exact IDs and unambiguous filing labels to the authorized inventory."""

    def normalize(text: str) -> str:
        return " ".join(re.sub(r"[|:`\[\](),]", " ", text).split()).casefold()

    label = normalize(reference)
    for filing in inventory:
        if filing.document_id.casefold() == label:
            return filing.document_id
    matches = []
    for filing in inventory:
        ids = (filing.document_id, filing.accession_number)
        names = (filing.ticker, filing.company_name)
        years = (str(filing.fiscal_year), f"FY{filing.fiscal_year}", f"FY {filing.fiscal_year}")
        labels = [f"{name} {year}" for name in names for year in years]
        labels.extend(f"{filing.ticker} {year} {filing.company_name}" for year in years)
        aliases = [*ids, *labels, *(f"{name} {ident}" for name in labels for ident in ids)]
        if any(normalize(alias) == label for alias in aliases):
            matches.append(filing.document_id)
    return matches[0] if len(matches) == 1 else None


def _child_sections(follow_up: dict, state: RunState, corpus: CorpusView,
                    document_ids: tuple[str, ...], explicit_sections: tuple[str, ...]) -> tuple[str, ...]:
    """Keep explicit section scope and allow a broader search when sections were preferences."""

    raw = follow_up.get("section_ids")
    requested = []
    if isinstance(raw, list):
        for item in raw:
            ident = str(item).strip().lower()
            if ident and ident not in requested:
                requested.append(ident)
    if not requested:
        return explicit_sections
    available = set(explicit_sections) if explicit_sections else {
        chunk.section_id.lower() for chunk in corpus.chunks if chunk.document_id in document_ids
    }
    allowed = [ident for ident in requested if ident in available]
    rejected = [ident for ident in requested if ident not in available]
    if rejected:
        reason = "outside the authorized scope" if explicit_sections else "unavailable in the assigned indexed filings"
        state.unresolved.append(
            f"A follow-up requested sections {reason}: " + ", ".join(rejected)
        )
    return tuple(allowed) or explicit_sections


def _note_problems(state: RunState, problems: list[str]) -> None:
    if not problems:
        return
    state.removed_components.extend(problems)
    state.unresolved.extend(problems)


def _record_unreached(task: Task, state: RunState) -> None:
    for document_id in task.document_ids:
        if document_id not in state.searched and document_id not in state.not_reached:
            state.not_reached.append(document_id)


def _interleave(groups: list[list[_T]]) -> list[_T]:
    indexes = [0] * len(groups)
    merged: list[_T] = []
    while True:
        progressed = False
        for index, group in enumerate(groups):
            if indexes[index] < len(group):
                merged.append(group[indexes[index]])
                indexes[index] += 1
                progressed = True
        if not progressed:
            return merged


def _collect_evidence(task: Task, corpus: CorpusView, budget: Budget, state: RunState, limits: ResourceLimits) -> list[Chunk]:
    """Interleave scoped label matches, primary hits and cross-query-ranked passages."""

    by_filing = {document_id: {} for document_id in task.document_ids}
    rereads: dict[str, list[Chunk]] = defaultdict(list)
    exact_matches: dict[str, list[Chunk]] = defaultdict(list)
    exact_context: dict[str, list[Chunk]] = defaultdict(list)
    allowed_sections = {section_id.lower() for section_id in task.section_ids}
    try:
        if task.reread_ids:
            budget.begin_corpus_operation()
            for index, ident in enumerate(task.reread_ids):
                chunk = corpus.get_chunk(ident)
                if chunk is None or chunk.document_id not in task.document_ids:
                    continue
                if allowed_sections and chunk.section_id.lower() not in allowed_sections:
                    continue
                if index == 0 and task.adjacent:
                    neighbor = corpus.neighbor(chunk, task.adjacent)
                    if neighbor is not None:
                        rereads[chunk.document_id].append(neighbor)
                rereads[chunk.document_id].append(chunk)
                state.retrieved.add(chunk.document_id)
            state.trace.append({
                "event": "reread",
                "task_id": task.task_id,
                "adjacent": task.adjacent,
                "requested_ids": list(task.reread_ids),
                "hit_ids": [chunk.chunk_id for chunks in rereads.values() for chunk in chunks],
            })
        for query in task.queries:
            for document_id in task.document_ids:
                key = (query.casefold(), document_id, tuple(sorted(task.section_ids)))
                if key in state.cache:
                    budget.cache_hits += 1
                    hits, exact = state.cache[key]
                    cache_hit = True
                else:
                    budget.begin_corpus_operation()
                    hits = [
                        hit for hit in corpus.search(query, (document_id,), task.section_ids, task.passages or limits.passages_per_call)
                        if hit.chunk.document_id == document_id
                        and corpus.get_chunk(hit.chunk.chunk_id) == hit.chunk
                        and (not allowed_sections or hit.chunk.section_id.lower() in allowed_sections)
                    ]
                    exact = corpus.exact_line(query, document_id, task.section_ids)
                    state.cache[key] = hits, exact
                    cache_hit = False
                state.searched.add(document_id)
                context = None
                if exact is not None:
                    match, table_row = exact
                    exact_matches[document_id].append(match)
                    state.retrieved.add(document_id)
                    if table_row:
                        context = corpus.neighbor(match, "before")
                        if context is not None:
                            exact_context[document_id].append(context)
                state.trace.append({
                    "event": "retrieval",
                    "task_id": task.task_id,
                    "query": query,
                    "document_id": document_id,
                    "section_ids": list(task.section_ids),
                    "cache_hit": cache_hit,
                    "hit_ids": [hit.chunk.chunk_id for hit in hits],
                    "exact_hit_id": exact[0].chunk_id if exact else None,
                    "exact_context_id": context.chunk_id if context else None,
                })
                for hit in hits:
                    state.retrieved.add(hit.chunk.document_id)
                by_filing[document_id][query.casefold()] = hits
    except BudgetExceeded as exc:
        _record_unreached(task, state)
        if exc.code != "corpus_operation_limit":
            raise
        state.corpus_limited = True

    filing_lists = []
    for document_id in task.document_ids:
        rankings = by_filing[document_id]
        primary = next((hits for hits in rankings.values() if hits), [])
        primary_chunk = [primary[0].chunk] if primary else []
        if len(rankings) > 1:
            ranked = [hit.chunk for hit in reciprocal_rank_fusion(rankings)]
        else:
            ranked = [hit.chunk for hit in primary]
        # Deduplicate before interleaving so repeated hits cannot skew filing balance.
        priority = rereads[document_id] + exact_matches[document_id] + exact_context[document_id] + primary_chunk + ranked
        filing_lists.append(list({chunk.chunk_id: chunk for chunk in priority}.values()))
    ordered: list[Chunk] = []
    seen: set[str] = set()
    for chunk in _interleave(filing_lists):
        if chunk.chunk_id in seen:
            continue
        ordered.append(chunk)
        seen.add(chunk.chunk_id)
        if len(ordered) >= (task.passages or limits.passages_per_call):
            break
    state.trace.append({
        "event": "evidence_window",
        "task_id": task.task_id,
        "chunk_ids": [chunk.chunk_id for chunk in ordered],
    })
    return ordered


def _output_cap(limits: ResourceLimits, stage: str) -> int:
    return min(limits.max_output_tokens, {"plan": 900, "investigate": 1600, "aggregate": 1800}.get(
        stage, limits.max_output_tokens,
    ))


def _synthesis_input_cap(limits, assigned: int) -> int:
    # Room for compact conclusions, metadata, and a selection of original excerpts.
    target = max(3600, 1600 + 240 * assigned) if assigned else 1600
    return min(12_000, target, limits.max_tokens // 5)


def _protect_synthesis(budget, scope, *, required: int, aggregates: int, task_cost: int = 700 + 1600) -> int:
    limits = budget.limits
    attempts = max(0, limits.max_provider_attempts - budget.provider_attempts)
    if not attempts or (required and attempts == 1):
        budget.tail = ()
        return 0
    out = _output_cap(limits, "answer")
    incoming = _synthesis_input_cap(limits, len(scope.filings)) + _RETRY_INPUT_MARGIN
    budget.tail = ((incoming, out),)
    spare = attempts - required - 1
    initial_floor = required * task_cost
    if (spare > 0 and limits.max_retries
            and budget.input_tokens_available(out) - initial_floor >= incoming + 1800):
        budget.tail += ((incoming, out),)
        spare -= 1
    aggregate_reserve = (_AGGREGATION_INPUT_CAP, _output_cap(limits, "aggregate"))
    affordable = (budget.input_tokens_available(0) - initial_floor) // sum(aggregate_reserve)
    slots = min(max(0, spare), aggregates, max(0, affordable))
    budget.tail += (aggregate_reserve,) * slots
    return slots


def _local_findings(state: RunState) -> list[Finding]:
    return dedupe([finding for findings in state.local_answers.values() for finding in findings])


def _company_groups(findings: list[Finding]) -> dict[tuple[str, ...], list[Finding]]:
    groups: dict[tuple[str, ...], list[Finding]] = defaultdict(list)
    for finding in findings:
        groups[tuple(sorted({chunk.ticker for chunk in finding.evidence}))].append(finding)
    return groups


def _aggregation_batches(question, state, scope, limits, *, input_cap=None) -> list[list[Finding]]:
    findings = _local_findings(state)
    if not findings:
        return []
    if input_cap is None:
        input_cap = _synthesis_input_cap(limits, len(scope.filings))
    aliases = evidence_aliases(chunk.chunk_id for finding in findings for chunk in finding.evidence)
    system, user = synthesize_prompt(
        question, findings, final=True, output_tokens=_output_cap(limits, "answer"), aliases=aliases,
        coverage_facts=_coverage_note(state, scope), gaps=_current_gaps(state),
    )
    if estimate_input_tokens(system, user) <= input_cap:
        return []
    groups = list(_company_groups(findings).values())
    width = max(2, limits.aggregate_threshold)
    return [
        [finding for group in groups[start:start + width] for finding in group]
        for start in range(0, len(groups), width)
    ]


def _current_gaps(state: RunState) -> list[str]:
    return list(dict.fromkeys(gap for gaps in state.local_gaps.values() for gap in gaps))


def _final_input_cap(budget, scope, slots):
    slots = max(1, slots)
    available = budget.input_tokens_available(_output_cap(budget.limits, "answer") * slots)
    available += sum(incoming + outgoing for incoming, outgoing in budget.tail)
    return min(_synthesis_input_cap(budget.limits, len(scope.filings)), available // slots - _RETRY_INPUT_MARGIN)


def _synthesis_packet(question, findings, *, final, coverage, gaps, input_cap, output_tokens):
    """Fit complete conclusions first, then add source excerpts within the same cap."""

    def render(selected, sources=(), gaps=()):
        aliases = evidence_aliases(chunk.chunk_id for finding in selected for chunk in finding.evidence)
        system, user = synthesize_prompt(
            question, selected, final=final, output_tokens=output_tokens, coverage_facts=coverage,
            aliases=aliases, sources=sources, gaps=gaps,
        )
        return system, user, aliases

    groups = _company_groups(findings)
    selected = []
    source_cap = max(0, min(input_cap // 4, 1800 if final else 2600))
    findings_cap = input_cap if final else input_cap - source_cap
    for finding in _interleave(list(groups.values())):
        system, user, _ = render([*selected, finding])
        if estimate_input_tokens(system, user) <= findings_cap:
            selected.append(finding)
    selected_gaps = []
    for gap in gaps:
        system, user, _ = render(selected, gaps=[*selected_gaps, gap])
        if estimate_input_tokens(system, user) <= findings_cap:
            selected_gaps.append(gap)
    system, user, _ = render(selected, gaps=selected_gaps)
    # Samples let the model check important original evidence without resending the corpus.
    by_document = defaultdict(dict)
    for finding in selected:
        for chunk in finding.evidence:
            by_document[chunk.document_id][chunk.chunk_id] = chunk
    source_budget = min(input_cap - estimate_input_tokens(system, user), source_cap)
    sources = []
    candidates = _interleave([list(chunks.values()) for chunks in by_document.values()])
    needs_check = {chunk.chunk_id for finding in selected if finding.uncertainty for chunk in finding.evidence}
    confirmed_uses = Counter(chunk.chunk_id for finding in selected if not finding.uncertainty for chunk in finding.evidence)
    for chunk in sorted(candidates, key=lambda chunk: (
        chunk.chunk_id not in needs_check, confirmed_uses[chunk.chunk_id] if chunk.chunk_id in needs_check else 0,
    )):
        cost = estimate_input_tokens("", chunk.text) + 24
        if cost <= source_budget:
            sources.append(chunk)
            source_budget -= cost
    return (*render(selected, sources, selected_gaps), selected)


def _aggregate(question, client, budget, state, limits, scope):
    working = _local_findings(state)
    if not working:
        return None
    _protect_synthesis(budget, scope, required=0, aggregates=0)
    batches = _aggregation_batches(
        question, state, scope, limits, input_cap=_final_input_cap(budget, scope, len(budget.tail)),
    )
    aggregate_slots = _protect_synthesis(budget, scope, required=0, aggregates=len(batches))
    reserve = budget.tail
    finish = reserve[:len(reserve) - aggregate_slots]
    consolidated = []
    superseded = set()
    for index, piece in enumerate(batches[:aggregate_slots]):
        # Release only this batch's allowance. Later consolidation and finalization keep theirs.
        budget.tail = finish + reserve[len(finish) + index + 1:]
        max_output = _output_cap(limits, "aggregate")
        input_cap = min(_AGGREGATION_INPUT_CAP, budget.input_tokens_available(max_output))
        system, user, aliases, selected = _synthesis_packet(
            question, piece, final=False, coverage="", gaps=(), input_cap=input_cap, output_tokens=max_output,
        )
        task_id = f"agg-1-{index}"
        completion = None
        if selected:
            completion = _complete(
                client, budget, state, stage="aggregate", task_id=task_id, system=system, user=user,
                aliases=aliases, retries=0, timeout_cap=budget.request_window(len(reserve)),
            )
        allowed = {chunk.chunk_id: chunk for finding in selected for chunk in finding.evidence}
        summaries, problems = _consolidated_findings(completion, allowed, aliases)
        _note_problems(state, problems)
        # Keep local conclusions that still cover an omitted filing or period.
        represented = {chunk.document_id for finding in summaries for chunk in finding.evidence}
        replaced = [
            finding for finding in piece
            if not finding.uncertainty and all(chunk.document_id in represented for chunk in finding.evidence)
        ]
        compressed = (
            0 < len(summaries) < len(replaced)
            and sum(len(finding.claim) for finding in summaries) < sum(len(finding.claim) for finding in replaced)
        )
        status = "unavailable"
        if compressed:
            status = "recovered" if completion.truncated else "complete"
        state.trace.append({
            "event": "aggregation_input", "task_id": task_id,
            "available_findings": len(piece), "selected_findings": len(selected),
            "summary_findings": len(summaries) if compressed else 0,
            "replaced_findings": len(replaced) if compressed else 0,
            "status": status,
        })
        if not compressed:
            state.unresolved.append(f"Aggregation batch {index + 1} did not yield a usable reduction. Its local answers remain available.")
            continue
        if completion.truncated:
            state.unresolved.append(f"Aggregation batch {index + 1} reached its output limit. Kept complete cited conclusions.")
        consolidated.extend(summaries)
        superseded.update(finding.key() for finding in replaced)
    if len(batches) > aggregate_slots:
        state.trace.append({"event": "aggregation_budget", "planned": len(batches), "admitted": aggregate_slots})
    working = dedupe(consolidated + [finding for finding in working if finding.key() not in superseded])
    final_slots = len(finish)
    budget.tail = ()
    max_output = _output_cap(limits, "answer")
    input_cap = _final_input_cap(budget, scope, final_slots)
    system, user, aliases, selected = _synthesis_packet(
        question, working, final=True, coverage=_coverage_note(state, scope),
        gaps=_current_gaps(state),
        input_cap=input_cap, output_tokens=max_output,
    )
    if len(selected) < len(working):
        state.synthesis_omissions = len(working) - len(selected)
        state.unresolved.append("The synthesis context limit omitted some local conclusions. See the research report.")
    if not selected:
        if not final_slots:
            state.stopped_reason = state.stopped_reason or "provider_attempt_limit"
        elif input_cap < 0:
            state.stopped_reason = state.stopped_reason or "token_limit"
        return None
    state.synthesis_findings = selected
    state.synthesis_scope = {chunk.chunk_id: chunk for finding in selected for chunk in finding.evidence}
    state.synthesis_aliases = aliases
    return _complete(
        client, budget, state, stage="answer", task_id="answer", system=system, user=user, aliases=aliases,
        retries=max(0, final_slots - 1), timeout_cap=budget.request_window(max(0, final_slots - 1)),
        retry_prompt=final_retry_prompt(user, max_output),
    )


def _complete(client, budget, state, *, stage, task_id, system, user, aliases=None, retries=None,
              timeout_cap=None, retry_prompt=None, max_output=None, label=""):
    if aliases is not None:
        state.trace.append({"event": "evidence_aliases", "stage": stage, "task_id": task_id, "aliases": aliases})
    call_started = perf_counter()
    result = None
    try:
        complete = client.complete_text if stage in {"aggregate", "answer"} else client.complete_json
        result = complete(
            stage=stage, system=system, user=user, budget=budget, trace=state.trace, task_id=task_id,
            max_output_tokens=max_output or _output_cap(budget.limits, stage), timeout_cap=timeout_cap,
            retries=retries, retry_prompt=retry_prompt,
        )
    except BudgetExceeded as exc:
        if stage != "aggregate":
            state.stopped_reason = state.stopped_reason or exc.code
        state.unresolved.append(f"Stopped {stage}: {exc.code}.")
    if state.progress is not None:
        now = perf_counter()
        name = " ".join(part for part in (stage, task_id or "", label) if part)
        state.progress(
            f"[{name}] {now - call_started:.1f}s call | {now - state.started:.0f}s elapsed | "
            f"{budget.input_tokens + budget.output_tokens:,} tokens" + ("" if result is not None else " | no usable reply")
        )
    return result


def _stop(state: RunState, task: Task, code: str, *, record: bool = True) -> None:
    state.stopped_reason = code
    state.unresolved.append(f"Stopped before {task.task_id}: {code}.")
    _record_unreached(task, state)
    if record:
        state.tasks.append(task.record("skipped_budget"))


def _normalize_citation_markers(text: str) -> str:
    return _GROUPED_ALIASES.sub(
        lambda match: " ".join(f"[chunk:{alias.strip()}]" for alias in match[1].split(",")), text,
    )


def _consolidated_findings(completion: TextCompletion | None, allowed: dict[str, Chunk],
                           aliases: dict[str, str]) -> tuple[list[Finding], list[str]]:
    """Read cited lines. A cut-off or uncited line cannot replace local research."""

    if completion is None:
        return [], []
    lines = _normalize_citation_markers(completion.text).splitlines()
    if completion.truncated:
        lines = lines[:-1]
    findings = []
    for line in lines:
        line = line.strip().removeprefix("- ").strip()
        if not line or line.startswith(("#", "|")):
            continue
        groups = _citation_groups(line)
        if groups and all(claim.strip() and ids for claim, ids in groups):
            findings.append({
                "claim": CITATION_PATTERN.sub("", line),
                "evidence_ids": [ident for _, ids in groups for ident in ids],
            })
    return findings_from_payload(parse_payload({"findings": findings}), allowed, aliases=aliases)


def _publish(question: str, state: RunState, scope: ResolvedScope,
             completion: TextCompletion | None, budget: Budget) -> ResearchResponse:
    text = completion.text if completion else ""
    suffix = _JSON_SUFFIX.search(text)
    if suffix:
        text = text[:suffix.start()].rstrip()
        state.unresolved.append("Ignored an unexpected JSON block in final synthesis.")
    text = _normalize_citation_markers(text)
    aliases = state.synthesis_aliases
    text = CITATION_PATTERN.sub(lambda match: f"[chunk:{aliases.get(match[1], match[1])}]", text)
    if completion and completion.truncated:
        text = _truncated_markdown(text)
        state.unresolved.append("Final synthesis reached its output limit.")
    allowed = state.synthesis_scope
    invalid = set(extract_citation_ids(text)) - allowed.keys()
    previous_removed = len(state.removed_components)
    answer, removed = _drop_ungrounded(text, set(allowed))
    state.removed_components.extend(removed)
    answer = _without_empty_markdown(_drop_rejected_results(answer, state).splitlines())
    valid = [allowed[ident] for ident in extract_citation_ids(answer)]
    if budget.token_overrun:
        state.unresolved.append("Provider-reported usage exceeded the global token limit.")
        state.stopped_reason = state.stopped_reason or "token_limit"
    if budget.output_cap_exceeded_attempts:
        state.unresolved.append("A provider reply exceeded its requested output token ceiling.")
    if valid:
        if completion and completion.truncated:
            state.synthesis_status = "recovered"
            answer = "**Partial answer recovered from truncated synthesis**\n\n" + answer
        else:
            filtered = len(state.removed_components) > previous_removed or suffix is not None
            state.synthesis_status = "filtered" if filtered else "complete"
    else:
        answer, valid = _partial_answer(_local_findings(state))
        if valid:
            state.synthesis_status = "fallback"
            state.unresolved.append("Final synthesis was unavailable. The answer includes a small selection of local conclusions.")
            answer = "**Partial answer from local research**\n\n" + answer
        elif state.findings:
            answer = "A cited synthesis was unavailable. The research report contains the available findings."
    if valid:
        answer = _soften_absence(answer, {**state.inspected, **state.synthesis_scope}, state)
    if not scope.filings:
        answer = _abstention(scope)
    elif valid and scope.missing:
        answer = ("**Outside the corpus.** Not available: " + ", ".join(scope.missing)
                  + ". The answer covers only filings in the corpus.\n\n" + answer)
    state.coverage_status, state.coverage_reasons = _coverage_status(state, scope)
    return ResearchResponse(
        question=question.strip(), answer=answer + "\n\n" + _coverage_note(state, scope, final=True),
        strategy="rlm", citations=valid, verification_status=_status(valid, invalid, state, scope),
    )


def _abstention(scope: ResolvedScope) -> str:
    if scope.missing:
        return ("Insufficient evidence: the corpus does not include the requested sources ("
                + ", ".join(scope.missing) + "), so it cannot answer this question.")
    return "Insufficient evidence: no filings in the corpus match the company and year scope of this question."


def _soften_absence(answer: str, pool: dict[str, Chunk], state: RunState) -> str:
    """Turn filing-level absence claims into statements about the reviewed excerpts.

    A phrase stays when the sentence already says it is about excerpts, or when a passage cited
    for it states the absence itself (for example an Item 1C that reads "Not applicable").
    """

    def soften(text: str, ids: list[str], base: int, original: str) -> str:
        if any(
            ident in pool and (_PASSAGE_STATES_ABSENCE.search(pool[ident].text) or _ABSENCE.search(pool[ident].text))
            for ident in ids
        ):
            return text

        def replace_match(match: re.Match) -> str:
            # The sentence may start in an earlier citation segment of the same line.
            at = base + match.start()
            ends = [stop.end() for stop in _SENTENCE_END.finditer(original)]
            first = max((end for end in ends if end <= at), default=0)
            last = min((end for end in ends if end > at + len(match[0])), default=len(original))
            if _HEDGED.search(original[first:last]):
                return match[0]
            phrase = match[0].lower()
            state.softened_absences += 1
            if phrase.startswith(("do", "does", "did")):
                return "did not show, in the reviewed excerpts,"
            if phrase.endswith(" no"):
                return "showed, in the reviewed excerpts, no"
            if phrase.startswith("no "):
                return f"{match[0]} in the reviewed excerpts"
            return "not shown in the reviewed excerpts of"

        return _ABSENCE.sub(replace_match, text)

    lines = []
    for line in answer.splitlines():
        spans: list[list] = []
        cursor = 0
        for match in CITATION_PATTERN.finditer(line):
            segment = line[cursor:match.start()]
            if segment.strip(" \t,;") or not spans:
                spans.append([cursor, match.start(), [match.group(1)]])
            else:
                spans[-1][2].append(match.group(1))
            cursor = match.end()
        if not spans:
            spans = [[0, len(line), []]]
        original = line
        for start, end, ids in reversed(spans):
            line = line[:start] + soften(line[start:end], ids, start, original) + line[end:]
        lines.append(line)
    if state.softened_absences:
        state.trace.append({"event": "absence_softened", "count": state.softened_absences})
    return "\n".join(lines)


def _coverage_status(state: RunState, scope: ResolvedScope) -> tuple[str, list[str]]:
    """Complete means no work was skipped or stopped and every assigned filing was analyzed."""

    reasons = []
    if state.stopped_reason:
        reasons.append(f"research stopped early ({state.stopped_reason})")
    skipped = sum(
        task["status"] in _SKIPPED
        and not (task["status"] == "provider_failed" and all(ident in state.delivered for ident in task["document_ids"]))
        for task in state.tasks
    )
    if skipped:
        reasons.append(f"{skipped} investigation task(s) skipped or failed")
    labels = _filing_labels(scope)
    unanalyzed = [labels[filing.document_id] for filing in scope.filings if filing.document_id not in state.delivered]
    if unanalyzed:
        shown = ", ".join(unanalyzed[:4]) + (f" (+{len(unanalyzed) - 4} more)" if len(unanalyzed) > 4 else "")
        reasons.append(f"filings not analyzed: {shown}")
    if scope.missing:
        reasons.append("requested sources outside the corpus: " + ", ".join(scope.missing[:4]))
    if state.synthesis_status != "complete" or state.synthesis_omissions:
        reasons.append(f"synthesis {state.synthesis_status}")
    return ("partial" if reasons else "complete"), reasons


def _filing_labels(scope: ResolvedScope) -> dict[str, str]:
    return {filing.document_id: f"{filing.company_name} FY{filing.fiscal_year}" for filing in scope.filings}


def _truncated_markdown(text: str) -> str:
    earlier, _, tail = text.rpartition("\n")
    if tail.lstrip().startswith("|"):
        # A complete table row must close, including its final column.
        return text if tail.rstrip().endswith("|") else earlier
    # The last line may contain multiple conclusions. Keep closed sentences
    # with closed citation markers and leave any trailing fragment out.
    complete = [
        clause.strip() + " " + " ".join(f"[chunk:{ident}]" for ident in ids)
        for clause, ids in _citation_groups(tail) if ids and clause.rstrip().endswith((".", "!", "?"))
    ]
    return "\n".join(part for part in (earlier, " ".join(complete)) if part)


def _drop_ungrounded(answer: str, valid_ids: set[str]) -> tuple[str, list[str]]:
    """Keep independently cited Markdown units with entirely available provenance."""

    kept_lines = []
    removed = []
    lines = []
    for line in answer.splitlines():
        if (lines and lines[-1].strip() and CITATION_PATTERN.search(line)
                and not CITATION_PATTERN.sub("", line).strip()):
            lines[-1] += " " + line.strip()
        else:
            lines.append(line)
    for index, line in enumerate(lines):
        grouped = _citation_groups(line)
        if not grouped:
            text = line.strip()
            table_header = text.startswith("|") and index + 1 < len(lines) and _TABLE_SEPARATOR.fullmatch(lines[index + 1].strip())
            if text.startswith("**Coverage.**") or re.fullmatch(r"(?:-{3,}|_{3,}|\*{3,})", text):
                continue
            if (not text or _HEADING.match(text)
                    or table_header or _TABLE_SEPARATOR.fullmatch(text)
                    or (text.startswith("**") and text.endswith(":**"))):
                kept_lines.append(line)
            else:
                removed.append(text[:240])
            continue
        if all(idents and set(idents) <= valid_ids for _, idents in grouped):
            kept_lines.append(line)
            continue
        if line.lstrip().startswith("|"):
            removed.append(line.strip()[:240])
            continue
        kept = []
        for text, idents in grouped:
            if idents and set(idents) <= valid_ids:
                kept.append((text + " " + " ".join(f"[chunk:{ident}]" for ident in idents)).strip())
            else:
                removed.append(text.strip()[:240] or "Unavailable citation")
        if kept:
            kept_lines.append(" ".join(kept))
    return "\n".join(kept_lines).strip(), removed


def _without_empty_markdown(lines: list[str]) -> str:
    for index in range(len(lines) - 2, -1, -1):
        if (index + 1 < len(lines) and lines[index].lstrip().startswith("|")
                and _TABLE_SEPARATOR.fullmatch(lines[index + 1].strip())):
            next_line = lines[index + 2].strip() if index + 2 < len(lines) else ""
            if not next_line.startswith("|"):
                del lines[index:index + 2]
    for index in range(len(lines) - 1, -1, -1):
        heading = _HEADING.match(lines[index].strip())
        if heading:
            following = next((line.strip() for line in lines[index + 1:] if line.strip()), "")
            next_heading = _HEADING.match(following)
            if not following or (next_heading and len(next_heading[1]) <= len(heading[1])):
                del lines[index]
    return re.sub(r"\n{3,}", "\n\n", "\n".join(lines).strip())


def _drop_rejected_results(answer: str, state: RunState) -> str:
    if not state.rejected_results:
        return answer
    supported = defaultdict(list)
    for finding in state.synthesis_findings:
        if finding.uncertainty:
            continue
        for chunk in finding.evidence:
            supported[chunk.chunk_id].append(finding.claim)
    kept = []
    for line in answer.splitlines():
        ids = extract_citation_ids(line)
        prose = CITATION_PATTERN.sub("", line)
        disputed = set().union(*(state.rejected_results.get(ident, ()) for ident in ids))
        if any(
            number_in_text(abs(value), prose)
            and not any(number_in_text(abs(value), claim) for ident in ids for claim in supported[ident])
            for value in disputed
        ):
            _note_problems(state, [f"Removed a synthesis statement repeating a rejected calculation: {line[:240]}"])
        else:
            kept.append(line)
    return "\n".join(kept).strip()


def _citation_groups(line: str) -> list[list]:
    """Pair each citation with the text since the previous citation."""

    matches = list(CITATION_PATTERN.finditer(line))
    if not matches:
        return []
    grouped: list[list] = []
    cursor = 0
    for match in matches:
        text = line[cursor:match.start()]
        ident = match.group(1)
        if text.strip(" \t,;") or not grouped:
            grouped.append([text, [ident]])
        else:
            grouped[-1][1].append(ident)
        cursor = match.end()
    tail = line[cursor:]
    if tail.strip():
        if re.search(r"\w", tail):
            grouped.append([tail, []])
        else:
            grouped[-1][0] += tail
    return grouped


def _partial_answer(findings: list[Finding]) -> tuple[str, list[Chunk]]:
    lines = []
    citations: dict[str, Chunk] = {}
    remaining = 2200
    for finding in _interleave(list(_company_groups(findings).values())):
        text = CITATION_PATTERN.sub("", working_text(finding)).strip()
        refs = " ".join(f"[chunk:{chunk.chunk_id}]" for chunk in finding.evidence)
        line = f"- {text} {refs}"
        if len(line) > remaining or not text:
            continue
        lines.append(line)
        remaining -= len(line) + 1
        citations.update((chunk.chunk_id, chunk) for chunk in finding.evidence)
        if len(lines) == 4:
            break
    return ("\n".join(lines), list(citations.values())) if lines else (_FALLBACK, [])


def _status(valid, invalid, state: RunState, scope: ResolvedScope) -> str:
    if not valid:
        return "unsupported"
    assigned = {filing.document_id for filing in scope.filings}
    not_searched = [document_id for document_id in assigned if document_id not in state.searched]
    no_hits = [
        document_id for document_id in assigned
        if document_id in state.searched and document_id not in state.retrieved
    ]
    analysis_gaps = [
        document_id for document_id in assigned
        if document_id in state.retrieved and document_id not in state.delivered
    ]
    incomplete = bool(
        invalid or state.stopped_reason or scope.missing or state.unresolved
        or not_searched or no_hits or analysis_gaps or state.not_reached or state.removed_components
        or state.synthesis_status != "complete"
    )
    return "partial" if incomplete else "not_checked"


def _eligible_chunks(corpus: CorpusView, scope: ResolvedScope) -> int:
    documents = {filing.document_id for filing in scope.filings}
    return sum(
        chunk.document_id in documents and (not scope.explicit_section_ids or chunk.section_id.lower() in scope.explicit_section_ids)
        for chunk in corpus.chunks
    )


def _coverage_note(state: RunState, scope: ResolvedScope, *, final: bool = False) -> str:
    labels = _filing_labels(scope)
    assigned = [filing.document_id for filing in scope.filings]
    assigned_set = set(assigned)
    searched = state.searched & assigned_set
    no_hits = [document_id for document_id in assigned if document_id in searched and document_id not in state.retrieved]
    not_searched = [document_id for document_id in assigned if document_id not in state.searched]
    gaps = [
        document_id for document_id in assigned
        if document_id in state.retrieved and document_id not in state.delivered
    ]
    with_findings = {chunk.document_id for finding in state.findings for chunk in finding.evidence}
    lines = [
        f"**Coverage.** Excerpts were reviewed for {len(state.delivered & assigned_set)} of {len(assigned)} assigned filings. "
        f"Accepted findings cite {len(with_findings & assigned_set)} assigned filings. "
        f"The sample contains {len(state.inspected)} of {state.eligible_chunks} eligible chunks."
    ]
    for documents, label in (
        (no_hits, "No passages retrieved"),
        (not_searched, "Assigned filings not searched"),
        (gaps, "Retrieved passages not analyzed"),
    ):
        if documents:
            shown = ", ".join(labels.get(ident, ident) for ident in documents[:4])
            extra = f" (+{len(documents) - 4} more)" if len(documents) > 4 else ""
            lines.append(f"{label} ({shown}{extra}).")
    if no_hits:
        lines.append("A retrieval miss is not evidence that the filing lacks the disclosure.")
    if scope.missing:
        shown = ", ".join(scope.missing[:4])
        extra = f" (+{len(scope.missing) - 4} more)" if len(scope.missing) > 4 else ""
        lines.append(f"Requested sources unavailable in the corpus ({shown}{extra}).")
    if any(problem.startswith(REJECTED_CALCULATION) for problem in state.removed_components):
        lines.append("An unverified calculation was omitted.")
    if state.stopped_reason:
        lines.append(f"Research stopped early: {state.stopped_reason}.")
    if final:
        lines.append(
            "Coverage status: " + state.coverage_status
            + (f" ({'; '.join(state.coverage_reasons)})." if state.coverage_reasons else ".")
        )
    lines.append("This answer is not an exhaustive review of the assigned filings.")
    return " ".join(lines)


def _authorized(corpus: CorpusView, document_ids: Sequence[str]) -> str:
    labels = []
    for document_id in document_ids:
        filing = corpus.filing(document_id)
        if filing is None:
            labels.append(document_id)
        else:
            labels.append(f"{filing.ticker} {filing.fiscal_year} | {filing.company_name} | `{filing.document_id}`")
    return "\n" + "\n".join(f"- {label}" for label in labels)


def _report(question, question_id, model_name, retrieval_mode, limits, budget, state, scope, partitions, response, elapsed) -> dict:
    assigned = [filing.document_id for filing in scope.filings]
    with_findings = {chunk.document_id for finding in state.findings for chunk in finding.evidence}
    cost = budget.approximate_cost_usd()
    return {
        "question_id": question_id,
        "question": question.strip(),
        "strategy": "rlm",
        "model_name": model_name,
        "retrieval_mode": retrieval_mode,
        "limits": limits.model_dump(),
        "scope": {
            "scope_source": scope.scope_source,
            "objective": scope.objective,
            "criteria": list(scope.criteria),
            "queries": list(scope.queries),
            "queries_omitted": scope.queries_omitted,
            "section_ids": list(scope.section_ids),
            "explicit_section_ids": list(scope.explicit_section_ids),
            "missing": list(scope.missing),
            "assigned_documents": [
                evidence_record_filing(corpus_filing)
                for corpus_filing in scope.filings
            ],
        },
        "partitions": [
            {
                "partition_id": partition.partition_id,
                "document_ids": list(partition.document_ids),
                "tickers": list(partition.tickers),
                "fiscal_years": list(partition.fiscal_years),
            }
            for partition in partitions
        ],
        "tasks": state.tasks,
        "inspected_evidence_ids": list(state.inspected),
        "findings": [finding_record(finding) for finding in dedupe(state.findings)],
        "local_answers": [{
            "task_id": task_id,
            "findings": [finding_record(finding) for finding in findings],
            "unresolved": list(state.local_gaps.get(task_id, ())),
        } for task_id, findings in state.local_answers.items()],
        "synthesis": {
            "status": state.synthesis_status,
            "input_findings": len(state.synthesis_findings),
            "omitted_conclusions": state.synthesis_omissions,
        },
        "coverage": {
            "assigned_documents": assigned,
            "searched_documents": sorted(state.searched),
            "retrieved_documents": sorted(state.retrieved),
            "analyzed_documents": sorted(state.delivered),
            "documents_with_findings": sorted(with_findings),
            "analyzed_sections": [
                {"document_id": document, "section_id": section}
                for document, section in sorted({(chunk.document_id, chunk.section_id) for chunk in state.inspected.values()})
            ],
            "distinct_chunks_analyzed": len(state.inspected),
            "eligible_chunks": state.eligible_chunks,
            "sampling": "selected excerpts",
        },
        "max_depth_attempted": max((task["depth"] for task in state.tasks if task["status"] in
                                    {"completed", "provider_failed"}), default=0),
        "answer": response.answer,
        "provider_attempts": budget.provider_attempts,
        "input_tokens": budget.input_tokens,
        "output_tokens": budget.output_tokens,
        "total_tokens": budget.input_tokens + budget.output_tokens,
        "estimated_input_tokens": budget.estimated_input_tokens,
        "reserved_output_tokens": budget.reserved_output_tokens,
        "token_overrun": budget.token_overrun,
        "input_estimate_exceeded_attempts": budget.input_estimate_exceeded_attempts,
        "output_cap_exceeded_attempts": budget.output_cap_exceeded_attempts,
        "unknown_usage_attempts": budget.unknown_usage_attempts,
        "unknown_usage_reserved_tokens": budget.unknown_usage_reserved_tokens,
        "corpus_operations": budget.corpus_operations,
        "cache_hits": budget.cache_hits,
        "latency_seconds": round(elapsed, 6),
        "approximate_cost_usd": None if cost is None else round(cost, 6),
        "incomplete": {
            "stopped_reason": state.stopped_reason,
            "unresolved": list(dict.fromkeys(state.unresolved)),
            "documents_not_searched": [document_id for document_id in assigned if document_id not in state.searched],
            "documents_without_passages": [
                document_id for document_id in assigned
                if document_id in state.searched and document_id not in state.retrieved
            ],
            "documents_not_analyzed": [
                document_id for document_id in assigned
                if document_id in state.retrieved and document_id not in state.delivered
            ],
            "reviewed_documents_without_findings": [
                document_id for document_id in assigned
                if document_id in state.delivered and document_id not in with_findings
            ],
            "documents_not_reached": [document_id for document_id in assigned if document_id in state.not_reached],
            "removed_components": list(state.removed_components),
            "token_overrun": budget.token_overrun,
        },
        "errors": list(dict.fromkeys(budget.errors)),
        "first_pass": state.first_pass,
        "coverage_status": state.coverage_status,
        "coverage_reasons": list(state.coverage_reasons),
        "verification_status": response.verification_status,
        "citation_ids": [chunk.chunk_id for chunk in response.citations],
    }


def evidence_record_filing(filing) -> dict:
    return {
        "document_id": filing.document_id,
        "ticker": filing.ticker,
        "company_name": filing.company_name,
        "fiscal_year": filing.fiscal_year,
        "source_url": filing.source_url,
    }


def _persist(report: dict, state: RunState, report_path: str | None, trace_path: str | None) -> None:
    if report_path:
        error = write_json(report_path, report)
        if error:
            message = f"report_persist_failed: {error}"
            report["errors"].append(message)
            state.trace.append({"event": "persist_error", "target": "report", "error": error})
    if trace_path:
        error = write_jsonl(trace_path, state.trace)
        if error:
            message = f"trace_persist_failed: {error}"
            report["errors"].append(message)
            state.trace.append({"event": "persist_error", "target": "trace", "error": error})
