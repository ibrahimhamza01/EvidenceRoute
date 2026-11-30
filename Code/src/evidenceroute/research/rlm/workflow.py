"""Bounded recursive research over a read-only SEC corpus.

Planning and aggregation spend provider attempts. Investigation depth starts at
1 for each partition. Follow-ups are the next breadth-first wave, so every
assigned partition is visited before a follow-up from an earlier partition.
"""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from hashlib import sha256
from time import perf_counter

from evidenceroute.research.citations import CITATION_PATTERN, extract_citation_ids
from evidenceroute.research.rlm.corpus import CorpusView
from evidenceroute.research.rlm.findings import (
    Finding,
    check_calculation,
    dedupe,
    finding_record,
    findings_from_payload,
    parse_payload,
)
from evidenceroute.research.rlm.limits import Budget, BudgetExceeded, ResourceLimits
from evidenceroute.research.rlm.partition import partition_filings
from evidenceroute.research.rlm.prompts import investigate_prompt, plan_prompt, synthesize_prompt
from evidenceroute.research.rlm.provider import JsonClient, Transport
from evidenceroute.research.rlm.report import write_json, write_jsonl
from evidenceroute.research.rlm.scope import ResolvedScope, resolve_scope
from evidenceroute.schemas import Chunk, ResearchResponse

_FALLBACK = "The research did not produce cited findings for this question."


@dataclass
class Task:
    task_id: str
    objective: str
    document_ids: tuple[str, ...]
    queries: tuple[str, ...]
    depth: int
    parent_id: str | None
    reread_ids: tuple[str, ...] = ()
    section_ids: tuple[str, ...] = ()

    def signature(self) -> tuple:
        return (
            " ".join(self.objective.lower().split()),
            self.document_ids,
            tuple(query.lower() for query in self.queries),
            self.reread_ids,
            self.section_ids,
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
            "status": status,
            "evidence_ids": list(evidence_ids),
        }


@dataclass
class RunState:
    tasks: list[dict] = field(default_factory=list)
    findings: list[Finding] = field(default_factory=list)
    unresolved: list[str] = field(default_factory=list)
    trace: list[dict] = field(default_factory=list)
    inspected: list[str] = field(default_factory=list)
    searched: set[str] = field(default_factory=set)
    retrieved: set[str] = field(default_factory=set)
    delivered: set[str] = field(default_factory=set)
    stopped_reason: str | None = None
    not_reached: list[str] = field(default_factory=list)
    removed_components: list[str] = field(default_factory=list)
    skipped_optional: bool = False
    cache: dict = field(default_factory=dict)
    child_counter: int = 0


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
) -> ResearchResult:
    """Run one research question and return the answer, the report, and the trace."""

    if not question or not question.strip():
        raise ValueError("Question cannot be empty.")
    limits = limits or ResourceLimits()
    budget = Budget(limits, clock=clock)
    state = RunState()
    client = JsonClient(transport, model_name)
    started = perf_counter()
    question_id = question_id or sha256(question.strip().encode("utf-8")).hexdigest()[:16]

    scope = _plan(question, corpus, client, budget, state, limits)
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
    if state.stopped_reason is None:
        _investigate(question, corpus, client, budget, state, limits, scope, partitions)
    final_payload = None
    if state.stopped_reason is None:
        final_payload = _aggregate(question, corpus, client, budget, state, limits, scope)
    response = _publish(question, corpus, state, scope, final_payload, budget)
    report = _report(
        question, question_id, model_name, retrieval_mode, limits, budget, state, scope,
        partitions, response, perf_counter() - started,
    )
    _persist(report, state, report_path, trace_path)
    return ResearchResult(response, report, state.trace)


def _plan(question, corpus, client, budget, state, limits) -> ResolvedScope:
    system, user = plan_prompt(question, corpus.catalog())
    data = _complete(client, budget, state, stage="plan", task_id=None, system=system, user=user, limits=limits)
    if data is None and state.stopped_reason is None:
        state.unresolved.append("The planning call did not return a plan. Scope was taken from the question.")
    return resolve_scope(
        question, data, corpus.filings, corpus.section_ids, max_queries=limits.max_queries,
    )


def _investigate(question, corpus, client, budget, state, limits, scope, partitions) -> None:
    queries = scope.queries or (question.strip(),)
    wave = [
        Task(
            task_id=partition.partition_id,
            objective=scope.objective,
            document_ids=partition.document_ids,
            queries=queries,
            depth=1,
            parent_id=None,
            section_ids=scope.section_ids,
        )
        for partition in partitions
    ]
    seen: set[tuple] = set()
    while wave and state.stopped_reason is None:
        if wave[0].depth > 1 and not budget.final_reserve_available():
            state.unresolved.append("Skipped follow-ups to reserve the final synthesis.")
            for task in wave:
                state.tasks.append(task.record("skipped_budget"))
            break
        next_wave: list[Task] = []
        for task in wave:
            if state.stopped_reason is not None:
                state.tasks.append(task.record("skipped_budget"))
                continue
            next_wave.extend(_run_task(
                task, question, corpus, client, budget, state, limits, scope, seen,
            ))
        if state.stopped_reason is not None:
            for task in next_wave:
                state.tasks.append(task.record("skipped_budget"))
            break
        wave = next_wave


def _run_task(task, question, corpus, client, budget, state, limits, scope, seen) -> list[Task]:
    signature = task.signature()
    if signature in seen:
        state.tasks.append(task.record("skipped_duplicate"))
        return []
    seen.add(signature)
    if task.depth > limits.max_depth:
        state.unresolved.append(f"Skipped {task.task_id} because max_depth is {limits.max_depth}.")
        state.tasks.append(task.record("skipped_depth"))
        return []
    try:
        evidence = _collect_evidence(task, corpus, budget, state, limits)
    except BudgetExceeded as exc:
        _stop(state, task, exc.code)
        return []
    if not evidence:
        state.tasks.append(task.record("no_evidence"))
        return []
    system, user = investigate_prompt(
        question,
        task_id=task.task_id,
        objective=task.objective,
        criteria=scope.criteria,
        queries=task.queries,
        authorized=_authorized(corpus, task),
        passages=evidence,
    )
    data = _complete(
        client, budget, state, stage="investigate", task_id=task.task_id,
        system=system, user=user, limits=limits, reserve_final=task.depth > 1,
    )
    if state.stopped_reason is not None:
        state.tasks.append(task.record("skipped_budget"))
        return []
    if data is None:
        if state.skipped_optional:
            state.skipped_optional = False
            state.tasks.append(task.record("skipped_budget"))
            return []
        state.tasks.append(task.record("provider_failed"))
        return []
    for chunk in evidence:
        if chunk.chunk_id not in state.inspected:
            state.inspected.append(chunk.chunk_id)
        state.delivered.add(chunk.document_id)
    payload = parse_payload(data)
    state.unresolved.extend(payload.unresolved)
    allowed = {chunk.chunk_id: chunk for chunk in evidence}
    accepted, problems = findings_from_payload(payload, allowed)
    _note_problems(state, problems)
    state.findings.extend(accepted)
    state.tasks.append(task.record("completed", [chunk.chunk_id for chunk in evidence]))
    return _children(task, payload.follow_ups, corpus, state, limits)


def _children(parent: Task, follow_ups: list, corpus: CorpusView, state: RunState, limits: ResourceLimits) -> list[Task]:
    allowed = set(parent.document_ids)
    children = []
    for follow_up in follow_ups:
        if not isinstance(follow_up, dict):
            continue
        objective = " ".join(str(follow_up.get("objective") or "").split())
        if not objective:
            continue
        queries = []
        raw_queries = follow_up.get("queries")
        if isinstance(raw_queries, list):
            for query in raw_queries:
                text = " ".join(str(query).split())
                if text:
                    queries.append(text)
        if not queries:
            queries = [objective]
        queries = tuple(queries[:limits.max_queries])
        requested = follow_up.get("document_ids")
        if isinstance(requested, list) and any(str(item).strip() for item in requested):
            documents = []
            rejected = []
            for raw in requested:
                ident = str(raw).strip()
                if not ident:
                    continue
                if ident in allowed:
                    if ident not in documents:
                        documents.append(ident)
                else:
                    rejected.append(ident)
            if rejected:
                state.unresolved.append(
                    "A follow-up requested documents outside the authorized scope: " + ", ".join(rejected)
                )
            if not documents:
                continue
            document_ids = tuple(documents)
        else:
            document_ids = parent.document_ids
        child_sections = _child_sections(parent, follow_up, state)
        reread = []
        raw_reads = follow_up.get("evidence_ids")
        if isinstance(raw_reads, list):
            for raw in raw_reads:
                ident = str(raw).strip()
                chunk = corpus.get_chunk(ident)
                if chunk is None or chunk.document_id not in document_ids or ident in reread:
                    continue
                if child_sections and chunk.section_id.lower() not in child_sections:
                    continue
                reread.append(ident)
        state.child_counter += 1
        child = Task(
            task_id=f"{parent.task_id}.{state.child_counter}",
            objective=objective,
            document_ids=document_ids,
            queries=queries,
            depth=parent.depth + 1,
            parent_id=parent.task_id,
            reread_ids=tuple(reread),
            section_ids=child_sections,
        )
        if child.signature() == parent.signature():
            state.tasks.append(child.record("skipped_duplicate"))
            continue
        children.append(child)
    return children


def _child_sections(parent: Task, follow_up: dict, state: RunState) -> tuple[str, ...]:
    """Keep the parent's section restriction. A follow-up may narrow it, not widen it."""

    raw = follow_up.get("section_ids")
    requested = []
    if isinstance(raw, list):
        for item in raw:
            ident = str(item).strip().lower()
            if ident and ident not in requested:
                requested.append(ident)
    if not requested:
        return parent.section_ids
    if not parent.section_ids:
        return tuple(requested)
    allowed = [ident for ident in requested if ident in parent.section_ids]
    rejected = [ident for ident in requested if ident not in parent.section_ids]
    if rejected:
        state.unresolved.append(
            "A follow-up requested sections outside the authorized scope: " + ", ".join(rejected)
        )
    if allowed:
        return tuple(allowed)
    return parent.section_ids


def _note_problems(state: RunState, problems: list[str]) -> None:
    if not problems:
        return
    state.removed_components.extend(problems)
    state.unresolved.extend(problems)


def _record_unreached(task: Task, state: RunState) -> None:
    for document_id in task.document_ids:
        if document_id not in state.searched and document_id not in state.not_reached:
            state.not_reached.append(document_id)


def _interleave(groups: list[list[Chunk]]) -> list[Chunk]:
    indexes = [0] * len(groups)
    merged: list[Chunk] = []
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
    """Search each required filing and interleave hits so the first query cannot fill the window."""

    by_filing: dict[str, list[list[Chunk]]] = {document_id: [] for document_id in task.document_ids}
    allowed_sections = {section_id.lower() for section_id in task.section_ids}
    try:
        if task.reread_ids:
            budget.begin_corpus_operation()
            grouped: dict[str, list[Chunk]] = defaultdict(list)
            seen_reread: set[str] = set()
            for ident in task.reread_ids:
                chunk = corpus.get_chunk(ident)
                if chunk is None or chunk.document_id not in task.document_ids or chunk.chunk_id in seen_reread:
                    continue
                if allowed_sections and chunk.section_id.lower() not in allowed_sections:
                    continue
                seen_reread.add(chunk.chunk_id)
                grouped[chunk.document_id].append(chunk)
                state.retrieved.add(chunk.document_id)
            for document_id, chunks in grouped.items():
                by_filing.setdefault(document_id, []).append(chunks)
                state.searched.add(document_id)
        for query in task.queries:
            for document_id in task.document_ids:
                key = (query, (document_id,), task.section_ids, limits.passages_per_call)
                if key in state.cache:
                    budget.cache_hits += 1
                    hits = state.cache[key]
                    cache_hit = True
                else:
                    budget.begin_corpus_operation()
                    hits = corpus.search(query, (document_id,), task.section_ids, limits.passages_per_call)
                    state.cache[key] = hits
                    cache_hit = False
                state.searched.add(document_id)
                state.trace.append({
                    "event": "retrieval",
                    "task_id": task.task_id,
                    "query": query,
                    "document_id": document_id,
                    "cache_hit": cache_hit,
                    "hit_ids": [hit.chunk.chunk_id for hit in hits],
                })
                chunks: list[Chunk] = []
                seen_local: set[str] = set()
                for hit in hits:
                    if hit.chunk.chunk_id not in seen_local:
                        chunks.append(hit.chunk)
                        seen_local.add(hit.chunk.chunk_id)
                    state.retrieved.add(hit.chunk.document_id)
                by_filing.setdefault(document_id, []).append(chunks)
    except BudgetExceeded:
        _record_unreached(task, state)
        raise

    filing_lists = [_interleave(by_filing.get(document_id, [])) for document_id in task.document_ids]
    ordered: list[Chunk] = []
    seen: set[str] = set()
    for chunk in _interleave(filing_lists):
        if chunk.chunk_id in seen:
            continue
        ordered.append(chunk)
        seen.add(chunk.chunk_id)
        if len(ordered) >= limits.passages_per_call:
            break
    return ordered


def _aggregate(question, corpus, client, budget, state, limits, scope):
    originals = dedupe(state.findings)
    state.findings = list(originals)
    if not originals:
        return None
    working = list(originals)
    rounds = 0
    while len(working) > limits.aggregate_threshold and rounds < 4 and state.stopped_reason is None:
        rounds += 1
        pieces = _pieces(working, limits.aggregate_threshold)
        if len(pieces) <= 1 or all(len(piece) == 1 for piece in pieces):
            break
        consolidated: list[Finding] = []
        shrunk = False
        before = len(working)
        for index, piece in enumerate(pieces):
            if state.stopped_reason is not None:
                consolidated.extend(piece)
                continue
            data = _synthesis_call(
                question, corpus, client, budget, state, limits, scope, piece,
                final=False, task_id=f"agg-{rounds}-{index}", reserve_final=True,
            )
            if data is None:
                consolidated.extend(piece)
                continue
            payload = parse_payload(data)
            state.unresolved.extend(payload.unresolved)
            allowed = {chunk.chunk_id: chunk for finding in piece for chunk in finding.evidence}
            got, problems = findings_from_payload(payload, allowed)
            _note_problems(state, problems)
            consolidated.extend(got or piece)
            if got and len(got) < len(piece):
                shrunk = True
        working = dedupe(consolidated)
        if state.stopped_reason is not None:
            return None
        if not shrunk or len(working) >= before:
            break
    if state.stopped_reason is not None:
        return None
    return _synthesis_call(
        question, corpus, client, budget, state, limits, scope, working,
        final=True, task_id="answer", reserve_final=False,
    )


def _synthesis_call(question, corpus, client, budget, state, limits, scope, findings, *, final: bool, task_id: str, reserve_final: bool):
    system, user = synthesize_prompt(question, findings, final=final, coverage_facts=_coverage_facts(corpus, state, scope))
    return _complete(
        client, budget, state, stage="answer" if final else "aggregate", task_id=task_id,
        system=system, user=user, limits=limits, reserve_final=reserve_final,
    )


def _pieces(findings: list[Finding], threshold: int) -> list[list[Finding]]:
    groups: dict[tuple[str, ...], list[Finding]] = defaultdict(list)
    order: list[tuple[str, ...]] = []
    for finding in findings:
        key = tuple(sorted({chunk.ticker for chunk in finding.evidence}))
        if key not in groups:
            order.append(key)
        groups[key].append(finding)
    pieces: list[list[Finding]] = []
    for key in order:
        group = groups[key]
        if len(group) <= threshold:
            pieces.append(group)
        else:
            for start in range(0, len(group), threshold):
                pieces.append(group[start:start + threshold])
    if len(findings) > threshold and len(pieces) > 1 and all(len(piece) == 1 for piece in pieces):
        return [findings[start:start + threshold] for start in range(0, len(findings), threshold)]
    return pieces


def _complete(client, budget, state, *, stage, task_id, system, user, limits, reserve_final=False):
    state.skipped_optional = False
    try:
        return client.complete_json(
            stage=stage,
            system=system,
            user=user,
            budget=budget,
            trace=state.trace,
            task_id=task_id,
            max_output_tokens=limits.max_output_tokens,
            reserve_final=reserve_final,
        )
    except BudgetExceeded as exc:
        if reserve_final and exc.code == "final_synthesis_reserved":
            state.skipped_optional = True
            state.unresolved.append(f"Skipped optional {stage} to reserve the final synthesis.")
            return None
        state.stopped_reason = exc.code
        state.unresolved.append(f"Stopped during {stage}: {exc.code}.")
        return None


def _stop(state: RunState, task: Task, code: str) -> None:
    state.stopped_reason = code
    state.unresolved.append(f"Stopped before {task.task_id}: {code}.")
    state.tasks.append(task.record("skipped_budget"))


def _publish(question: str, corpus: CorpusView, state: RunState, scope: ResolvedScope, final_payload, budget: Budget) -> ResearchResponse:
    payload = parse_payload(final_payload)
    state.unresolved.extend(payload.unresolved)
    inspected = set(state.inspected)
    assigned = {filing.document_id for filing in scope.filings}
    answer = payload.answer or ""
    invalid = []
    valid: list[Chunk] = []
    if answer:
        for ident in extract_citation_ids(answer):
            chunk = corpus.get_chunk(ident)
            if chunk is not None and ident in inspected and chunk.document_id in assigned:
                if all(existing.chunk_id != ident for existing in valid):
                    valid.append(chunk)
            elif ident not in invalid:
                invalid.append(ident)
        answer, removed, mixed = _drop_ungrounded(answer, {chunk.chunk_id for chunk in valid})
        if removed:
            state.removed_components.extend(removed)
            state.unresolved.append(
                f"Removed {len(removed)} statement(s) that cited evidence which was not delivered."
            )
        if mixed:
            state.unresolved.append(
                "Removed unavailable evidence markers from a statement that still cites delivered evidence."
            )
    if budget.token_overrun:
        state.unresolved.append(
            "A model call reported more tokens than the pre-call estimate or the token budget."
        )
    if not valid:
        answer, valid = _answer_from_findings(state.findings, inspected, assigned)
    verified, rejected = _split_calculations(payload.calculations, corpus, inspected, assigned)
    notes = []
    for calculation in verified:
        values = [str(_display(operand["value"])) for operand in calculation["operands"]]
        symbol = {"add": "+", "subtract": "-", "multiply": "*", "divide": "/"}[calculation["op"]]
        cites = " ".join(f"[chunk:{operand['evidence_id']}]" for operand in calculation["operands"])
        notes.append(f"{f' {symbol} '.join(values)} = {_display(calculation['result'])} {calculation['result_unit']}. {cites}")
        for operand in calculation["operands"]:
            chunk = corpus.get_chunk(operand["evidence_id"])
            if chunk is not None and all(existing.chunk_id != chunk.chunk_id for existing in valid):
                valid.append(chunk)
    if notes:
        answer = (answer + "\n\nChecked calculations:\n" + "\n".join(notes)).strip()
    if rejected:
        answer = (answer + "\n\nA reported calculation was omitted because its operands, units, or arithmetic did not match the cited filings.").strip()
    if not answer:
        answer = _FALLBACK
    answer = answer + "\n\n" + _coverage_note(corpus, state, scope)
    status = _status(valid, invalid, rejected, state, scope)
    return ResearchResponse(
        question=question.strip(),
        answer=answer,
        strategy="rlm",
        citations=valid,
        verification_status=status,
    )


def _drop_ungrounded(answer: str, valid_ids: set[str]) -> tuple[str, list[str], bool]:
    """Drop text whose citations were not delivered. Qualify a statement that also has a valid citation."""

    kept_lines = []
    removed = []
    mixed = False
    for line in answer.splitlines():
        if not line.strip():
            continue
        grouped = _citation_groups(line)
        if not grouped:
            kept_lines.append(" ".join(line.split()))
            continue
        kept = []
        for text, idents in grouped:
            bad = [ident for ident in idents if ident not in valid_ids]
            good = [ident for ident in idents if ident in valid_ids]
            if idents and not good:
                removed.append(" ".join(f"{text} {' '.join(f'[chunk:{ident}]' for ident in bad)}".split())[:240])
                continue
            cleaned = " ".join(f"{text} {' '.join(f'[chunk:{ident}]' for ident in good)}".split())
            if not cleaned:
                continue
            if bad:
                mixed = True
                cleaned += " (an unavailable evidence reference was removed from this statement)"
            kept.append(cleaned)
        if kept:
            kept_lines.append(" ".join(kept))
    return "\n".join(kept_lines), removed, mixed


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
        if text.strip() or not grouped:
            grouped.append([text, [ident]])
        else:
            grouped[-1][1].append(ident)
        cursor = match.end()
    tail = line[cursor:]
    if tail.strip():
        grouped[-1][0] += tail
    return grouped


def _answer_from_findings(findings: list[Finding], inspected: set[str], assigned: set[str]) -> tuple[str, list[Chunk]]:
    lines = []
    citations: list[Chunk] = []
    for finding in findings:
        cites = []
        for chunk in finding.evidence:
            if chunk.chunk_id in inspected and chunk.document_id in assigned:
                cites.append(f"[chunk:{chunk.chunk_id}]")
                if all(existing.chunk_id != chunk.chunk_id for existing in citations):
                    citations.append(chunk)
        if cites:
            qualifier = f" ({finding.uncertainty})" if finding.uncertainty else ""
            lines.append(f"{finding.claim}{qualifier} " + " ".join(cites))
    if not lines:
        return _FALLBACK, []
    return "\n".join(lines), citations


def _split_calculations(raw_calculations, corpus: CorpusView, inspected: set[str], assigned: set[str]):
    verified = []
    rejected = 0
    allowed = {}
    for ident in inspected:
        chunk = corpus.get_chunk(ident)
        if chunk is not None and chunk.document_id in assigned:
            allowed[ident] = chunk
    for raw in raw_calculations:
        ok, _reason = check_calculation(raw, allowed)
        if ok:
            verified.append(raw)
        else:
            rejected += 1
    return verified, rejected


def _status(valid, invalid, rejected, state: RunState, scope: ResolvedScope) -> str:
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
        invalid or rejected or state.stopped_reason or scope.missing or state.unresolved
        or not_searched or no_hits or analysis_gaps or state.not_reached or state.removed_components
    )
    return "partial" if incomplete else "not_checked"


def _coverage_note(corpus: CorpusView, state: RunState, scope: ResolvedScope) -> str:
    assigned = [filing.document_id for filing in scope.filings]
    assigned_set = set(assigned)
    searched = state.searched & assigned_set
    no_hits = [document_id for document_id in assigned if document_id in searched and document_id not in state.retrieved]
    not_searched = [document_id for document_id in assigned if document_id not in state.searched]
    gaps = [
        document_id for document_id in assigned
        if document_id in state.retrieved and document_id not in state.delivered
    ]
    lines = [
        "Coverage:",
        f"Assigned filings: {len(assigned)}.",
        f"Filings searched: {len(searched)}.",
        f"Filings with retrieved passages: {len(state.retrieved & assigned_set)}.",
        f"Filings whose passages were delivered to the model: {len(state.delivered & assigned_set)}.",
    ]
    if no_hits:
        lines.append(
            f"Searched filings with no retrieved passages: {len(no_hits)}. "
            "A retrieval miss is not evidence that the filing lacks the disclosure."
        )
    if not_searched:
        lines.append(f"Assigned filings not searched: {len(not_searched)}.")
    not_reached = [document_id for document_id in assigned if document_id in state.not_reached]
    if not_reached:
        lines.append(f"Filings not reached before retrieval stopped: {len(not_reached)}.")
    if gaps:
        lines.append(f"Retrieved passages were not analyzed for {len(gaps)} filings.")
    if scope.missing:
        shown = list(scope.missing[:20])
        extra = f" (+{len(scope.missing) - 20} more)" if len(scope.missing) > 20 else ""
        lines.append("Requested sources that are not in the corpus: " + "; ".join(shown) + extra + ".")
    unresolved = list(dict.fromkeys(state.unresolved))
    if unresolved:
        lines.append("Unresolved: " + " ".join(unresolved))
    if state.stopped_reason:
        lines.append(f"Research stopped early: {state.stopped_reason}.")
    lines.append("This answer is not an exhaustive review of the assigned filings.")
    return "\n".join(lines)


def _coverage_facts(corpus: CorpusView, state: RunState, scope: ResolvedScope) -> str:
    return _coverage_note(corpus, state, scope)


def _authorized(corpus: CorpusView, task: Task) -> str:
    labels = []
    for document_id in task.document_ids:
        filing = corpus.filing(document_id)
        if filing is None:
            labels.append(document_id)
        else:
            labels.append(f"{filing.ticker} {filing.fiscal_year} {filing.document_id}")
    text = "; ".join(labels)
    if task.section_ids:
        text += " | sections " + ", ".join(task.section_ids)
    return text


def _display(value) -> str:
    number = float(value)
    if abs(number - round(number)) < 1e-6:
        return str(int(round(number)))
    return f"{number:.6f}".rstrip("0").rstrip(".")


def _report(question, question_id, model_name, retrieval_mode, limits, budget, state, scope, partitions, response, elapsed) -> dict:
    assigned = [filing.document_id for filing in scope.filings]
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
        "answer": response.answer,
        "provider_attempts": budget.provider_attempts,
        "input_tokens": budget.input_tokens,
        "output_tokens": budget.output_tokens,
        "total_tokens": budget.input_tokens + budget.output_tokens,
        "estimated_input_tokens": budget.estimated_input_tokens,
        "reserved_output_tokens": budget.reserved_output_tokens,
        "token_overrun": budget.token_overrun,
        "usage_estimated_attempts": budget.usage_estimated_attempts,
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
            "documents_not_reached": [document_id for document_id in assigned if document_id in state.not_reached],
            "removed_components": list(state.removed_components),
            "token_overrun": budget.token_overrun,
        },
        "errors": list(dict.fromkeys(budget.errors)),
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
