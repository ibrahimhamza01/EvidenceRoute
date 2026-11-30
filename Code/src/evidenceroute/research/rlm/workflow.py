"""Bounded recursive research over a read-only SEC corpus.

Planning and aggregation spend provider attempts. Investigation depth starts at
1 for each partition. Follow-ups are the next breadth-first wave, so every
assigned partition is visited before a follow-up from an earlier partition.
"""

from __future__ import annotations

import re
from collections import defaultdict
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
)
from evidenceroute.research.rlm.limits import Budget, BudgetExceeded, ResourceLimits
from evidenceroute.research.rlm.partition import partition_filings
from evidenceroute.research.rlm.prompts import investigate_prompt, plan_prompt, synthesize_prompt
from evidenceroute.research.rlm.provider import JsonClient, Transport, estimate_input_tokens
from evidenceroute.research.rlm.report import write_json, write_jsonl
from evidenceroute.research.rlm.scope import ResolvedScope, _named_tickers, resolve_scope
from evidenceroute.retrieval.hybrid import reciprocal_rank_fusion
from evidenceroute.schemas import Chunk, Filing, ResearchResponse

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
    prior_findings: tuple[Finding, ...] = ()

    def signature(self) -> tuple:
        return (
            tuple(sorted(self.document_ids)),
            tuple(query.lower() for query in self.queries),
            self.reread_ids,
            self.adjacent,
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
    inspected: list[str] = field(default_factory=list)
    searched: set[str] = field(default_factory=set)
    retrieved: set[str] = field(default_factory=set)
    delivered: set[str] = field(default_factory=set)
    stopped_reason: str | None = None
    corpus_limited: bool = False
    not_reached: list[str] = field(default_factory=list)
    removed_components: list[str] = field(default_factory=list)
    rejected_results: dict[str, set[float]] = field(default_factory=dict)
    synthesis_findings: list[Finding] = field(default_factory=list)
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
    final_text = None
    if state.stopped_reason is None:
        final_text = _aggregate(question, client, budget, state, limits, scope)
    if state.corpus_limited and state.stopped_reason is None:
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
    data = _complete(client, budget, state, stage="plan", task_id=None, system=system, user=user, limits=limits)
    if data is None and state.stopped_reason is None:
        state.unresolved.append("The planning call did not return a plan. Scope was taken from the question.")
    return resolve_scope(
        question, data, corpus.filings, corpus.section_ids, max_queries=limits.max_queries,
    )


def _investigate(question, corpus, client, budget, state, limits, scope, partitions) -> None:
    queries = scope.queries or (question.strip(),)
    width = limits.passages_per_call
    batches = []
    for partition in partitions:
        tasks = []
        for start in range(0, len(partition.document_ids), width):
            task_id = partition.partition_id if not start else f"{partition.partition_id}-b{start // width + 1}"
            tasks.append(Task(
                task_id=task_id,
                objective="Find the disclosures in your assigned filings that answer your portion of the question.",
                document_ids=partition.document_ids[start:start + width],
                queries=queries,
                depth=1,
                parent_id=None,
                section_ids=scope.section_ids,
            ))
        batches.append(tasks)
    wave = _interleave(batches)
    seen: set[tuple] = set()
    while wave and state.stopped_reason is None:
        next_wave = []
        for task in wave:
            if state.stopped_reason is not None:
                state.tasks.append(task.record("skipped_budget"))
                continue
            next_wave.append(_run_task(task, question, corpus, client, budget, state, limits, scope, seen))
        wave = _interleave(next_wave)
        if state.stopped_reason is not None:
            for task in wave:
                state.tasks.append(task.record("skipped_budget"))
            break


def _run_task(task, question, corpus, client, budget, state, limits, scope, seen) -> list[Task]:
    signature = task.signature()
    if signature in seen:
        state.tasks.append(task.record("skipped_duplicate"))
        return []
    if task.depth > limits.max_depth:
        state.unresolved.append(f"Skipped {task.task_id} because max_depth is {limits.max_depth}.")
        state.tasks.append(task.record("skipped_depth"))
        return []
    optional = task.depth > 1
    if optional:
        budget.final_input_tokens = _final_prompt_tokens(question, state, scope, dedupe(state.findings))
        if not budget.final_reserve_available():
            state.unresolved.append("Skipped follow-ups to reserve the final synthesis.")
            state.tasks.append(task.record("skipped_budget"))
            return []
    seen.add(signature)
    try:
        evidence = _collect_evidence(task, corpus, budget, state, limits)
        if not evidence and not state.corpus_limited and task.depth == 1 and task.section_ids and not scope.explicit_section_ids:
            task = replace(task, section_ids=())
            evidence = _collect_evidence(task, corpus, budget, state, limits)
    except BudgetExceeded as exc:
        _stop(state, task, exc.code)
        return []
    if not evidence:
        state.tasks.append(task.record("skipped_budget" if state.corpus_limited else "no_evidence"))
        return []
    if scope.explicit_section_ids:
        guidance = "User-restricted sections: " + ", ".join(task.section_ids) + ". Keep follow-ups inside them."
    elif task.section_ids:
        guidance = (
            "Sections searched: " + ", ".join(task.section_ids)
            + ". If evidence is insufficient, follow-ups may search other indexed sections of these filings. "
            "Use null section_ids for all indexed sections."
        )
    else:
        guidance = "Search scope: all indexed sections of the assigned filings."
    prior = list(task.prior_findings)
    authorized = _authorized(corpus, task.document_ids)
    while True:
        allowed = {chunk.chunk_id: chunk for chunk in evidence}
        aliases = evidence_aliases(allowed)
        system, user = investigate_prompt(
            question, task_id=task.task_id, objective=task.objective, criteria=scope.criteria,
            queries=task.queries, authorized=authorized, section_guidance=guidance,
            passages=evidence, aliases=aliases, prior_findings=prior,
        )
        if estimate_input_tokens(system, user) <= budget.input_tokens_available(reserve_final=optional):
            break
        if prior:
            prior.pop(0)
        elif len(evidence) > 1:
            evidence.pop()
        else:
            break
    data = _complete(
        client, budget, state, stage="investigate", task_id=task.task_id,
        system=system, user=user, limits=limits, reserve_final=optional, aliases=aliases,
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
    accepted, problems = findings_from_payload(payload, allowed, aliases=aliases, rejected_results=state.rejected_results)
    _note_problems(state, problems)
    state.findings.extend(accepted)
    state.tasks.append(task.record("completed", [chunk.chunk_id for chunk in evidence]))
    accumulated = dedupe([*task.prior_findings, *accepted])
    return _children(task, payload.follow_ups, allowed, aliases, corpus, state, limits,
                     scope.explicit_section_ids, accumulated)


def _children(parent: Task, follow_ups: list, evidence: dict[str, Chunk], aliases: dict[str, str],
              corpus: CorpusView, state: RunState, limits: ResourceLimits,
              explicit_sections: tuple[str, ...], accumulated: list[Finding]) -> list[Task]:
    inventory = [filing for document_id in parent.document_ids if (filing := corpus.filing(document_id))]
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
                state.unresolved.append(
                    "A follow-up requested documents outside the authorized scope: " + ", ".join(rejected)
                )
            if not documents:
                continue
            document_ids = tuple(documents)
        else:
            document_ids = parent.document_ids
        authorized_tickers = {filing.ticker for filing in inventory if filing.document_id in document_ids}

        if outside_scope(objective, authorized_tickers):
            state.unresolved.append(f"Skipped a follow-up outside the authorized scope: {objective}")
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
                    state.unresolved.append(f"Skipped a follow-up query outside the authorized scope: {text}")
                    continue
                queries.append(text)
        child_sections = _child_sections(
            parent, follow_up, state, corpus, document_ids, locked=bool(explicit_sections),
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
            prior_findings=tuple(
                finding for finding in accumulated
                if all(chunk.document_id in document_ids
                       and (not explicit_sections or chunk.section_id.lower() in child_sections)
                       for chunk in finding.evidence)
            ),
        )
        if child.signature() == parent.signature():
            state.tasks.append(child.record("skipped_duplicate"))
            continue
        children.append(child)
    return children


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


def _child_sections(parent: Task, follow_up: dict, state: RunState, corpus: CorpusView,
                    document_ids: tuple[str, ...], *, locked: bool) -> tuple[str, ...]:
    """Keep explicit section scope and allow a broader search when sections were preferences."""

    raw = follow_up.get("section_ids")
    requested = []
    if isinstance(raw, list):
        for item in raw:
            ident = str(item).strip().lower()
            if ident and ident not in requested:
                requested.append(ident)
    default = parent.section_ids if locked else ()
    if not requested:
        return default
    available = set(parent.section_ids) if locked else {
        chunk.section_id.lower() for chunk in corpus.chunks if chunk.document_id in document_ids
    }
    allowed = [ident for ident in requested if ident in available]
    rejected = [ident for ident in requested if ident not in available]
    if rejected:
        reason = "outside the authorized scope" if locked else "unavailable in the assigned indexed filings"
        state.unresolved.append(
            f"A follow-up requested sections {reason}: " + ", ".join(rejected)
        )
    return tuple(allowed) or default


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
            state.searched.update(rereads)
            state.trace.append({
                "event": "reread",
                "task_id": task.task_id,
                "adjacent": task.adjacent,
                "requested_ids": list(task.reread_ids),
                "hit_ids": [chunk.chunk_id for chunks in rereads.values() for chunk in chunks],
            })
        for query in task.queries:
            for document_id in task.document_ids:
                key = (query, (document_id,), task.section_ids, limits.passages_per_call)
                if key in state.cache:
                    budget.cache_hits += 1
                    hits, exact = state.cache[key]
                    cache_hit = True
                else:
                    budget.begin_corpus_operation()
                    hits = [
                        hit for hit in corpus.search(query, (document_id,), task.section_ids, limits.passages_per_call)
                        if hit.chunk.document_id == document_id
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
        if len(ordered) >= limits.passages_per_call:
            break
    state.trace.append({
        "event": "evidence_window",
        "task_id": task.task_id,
        "chunk_ids": [chunk.chunk_id for chunk in ordered],
    })
    return ordered


def _aggregate(question, client, budget, state, limits, scope):
    originals = dedupe(state.findings)
    state.findings = list(originals)
    if not originals:
        return None
    calculated = [finding for finding in originals if finding.calculation is not None]
    working = [finding for finding in originals if finding.calculation is None]
    if len(working) > limits.aggregate_threshold:
        consolidated = []
        pieces = _pieces(working, limits.aggregate_threshold)
        for index, piece in enumerate(pieces):
            if state.stopped_reason is not None:
                return None
            companies = {chunk.ticker for finding in piece for chunk in finding.evidence}
            if len(piece) <= len(companies):
                consolidated.extend(piece)
                continue
            remaining = [finding for batch in pieces[index:] for finding in batch]
            budget.final_input_tokens = _final_prompt_tokens(question, state, scope, calculated + consolidated + remaining)
            if not budget.final_reserve_available():
                state.unresolved.append("Skipped optional aggregation to reserve final synthesis and recovery.")
                consolidated.extend(piece)
                continue
            allowed = {chunk.chunk_id: chunk for finding in piece for chunk in finding.evidence}
            aliases = evidence_aliases(allowed)
            data = _synthesis_call(
                question, client, budget, state, limits, scope, piece, aliases,
                final=False, task_id=f"agg-1-{index}", reserve_final=True,
            )
            if data is None:
                consolidated.extend(piece)
                continue
            payload = parse_payload(data)
            state.unresolved.extend(payload.unresolved)
            got, problems = findings_from_payload(payload, allowed, aliases=aliases, require_all_evidence=True)
            _note_problems(state, problems)
            summaries = _company_groups([finding for finding in got if finding.calculation is None])
            for company, group in _company_groups(piece).items():
                candidates = summaries.get(company, [])
                merged = _retain_unsummarized(group, candidates)
                if candidates and _final_prompt_tokens(question, state, scope, merged) < _final_prompt_tokens(
                    question, state, scope, group
                ):
                    consolidated.extend(merged)
                else:
                    consolidated.extend(group)
        working = dedupe(consolidated)
    if state.stopped_reason is not None:
        return None
    state.synthesis_findings = dedupe(calculated + working)
    aliases = evidence_aliases(
        chunk.chunk_id for finding in state.synthesis_findings for chunk in finding.evidence
    )
    return _synthesis_call(
        question, client, budget, state, limits, scope, state.synthesis_findings, aliases,
        final=True, task_id="answer", reserve_final=False,
    )


def _retain_unsummarized(originals: list[Finding], summaries: list[Finding]) -> list[Finding]:
    """Keep original evidence, numeric literals and caveats omitted by a summary."""

    evidence = {chunk.chunk_id for finding in summaries for chunk in finding.evidence}
    claims = " ".join(finding.claim for finding in summaries)
    caveats = " ".join(finding.uncertainty or "" for finding in summaries).casefold()
    numbers = {value.replace(",", "") for value in _NUMBER_LITERAL.findall(claims)}
    return dedupe(summaries + [
        finding for finding in originals
        if any(chunk.chunk_id not in evidence for chunk in finding.evidence)
        or any(value.replace(",", "") not in numbers for value in _NUMBER_LITERAL.findall(finding.claim))
        or (finding.uncertainty and finding.uncertainty.casefold() not in caveats)
    ])


def _final_prompt_tokens(question, state, scope, findings: list[Finding]) -> int:
    aliases = evidence_aliases(chunk.chunk_id for finding in findings for chunk in finding.evidence)
    system, user = synthesize_prompt(
        question, findings, final=True, coverage_facts=_coverage_note(state, scope), aliases=aliases,
    )
    return estimate_input_tokens(system, user)


def _synthesis_call(question, client, budget, state, limits, scope, findings, aliases,
                    *, final: bool, task_id: str, reserve_final: bool):
    system, user = synthesize_prompt(
        question, findings, final=final,
        coverage_facts=_coverage_note(state, scope) if final else "",
        aliases=aliases,
    )
    return _complete(
        client, budget, state, stage="answer" if final else "aggregate", task_id=task_id,
        system=system, user=user, limits=limits, reserve_final=reserve_final, aliases=aliases,
    )


def _company_groups(findings: list[Finding]) -> dict[tuple[str, ...], list[Finding]]:
    groups: dict[tuple[str, ...], list[Finding]] = defaultdict(list)
    for finding in findings:
        key = tuple(sorted({chunk.ticker for chunk in finding.evidence}))
        groups[key].append(finding)
    return groups


def _pieces(findings: list[Finding], threshold: int) -> list[list[Finding]]:
    """Batch whole company groups, leaving room for multiple facts per company."""

    groups = list(_company_groups(findings).values())
    batch_size = max(2, threshold // 2)
    return [
        [finding for group in groups[start:start + batch_size] for finding in group]
        for start in range(0, len(groups), batch_size)
    ]


def _complete(client, budget, state, *, stage, task_id, system, user, limits, reserve_final=False, aliases=None):
    state.skipped_optional = False
    if aliases is not None:
        state.trace.append({"event": "evidence_aliases", "stage": stage, "task_id": task_id, "aliases": aliases})
    try:
        complete = client.complete_text if stage == "answer" else client.complete_json
        return complete(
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


def _publish(question: str, state: RunState, scope: ResolvedScope, final_text: str | None, budget: Budget) -> ResearchResponse:
    inspected = set(state.inspected)
    assigned = {filing.document_id for filing in scope.filings}
    answer = final_text or ""
    suffix = _JSON_SUFFIX.search(answer)
    if suffix:
        answer = answer[:suffix.start()].rstrip()
        state.unresolved.append("Ignored an unexpected JSON block in final synthesis.")
    aliases = evidence_aliases(
        chunk.chunk_id for finding in state.synthesis_findings for chunk in finding.evidence
    )
    # Keep unknown aliases visible to the existing citation validator after expansion.
    answer = _GROUPED_ALIASES.sub(
        lambda match: " ".join(f"[chunk:{alias.strip()}]" for alias in match[1].split(",")), answer,
    )
    answer = CITATION_PATTERN.sub(lambda m: f"[chunk:{aliases.get(m[1], m[1])}]", answer)
    allowed = {
        chunk.chunk_id: chunk for finding in state.synthesis_findings for chunk in finding.evidence
        if chunk.chunk_id in inspected and chunk.document_id in assigned
    }
    invalid = set(extract_citation_ids(answer)) - allowed.keys()
    valid: list[Chunk] = []
    lost_content = False
    if answer:
        answer, removed, mixed = _drop_ungrounded(answer, set(allowed))
        if removed:
            state.removed_components.extend(removed)
            state.unresolved.append(
                f"Removed {len(removed)} synthesis line(s) without a valid citation in the supplied findings."
            )
        if mixed:
            state.unresolved.append(
                "Removed unavailable evidence markers from a statement that still cites delivered evidence."
            )
        filtered = _drop_rejected_results(answer, state)
        lost_content = bool(removed) or filtered != answer
        answer = _without_empty_markdown(filtered.splitlines())
        valid = [allowed[ident] for ident in extract_citation_ids(answer)]
    if budget.token_overrun:
        state.unresolved.append(
            "A model call reported more tokens than the pre-call estimate or the token budget."
        )
    if not valid:
        findings = (state.findings if lost_content else []) or state.synthesis_findings or state.findings
        answer, valid = _answer_from_findings(findings, inspected, assigned)
        if valid:
            state.unresolved.append("Final synthesis was unavailable. Published the accepted findings.")
            answer = "**Available findings**\n\n" + answer
    elif lost_content:
        supplement, citations = _answer_from_findings(state.findings, inspected, assigned, exclude=answer)
        if citations:
            answer += "\n\n**Additional cited findings**\n\n" + supplement
            valid = list({chunk.chunk_id: chunk for chunk in [*valid, *citations]}.values())
            state.unresolved.append("Published accepted findings alongside the filtered synthesis.")
    answer = answer + "\n\n" + _coverage_note(state, scope)
    status = _status(valid, invalid, state, scope)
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
            if (not text or _HEADING.match(text) or text.startswith("**Unresolved:**")
                    or table_header or _TABLE_SEPARATOR.fullmatch(text)
                    or (text.startswith("**") and text.endswith(":**"))):
                kept_lines.append(line)
            else:
                removed.append(text[:240])
            continue
        if all(idents and set(idents) <= valid_ids for _, idents in grouped):
            kept_lines.append(line)
            continue
        kept = []
        for text, idents in grouped:
            bad = [ident for ident in idents if ident not in valid_ids]
            good = [ident for ident in idents if ident in valid_ids]
            if not good:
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
    return "\n".join(kept_lines).strip(), removed, mixed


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
    return "\n".join(lines).strip()


def _drop_rejected_results(answer: str, state: RunState) -> str:
    if not state.rejected_results:
        return answer
    supported = defaultdict(list)
    for finding in state.synthesis_findings:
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


def _answer_from_findings(findings: list[Finding], inspected: set[str], assigned: set[str],
                          *, exclude: str = "") -> tuple[str, list[Chunk]]:
    lines = []
    citations: list[Chunk] = []
    already_stated = {CITATION_PATTERN.sub("", line).strip(" -").casefold() for line in exclude.splitlines()}
    for finding in findings:
        qualifier = f" ({finding.uncertainty})" if finding.uncertainty else ""
        text = CITATION_PATTERN.sub("", finding.claim + qualifier).strip()
        if text.casefold() in already_stated:
            continue
        cites = []
        for chunk in finding.evidence:
            if chunk.chunk_id in inspected and chunk.document_id in assigned:
                cites.append(f"[chunk:{chunk.chunk_id}]")
                if all(existing.chunk_id != chunk.chunk_id for existing in citations):
                    citations.append(chunk)
        if cites:
            lines.append(f"- {text} " + " ".join(cites))
    if not lines:
        return _FALLBACK, []
    return "\n".join(lines), citations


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
    )
    return "partial" if incomplete else "not_checked"


def _coverage_note(state: RunState, scope: ResolvedScope) -> str:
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
        f"Accepted findings cite {len(with_findings & assigned_set)} assigned filings."
    ]
    for documents, label in (
        (no_hits, "No passages retrieved"),
        (not_searched, "Assigned filings not searched"),
        (gaps, "Retrieved passages not analyzed"),
    ):
        if documents:
            shown = ", ".join(documents[:4])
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
            "reviewed_documents_without_findings": [
                document_id for document_id in assigned
                if document_id in state.delivered and document_id not in with_findings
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
