"""Bounded recursive research over a read-only SEC corpus.

Planning and aggregation spend provider attempts. Investigation depth starts at
1 for each partition. Follow-ups are the next breadth-first wave, so every
assigned partition is visited before a follow-up from an earlier partition.
"""

from __future__ import annotations

import re
import threading
from collections import Counter, defaultdict
from concurrent.futures import Future, ThreadPoolExecutor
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
from evidenceroute.research.rlm import novelty, values, verify as claim_check
from evidenceroute.research.rlm.limits import Budget, BudgetExceeded, ResourceLimits
from evidenceroute.research.rlm.partition import partition_filings
from evidenceroute.research.rlm.prompts import ANALYSIS_SYSTEM, final_retry_prompt, investigate_prompt, plan_prompt, synthesize_prompt
from evidenceroute.research.rlm.provider import JsonClient, TextCompletion, Transport, estimate_input_tokens
from evidenceroute.research.rlm.report import write_json, write_jsonl
from evidenceroute.research.rlm.scope import ResolvedScope, _named_tickers, resolve_scope
from evidenceroute.research.rlm.sentences import sentence_spans
from evidenceroute.retrieval.hybrid import reciprocal_rank_fusion
from evidenceroute.schemas import Chunk, Filing, ResearchResponse

_AGGREGATION_INPUT_CAP = 6000
_RETRY_INPUT_MARGIN = 100
_NOVELTY_MAX_CHECKS = 40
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
    r"\b(?:(?:do|does|did) not (?:contain|disclose|include|mention|describe|address|discuss|reference|report|provide)"
    r"|(?:contained|provided|had) no|no disclosures?|not (?:present|mentioned) in|absent from"
    r"|lacks?|lacked|omit(?:s|ted)|is silent on|makes? no mention(?: of)?|no mention of|no reference to)\b",
    re.IGNORECASE,
)
_PASSAGE_STATES_ABSENCE = re.compile(r"\bnot applicable\b|^\W*none\W*$", re.IGNORECASE | re.MULTILINE)
_SENTENCE_END = re.compile(r"[.;!?](?=\s)")
_HEDGED = re.compile(r"excerpt|reviewed|sampled", re.IGNORECASE)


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
    final_retry: bool = False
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
    query_plan: dict = field(default_factory=dict)
    novelty_checks: list[dict] = field(default_factory=list)
    values: list[dict] = field(default_factory=list)
    values_dropped: list[dict] = field(default_factory=list)
    host_table: str = ""
    verify_enabled: bool = False
    concurrency: int = 1
    last_budget_code: str | None = None
    count_fixes: list[dict] = field(default_factory=list)
    sentence_cleanup: dict = field(default_factory=lambda: {
        "uncited_removed": 0, "duplicate_removed": 0, "kept_by_paragraph_citation": 0, "details": []})
    # Uncited sentences kept because a same-company citation ends their paragraph (whitespace-normalized text).
    # The claim check judges only these against that following citation; other uncited sentences use the line.
    paragraph_covered: set[str] = field(default_factory=set)
    timing: dict = field(default_factory=lambda: {
        "retrieval_seconds": 0.0, "call_seconds_total": 0.0, "call_seconds_max": 0.0,
        "wait_for_retrieval_seconds": 0.0, "investigation_wall_seconds": 0.0, "waves": 0,
        "overlapped_waves": 0, "overlap_fallbacks": 0,
    })
    call_seconds: list[float] = field(default_factory=list)
    verification: dict = field(default_factory=dict)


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
    verify: bool = False,
    concurrency: int = 1,
    overlap: bool = True,
    sleep: Callable[[float], None] | None = None,
) -> ResearchResult:
    """Run one research question and return the answer, the report, and the trace."""

    if not question or not question.strip():
        raise ValueError("Question cannot be empty.")
    limits = limits or ResourceLimits()
    budget = Budget(limits, clock=clock)
    budget.verify_enabled = verify
    state = RunState()
    state.verify_enabled = verify
    state.concurrency = max(1, concurrency)
    client = JsonClient(transport, model_name, sleep=sleep)
    started = perf_counter()
    state.progress = progress
    state.started = started
    question_id = question_id or sha256(question.strip().encode("utf-8")).hexdigest()[:16]

    # Hold one small finish while planning, if analysis can still run.
    if limits.max_provider_attempts >= 3:
        budget.tail = ((_synthesis_input_cap(limits, 0) + _RETRY_INPUT_MARGIN, _output_cap(limits, "answer")),)
    scope = _plan(question, corpus, client, budget, state, limits)
    state.eligible_chunks = _eligible_chunks(corpus, scope)
    budget.corpus_reserve = _novelty_reserve(limits, scope)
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
    pool = ThreadPoolExecutor(max_workers=state.concurrency, thread_name_prefix="rlm-call") if state.concurrency > 1 else None
    try:
        if state.stopped_reason is None and scope.filings:
            _investigate(question, corpus, client, budget, state, limits, scope, partitions, state.concurrency,
                         pool=pool, overlap=overlap)
        _novelty_pass(corpus, budget, state, scope)
        state.unresolved.extend(f"{task_id}: {gap}" for task_id, gaps in state.local_gaps.items() for gap in gaps)
        final_text = _aggregate(question, client, budget, state, limits, scope)
        if budget.clock() >= budget.deadline:
            state.stopped_reason = state.stopped_reason or "deadline"
        if state.corpus_limited and state.stopped_reason in (None, "synthesis_reserved"):
            state.stopped_reason = "corpus_operation_limit"
        response = _publish(question, state, scope, final_text, budget, client=client, limits=limits, pool=pool)
    finally:
        if pool is not None:
            pool.shutdown(wait=True)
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


def _investigate(question, corpus, client, budget, state, limits, scope, partitions, concurrency=1, *,
                 pool=None, overlap=True) -> None:
    queries = scope.queries or (question.strip(),)
    broad = len(scope.filings) > limits.aggregate_threshold
    per_filing = _queries_per_filing(limits, scope, len(queries))
    state.query_plan = {
        "planned": len(queries), "used": per_filing, "filings": len(scope.filings),
        "operation_budget": limits.max_corpus_operations,
        "novelty_reserve": _novelty_reserve(limits, scope),
    }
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
                queries=queries[:per_filing],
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
    finals: list[Task] = []
    follow_up_limit = 1 if broad else 2
    timing = state.timing
    investigation_started = perf_counter()

    def note_retries(task: Task) -> None:
        if _needs_retry(task, state, budget, retried):
            # An assigned filing that was never analyzed outranks optional follow-ups.
            retried.add(task.task_id)
            seen.discard(task.signature())
            retries.append(replace(task, task_id=f"{task.task_id}.r1", retry=True))
        elif _needs_retry(task, state, budget, retried, final=True):
            retried.add(task.task_id)
            seen.discard(task.signature())
            finals.append(replace(task, task_id=f"{task.task_id[:-3]}.r2", final_retry=True))

    def sequential(task: Task, index: int, tasks: list[Task]) -> list[Task]:
        later = tasks[index + 1:] if task.depth == 1 else []
        return _run_task(task, question, corpus, client, budget, state, scope, seen, follow_up_limit=follow_up_limit,
                         initial_remaining=sum(item.depth == 1 for item in later))

    def rounds(tasks: list[Task], next_wave: list) -> None:
        """Prepare up to ``concurrency`` tasks with different roots, call them together, apply in task order."""

        position = 0
        while position < len(tasks):
            round_tasks: list[Task] = []
            round_start = position
            roots: set[str] = set()
            while position < len(tasks) and len(round_tasks) < max(1, concurrency):
                root = tasks[position].task_id.split(".", 1)[0]
                if root in roots:
                    break
                roots.add(root)
                round_tasks.append(tasks[position])
                position += 1
            prepared: list[Prepared | None] = []
            for offset, task in enumerate(round_tasks):
                if state.stopped_reason is not None:
                    state.tasks.append(task.record("skipped_budget"))
                    _record_unreached(task, state)
                    prepared.append(None)
                    continue
                later = tasks[round_start + offset + 1:] if task.depth == 1 else []
                prepared.append(_timed_prepare(
                    task, question, corpus, client, budget, state, scope, seen,
                    follow_up_limit=follow_up_limit, initial_remaining=sum(item.depth == 1 for item in later),
                ))
            live = [item for item in prepared if item is not None and item.deferred is None]
            replies: dict[int, Reply] = {}
            if pool is not None and len(live) > 1:
                futures = {id(item): pool.submit(_call_task, item, client, budget, trace=[]) for item in live}
                replies = {key: future.result() for key, future in futures.items()}
            for task, item in zip(round_tasks, prepared):
                if item is None:
                    continue
                if item.deferred is not None:
                    next_wave.append(item.deferred())
                else:
                    reply = replies.get(id(item)) or _call_task(item, client, budget, trace=state.trace)
                    next_wave.append(_apply_task(item, reply, corpus, budget, state, scope, seen))
                note_retries(task)

    def overlapped(tasks: list[Task], next_wave: list) -> None:
        """One retrieval thread prepares tasks in order while pool workers call the model for earlier ones.

        Retrieval stays on a single thread. Results are applied in task order. A task waits for the earlier
        task of its own root to be applied, so a follow-up sees the answer it follows. Any failure of this
        path hands the rest of the wave to the sequential path.
        """

        count = len(tasks)
        skip, failed = object(), object()
        prepared: list = [None] * count
        futures: dict[int, Future] = {}
        ready = [threading.Event() for _ in tasks]
        applied = [threading.Event() for _ in tasks]
        window = threading.Semaphore(max(2, 2 * concurrency))
        halt = threading.Event()
        previous: dict[int, int | None] = {}
        last: dict[str, int] = {}
        for index, task in enumerate(tasks):
            root = task.task_id.split(".", 1)[0]
            previous[index] = last.get(root)
            last[root] = index
        failure: dict = {}

        def fail_from(index: int, error: str) -> None:
            failure.setdefault("index", index)
            failure.setdefault("error", error)
            for later_index in range(index, count):
                if not ready[later_index].is_set():
                    prepared[later_index] = failed
                    ready[later_index].set()

        def produce() -> None:
            index = 0
            try:
                for index, task in enumerate(tasks):
                    while not window.acquire(timeout=0.05):
                        if halt.is_set():
                            return
                    prior = previous[index]
                    while prior is not None and not applied[prior].wait(0.05):
                        if halt.is_set():
                            return
                    if halt.is_set():
                        return
                    if state.stopped_reason is not None:
                        prepared[index] = skip
                        ready[index].set()
                        continue
                    later = tasks[index + 1:] if task.depth == 1 else []
                    item = _timed_prepare(
                        task, question, corpus, client, budget, state, scope, seen,
                        follow_up_limit=follow_up_limit, initial_remaining=sum(entry.depth == 1 for entry in later),
                    )
                    prepared[index] = item
                    if item.deferred is None:
                        futures[index] = pool.submit(_call_task, item, client, budget, trace=[])
                    ready[index].set()
            except Exception as exc:  # noqa: BLE001 - the sequential path takes over
                fail_from(index, f"{type(exc).__name__}: {exc}")

        thread = threading.Thread(target=produce, name="rlm-retrieval", daemon=True)
        thread.start()
        try:
            for index, task in enumerate(tasks):
                waited = perf_counter()
                ready[index].wait()
                timing["wait_for_retrieval_seconds"] += perf_counter() - waited
                item = prepared[index]
                if item is skip:
                    state.tasks.append(task.record("skipped_budget"))
                    _record_unreached(task, state)
                elif item is failed:
                    timing["overlap_fallbacks"] += 1
                    state.trace.append({"event": "overlap_failed", "task_id": task.task_id,
                                        "error": failure.get("error")})
                    seen.discard(task.signature())
                    next_wave.append(sequential(task, index, tasks))
                elif item.deferred is not None:
                    next_wave.append(item.deferred())
                else:
                    try:
                        reply = futures[index].result()
                    except Exception as exc:  # noqa: BLE001
                        budget.release_hold(item.hold)
                        timing["overlap_fallbacks"] += 1
                        state.trace.append({"event": "overlap_failed", "task_id": task.task_id,
                                            "error": f"{type(exc).__name__}: {exc}"})
                        seen.discard(task.signature())
                        seen.discard(item.task.signature())
                        next_wave.append(sequential(task, index, tasks))
                    else:
                        next_wave.append(_apply_task(item, reply, corpus, budget, state, scope, seen))
                if item is not skip:
                    note_retries(task)
                applied[index].set()
                window.release()
        finally:
            halt.set()
            thread.join(timeout=10)
            for future in futures.values():
                future.cancel()
            for item in prepared:
                if isinstance(item, Prepared):
                    budget.release_hold(item.hold)

    wave_number = 0
    while wave:
        wave_number += 1
        next_wave = []
        before = dict(timing)
        first_call = len(state.call_seconds)
        wave_started = perf_counter()
        if pool is not None and overlap and concurrency > 1 and len(wave) > 1:
            timing["overlapped_waves"] += 1
            overlapped(wave, next_wave)
        else:
            rounds(wave, next_wave)
        # A requeued task that failed again gets one last attempt before the next wave, if the budget allows.
        for task in finals:
            if state.stopped_reason is not None:
                break
            next_wave.append(_run_task(task, question, corpus, client, budget, state, scope, seen,
                                       follow_up_limit=follow_up_limit, initial_remaining=0))
        finals = []
        timing["waves"] += 1
        if state.progress is not None:
            calls = state.call_seconds[first_call:]
            state.progress(
                f"[wave {wave_number}] {len(wave)} tasks | retrieval {timing['retrieval_seconds'] - before['retrieval_seconds']:.1f}s"
                f" | calls {sum(calls):.1f}s (slowest {max(calls, default=0):.1f}s)"
                f" | waited on retrieval {timing['wait_for_retrieval_seconds'] - before['wait_for_retrieval_seconds']:.1f}s"
                f" | wall {perf_counter() - wave_started:.1f}s"
            )
        wave = [*retries, *_interleave(next_wave)]
        retries = []
        aggregates = len(_aggregation_batches(question, state, scope, limits))
        _protect_synthesis(budget, scope, required=0, aggregates=aggregates)
    timing["investigation_wall_seconds"] += perf_counter() - investigation_started


_QUERY_SHARE = 0.65


def _novelty_reserve(limits: ResourceLimits, scope: ResolvedScope) -> int:
    """Corpus operations held back for year-over-year checks when the run spans several years."""

    if len({filing.fiscal_year for filing in scope.filings}) < 2:
        return 0
    # Every filing keeps at least one search for the first pass.
    spare = max(0, limits.max_corpus_operations - len(scope.filings))
    return min(_NOVELTY_MAX_CHECKS, limits.max_corpus_operations // 10, spare)


def _queries_per_filing(limits: ResourceLimits, scope: ResolvedScope, planned: int) -> int:
    """Run every planned query per filing when filings x queries fits in 65% of the spendable operations."""

    filings = max(1, len(scope.filings))
    spendable = limits.max_corpus_operations - _novelty_reserve(limits, scope)
    return max(1, min(planned, int(_QUERY_SHARE * spendable) // filings))


def _novelty_pass(corpus: CorpusView, budget: Budget, state: RunState, scope: ResolvedScope) -> None:
    """Compare change and unchanged-wording claims with the company's earlier filing.

    Runs once research is finished and uses only local reads, so research stopping on its synthesis reserve
    does not prevent it. The claim decides the check, not the question:

    - change claim ("added in FY2024"): duplicate earlier text withholds the claim, a close earlier version
      (modified) keeps it with both wordings, and new text leaves it alone.
    - strict unchanged claim ("identical"): only the same text confirms it. Modified or new withholds it.
    - loose unchanged claim ("substantially similar"): the same text or a close edit confirms it. New text
      withholds it.
    """

    cache: dict[tuple[str, str], tuple[float, str | None]] = {}
    checks = 0
    for findings in state.local_answers.values():
        for index, finding in enumerate(findings):
            kind = novelty.claim_kind(finding.claim)
            tickers = {chunk.ticker for chunk in finding.evidence}
            if finding.uncertainty or kind is None or len(tickers) != 1:
                continue
            ticker = next(iter(tickers))
            later = max(chunk.fiscal_year for chunk in finding.evidence)
            earlier = max((other for other in scope.filings if other.ticker == ticker and other.fiscal_year < later),
                          key=lambda other: other.fiscal_year, default=None)
            latest = [chunk.text for chunk in finding.evidence if chunk.fiscal_year == later]
            sentence = novelty.distinctive_sentence(finding.claim, latest)
            if earlier is None or sentence is None:
                continue
            record = {
                "claim": finding.claim[:160], "kind": kind, "ticker": ticker, "later_year": later,
                "earlier_year": earlier.fiscal_year, "sentence": sentence[:300], "outcome": "skipped",
                "chunk_id": None, "score": None,
            }
            key = (earlier.document_id, " ".join(novelty.tokens(sentence)))
            if key not in cache:
                # Chunks the finding already cites from the earlier filing cost nothing to compare.
                cited = {chunk.chunk_id: chunk.text for chunk in finding.evidence
                         if chunk.document_id == earlier.document_id}
                result = novelty.best_match(sentence, cited) if cited else (0.0, None)
                if novelty.outcome(result[0]) == "new":
                    if checks >= _NOVELTY_MAX_CHECKS:
                        state.novelty_checks.append({**record, "reason": "check_cap"})
                        continue
                    try:
                        budget.begin_local_operation()
                    except BudgetExceeded as exc:
                        state.novelty_checks.append({**record, "reason": exc.code})
                        return
                    checks += 1
                    hits = {hit.chunk.chunk_id: hit.chunk.text
                            for hit in corpus.lexical_search(sentence[:300], (earlier.document_id,), 5)}
                    found = novelty.best_match(sentence, hits)
                    result = found if found[0] > result[0] else result
                    # An exact sentence anywhere in the earlier filing is found without a further operation.
                    exact = key[1]
                    for chunk in corpus.document_chunks(earlier.document_id):
                        if exact and exact in " ".join(novelty.tokens(chunk.text)):
                            result = (1.0, chunk.chunk_id)
                            break
                cache[key] = result
            score, chunk_id = cache[key]
            result = novelty.outcome(score)
            earlier_chunk = corpus.get_chunk(chunk_id) if chunk_id and result != "new" else None
            if kind == "change" and result == "duplicate":
                # A few added words in a long passage still score as a duplicate. The claim stands when the later
                # text has words or a quoted phrase that the earlier text lacks.
                added = sorted(novelty.added_words(sentence, earlier_chunk.text if earlier_chunk else ""))
                earlier_texts = [chunk.text for chunk in corpus.document_chunks(earlier.document_id)]
                quoted = [phrase for phrase in novelty.quoted_phrases(finding.claim)
                          if any(novelty.phrase_in(phrase, text) for text in latest)
                          and not any(novelty.phrase_in(phrase, text) for text in earlier_texts)]
                if quoted or added:
                    result = "modified"
                    record["added"] = (quoted or added)[:8]
            record.update(outcome=result, score=round(score, 3), chunk_id=earlier_chunk.chunk_id if earlier_chunk else None)
            state.novelty_checks.append(record)
            label = f"FY{earlier.fiscal_year} [chunk:{earlier_chunk.chunk_id}]" if earlier_chunk else f"FY{earlier.fiscal_year}"
            evidence = (*finding.evidence, earlier_chunk) if earlier_chunk and earlier_chunk not in finding.evidence \
                else finding.evidence
            if kind == "change":
                if result == "duplicate":
                    findings[index] = replace(finding, evidence=evidence,
                                              uncertainty=f"Similar language appears in {label}")
                elif result == "modified":
                    findings[index] = replace(finding, evidence=evidence, note=f"Earlier wording in {label}")
                continue
            confirmed = result == "duplicate" or (kind == "loose" and result == "modified")
            if confirmed:
                findings[index] = replace(finding, evidence=evidence,
                                          note=f"{'Same' if result == 'duplicate' else 'Earlier'} wording in {label}")
            else:
                detail = f"modified, see {label}" if result == "modified" else f"not found in the {label} excerpts"
                findings[index] = replace(
                    finding, evidence=evidence,
                    uncertainty=f"Claim of {'unchanged' if kind == 'strict' else 'similar'} wording not confirmed: "
                                f"earlier text is {detail}",
                )
    state.trace.append({"event": "novelty_pass", "checks": len(state.novelty_checks)})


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


def _needs_retry(task: Task, state: RunState, budget: Budget, retried: set[str], *, final: bool = False) -> bool:
    """True when an initial investigation (or, with ``final``, its requeue) failed and left filings unanalyzed."""

    stage_ok = (task.retry and not task.final_retry) if final else not task.retry
    return (
        task.depth == 1 and stage_ok and task.task_id not in retried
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


@dataclass
class Prepared:
    """One investigation call, ready to send. ``deferred`` is set when the task ends without a call."""

    task: Task
    deferred: Callable[[], list[Task]] | None = None
    current: dict[str, Chunk] = field(default_factory=dict)
    allowed: dict[str, Chunk] = field(default_factory=dict)
    aliases: dict[str, str] = field(default_factory=dict)
    prior: list[Finding] = field(default_factory=list)
    prior_gaps: tuple[str, ...] = ()
    system: str = ""
    user: str = ""
    max_output: int = 0
    retries: int = 0
    label: str = ""
    hold: object = None
    follow_up_limit: int = 1


@dataclass
class Reply:
    """What a provider call produced. Applying it to the run state happens in the main thread."""

    result: object = None
    error: str | None = None
    trace: list = field(default_factory=list)
    seconds: float = 0.0


def _run_task(task, question, corpus, client, budget, state, scope, seen, *, follow_up_limit, initial_remaining):
    """Prepare, call and apply one investigation in sequence."""

    prepared = _timed_prepare(task, question, corpus, client, budget, state, scope, seen,
                              follow_up_limit=follow_up_limit, initial_remaining=initial_remaining)
    if prepared.deferred is not None:
        return prepared.deferred()
    return _apply_task(prepared, _call_task(prepared, client, budget, trace=state.trace), corpus, budget, state, scope, seen)


def _timed_prepare(*args, **kwargs) -> "Prepared":
    state = args[5]
    started = perf_counter()
    try:
        return _prepare_task(*args, **kwargs)
    finally:
        state.timing["retrieval_seconds"] += perf_counter() - started


def _prepare_task(task, question, corpus, client, budget, state, scope, seen, *, follow_up_limit, initial_remaining) -> Prepared:
    """Main thread: dedupe, retrieve, build the prompt and take the call's budget hold.

    Early endings are returned as ``deferred`` actions so a round of tasks records them in task order.
    """

    limits = budget.limits
    signature = task.signature()

    def finish(action: Callable[[], list[Task]]) -> Prepared:
        return Prepared(task, deferred=action)

    if signature in seen:
        return finish(lambda: state.tasks.append(task.record("skipped_duplicate")) or [])
    if task.depth > limits.max_depth:
        def too_deep():
            state.unresolved.append(f"Skipped {task.task_id} because max_depth is {limits.max_depth}.")
            state.tasks.append(task.record("skipped_depth"))
            return []
        return finish(too_deep)
    try:
        budget.check_reserve(700, _output_cap(limits, "investigate"))
    except BudgetExceeded as exc:
        code = exc.code
        return finish(lambda: _stop(state, task, code) or [])
    seen.add(signature)
    try:
        evidence = _collect_evidence(task, corpus, budget, state, limits)
        spare_operations = limits.max_corpus_operations - budget.corpus_reserve - budget.corpus_operations - (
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
        code = exc.code
        return finish(lambda: _stop(state, task, code) or [])
    except (OSError, RuntimeError) as exc:
        budget.errors.append(f"retrieval_failed:{type(exc).__name__}")
        return finish(lambda: _stop(state, task, "retrieval_failed") or [])
    if not evidence:
        def no_evidence():
            state.tasks.append(task.record("skipped_budget" if state.corpus_limited else "no_evidence"))
            if state.corpus_limited:
                _stop(state, task, "corpus_operation_limit", record=False)
            return []
        return finish(no_evidence)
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
            follow_up_limit=follow_up_limit, value_metric=_value_metric(scope), answer_type=scope.answer_type,
        )
        if estimate_input_tokens(system, user) <= budget.input_tokens_available(max_output) - _RETRY_INPUT_MARGIN:
            break
        if len(evidence) <= 1:
            break
        evidence.pop()
    available_attempts = (limits.max_provider_attempts - budget.provider_attempts - budget.held_attempts
                          - len(budget._reserved_slots()))
    state.trace.append({"event": "evidence_aliases", "stage": "investigate", "task_id": task.task_id, "aliases": aliases})
    try:
        hold = budget.hold(estimate_input_tokens(system, user), max_output)
    except BudgetExceeded:
        hold = None  # the call itself will be refused and recorded as before
    return Prepared(
        task=task, current=current, allowed=allowed, aliases=aliases, prior=prior, prior_gaps=prior_gaps,
        system=system, user=user, max_output=max_output,
        retries=max(0, available_attempts - initial_remaining - 1),
        label=_task_label(corpus, task.document_ids), hold=hold, follow_up_limit=follow_up_limit,
    )


def _call_task(prepared: Prepared, client, budget, *, trace: list) -> Reply:
    """Send the prepared call. Safe to run on a worker thread: it touches only the budget, the client and ``trace``."""

    started = perf_counter()
    reply = Reply(trace=trace)
    try:
        reply.result = client.complete_json(
            stage="investigate", system=prepared.system, user=prepared.user, budget=budget, trace=trace,
            task_id=prepared.task.task_id, max_output_tokens=prepared.max_output, timeout_cap=None,
            retries=prepared.retries, retry_prompt=None, hold=prepared.hold,
        )
    except BudgetExceeded as exc:
        reply.error = exc.code
    finally:
        budget.release_hold(prepared.hold)
    reply.seconds = perf_counter() - started
    return reply


def _apply_task(prepared: Prepared, reply: Reply, corpus, budget, state, scope, seen) -> list[Task]:
    """Main thread: record the reply, update the local answer and return follow-up tasks."""

    task, limits = prepared.task, budget.limits
    if reply.trace is not state.trace:
        state.trace.extend(reply.trace)
    state.call_seconds.append(reply.seconds)
    state.timing["call_seconds_total"] += reply.seconds
    state.timing["call_seconds_max"] = max(state.timing["call_seconds_max"], reply.seconds)
    if reply.error:
        state.last_budget_code = reply.error
        state.stopped_reason = state.stopped_reason or reply.error
        state.unresolved.append(f"Stopped investigate: {reply.error}.")
    _progress(state, budget, "investigate", task.task_id, prepared.label, reply)
    data = reply.result
    if data is None:
        state.tasks.append(task.record("skipped_budget" if state.stopped_reason else "provider_failed"))
        return []
    current, allowed, aliases, prior = prepared.current, prepared.allowed, prepared.aliases, prepared.prior
    root_id = task.task_id.split(".", 1)[0]
    state.inspected.update(current)
    state.delivered.update(chunk.document_id for chunk in current.values())
    payload = parse_payload(data)
    corrections: dict[str, list[set[str]]] = {}
    accepted, problems = findings_from_payload(
        payload, allowed, aliases=aliases, rejected_results=state.rejected_results, corrections=corrections,
    )
    _note_problems(state, problems)
    state.findings.extend(accepted)
    _collect_values(accepted, allowed, aliases, state, task.task_id)
    if accepted or not prior:
        retained = []
        for index, finding in enumerate(prior, 1):
            original_ids = {chunk.chunk_id for chunk in finding.evidence}
            if not any(original_ids <= ids for ids in corrections.get(f"F{index}", ())):
                retained.append(finding)
        state.local_answers[root_id] = dedupe(retained + accepted)
        state.local_gaps[root_id] = payload.unresolved
    elif payload.unresolved:
        state.local_gaps[root_id] = tuple(dict.fromkeys((*prepared.prior_gaps, *payload.unresolved)))
    state.tasks.append({
        **task.record("completed", list(current)),
        "findings": [finding_record(finding) for finding in accepted],
        "unresolved": list(payload.unresolved),
    })
    prior_keys = {finding.key() for finding in prior if not finding.uncertainty}
    made_progress = any(not finding.uncertainty and finding.key() not in prior_keys for finding in accepted)
    return _children(task, payload.follow_ups, allowed, aliases, corpus, state, limits, scope.explicit_section_ids,
                     seen, prepared.follow_up_limit, made_progress=made_progress)


def _progress(state: RunState, budget: Budget, stage: str, task_id, label: str, reply: Reply) -> None:
    if state.progress is None:
        return
    now = perf_counter()
    name = " ".join(part for part in (stage, task_id or "", label) if part)
    state.progress(
        f"[{name}] {reply.seconds:.1f}s call | {now - state.started:.0f}s elapsed | "
        f"{budget.input_tokens + budget.output_tokens:,} tokens" + ("" if reply.result is not None else " | no usable reply")
    )


def _value_metric(scope: ResolvedScope) -> str | None:
    return (scope.metric or "the figure the question asks about") if scope.answer_type else None


def _collect_values(accepted: list[Finding], allowed: dict[str, Chunk], aliases: dict[str, str],
                    state: RunState, task_id: str) -> None:
    for finding in accepted:
        if finding.value is None:
            continue
        checked, reason = values.validate_value(finding.value, allowed, aliases)
        if checked is None:
            state.values_dropped.append({"task_id": task_id, "reason": reason, "value": finding.value})
        else:
            state.values.append(checked)


def _ranking(state: RunState, scope: ResolvedScope, question: str) -> dict | None:
    """The host-ordered table, its prompt form and the companies without a validated value."""

    if not scope.answer_type:
        return None
    rows = values.ordered_rows(state.values, question)
    missing = values.missing_companies(rows, scope.filings)
    return {
        "rows": rows, "missing": missing, "table": values.table_markdown(rows, missing, scope.metric),
        "prompt": values.prompt_block(rows, missing),
    }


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
    return min(limits.max_output_tokens, {"plan": 900, "investigate": 1600, "aggregate": 1800,
                                          "verify": claim_check.VERIFY_OUTPUT_TOKENS}.get(
        stage, limits.max_output_tokens,
    ))


def _synthesis_input_cap(limits, assigned: int) -> int:
    # Room for compact conclusions, metadata, and a selection of original excerpts.
    target = max(3600, 1600 + 240 * assigned) if assigned else 1600
    return min(12_000, target, limits.max_tokens // 5)


def _protect_synthesis(budget, scope, *, required: int, aggregates: int, task_cost: int = 700 + 1600) -> int:
    limits = budget.limits
    attempts = max(0, limits.max_provider_attempts - budget.provider_attempts)
    budget.verify_reserve = None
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
    # One claim-check call is held back from the start so late research cannot spend it.
    check = (_verify_input_cap(limits), claim_check.VERIFY_OUTPUT_TOKENS)
    if budget.verify_enabled and spare > 0 and budget.input_tokens_available(out) - initial_floor >= sum(check) + incoming + 1800:
        budget.verify_reserve = check
        spare -= 1
    aggregate_reserve = (_AGGREGATION_INPUT_CAP, _output_cap(limits, "aggregate"))
    affordable = (budget.input_tokens_available(0) - initial_floor) // sum(aggregate_reserve)
    slots = min(max(0, spare), aggregates, max(0, affordable))
    budget.tail += (aggregate_reserve,) * slots
    return slots


def _verify_input_cap(limits: ResourceLimits) -> int:
    return min(9000, max(2500, limits.max_tokens // 8))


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


def _synthesis_packet(question, findings, *, final, coverage, gaps, input_cap, output_tokens, host_values=""):
    """Fit complete conclusions first, then add source excerpts within the same cap."""

    def render(selected, sources=(), gaps=()):
        aliases = evidence_aliases(chunk.chunk_id for finding in selected for chunk in finding.evidence)
        system, user = synthesize_prompt(
            question, selected, final=final, output_tokens=output_tokens, coverage_facts=coverage,
            aliases=aliases, sources=sources, gaps=gaps, host_values=host_values,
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
    needs_check = {chunk.chunk_id for finding in selected if finding.uncertainty or finding.note
                   for chunk in finding.evidence}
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
            if not finding.uncertainty and not finding.note
            and all(chunk.document_id in represented for chunk in finding.evidence)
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
        host_values=(_ranking(state, scope, question) or {}).get("prompt", ""),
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
        state.last_budget_code = exc.code
        if stage not in {"aggregate", "verify"}:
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
             completion: TextCompletion | None, budget: Budget, *, client=None, limits=None,
             pool=None) -> ResearchResponse:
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
    answer = _without_empty_markdown(_clean_sentences(answer, scope, state, allowed).splitlines())
    answer = _check_totals(answer, scope, state)
    answer = _check_group_counts(answer, allowed, scope, state)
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
    ranking = _ranking(state, scope, question)
    host_table = ranking["table"] if ranking else ""
    if host_table:
        # The host table is built from validated quotes and goes in after filtering, so it always survives.
        table_chunks = {row["evidence_id"]: state.inspected[row["evidence_id"]] for row in ranking["rows"]
                        if row["evidence_id"] in state.inspected}
        answer = _insert_after_lead(answer, host_table)
        valid = list({chunk.chunk_id: chunk for chunk in [*table_chunks.values(), *valid]}.values())
    state.host_table = host_table
    if valid:
        answer = _soften_absence(answer, {**state.inspected, **state.synthesis_scope}, state)
    verified = None
    if valid and scope.filings:
        answer, valid, verified = _check_claims(question, answer, valid, state, budget, client, limits, pool)
    if not scope.filings:
        answer = _abstention(scope)
    elif valid and scope.missing:
        answer = ("**Outside the corpus.** Not available: " + ", ".join(scope.missing)
                  + ". The answer covers only filings in the corpus.\n\n" + answer)
    state.coverage_status, state.coverage_reasons = _coverage_status(state, scope, valid)
    return ResearchResponse(
        question=question.strip(), answer=answer + "\n\n" + _coverage_note(state, scope, final=True),
        strategy="rlm", citations=valid,
        verification_status=verified or _status(valid, invalid, state, scope),
    )


_AGREEMENT = re.compile(
    r"\b(?:agreements?|wsa|partnerships?|acqui\w+|mergers?|joint ventures?|licen[sc]\w+|contracts?)\b", re.IGNORECASE)
_YEAR = re.compile(r"(?<![\d,.$])(?:19|20)\d{2}(?!\d|,\d|\.\d)")


_ITEM_LABEL = re.compile(r"\bItems?\s+\d{1,2}[A-Za-z]?\b(?:\s*(?:,|and|or|&)\s*\d{1,2}[A-Za-z]?\b)*", re.IGNORECASE)


def _has_fact_digits(prose: str) -> bool:
    """True when the sentence has a digit that is not part of a year (FY2024, fiscal 2022-2024, "2022, 2023, and 2024") or an Item label (Item 1C)."""

    without_labels = _ITEM_LABEL.sub(" ", _YEAR.sub(" ", prose))
    return bool(re.search(r"\d", without_labels))


_DUPLICATE_SENTENCE = 0.9
_MIN_DUPLICATE_TOKENS = 8


def _paragraph_citation_covers(spans: list[tuple[int, int]], index: int, line: str, prose: str,
                               allowed: dict[str, Chunk] | None, companies: dict[str, str]) -> bool:
    """True when a later citation in the same paragraph line covers this uncited sentence.

    The synthesis prompt asks for evidence markers at the end of each paragraph, so the covering citations are
    those of the next cited sentence in the line. They cover the sentence only when every cited chunk is a known
    synthesis chunk, all of them come from one company, the sentence names no other company in scope, and any
    citations earlier in the line are of that same company (otherwise the sentence could belong to either). The
    paragraph must name that company at or before the sentence ("**ConocoPhillips** completed ... . The deal
    was valued at ..."), and a sentence about a group of companies is never covered by one company's citation.
    """

    if not allowed or _GROUP_NOUN.search(prose):
        return False
    earlier = [ident for start, end in spans[:index] for ident in extract_citation_ids(line[start:end])]
    for start, end in spans[index + 1:]:
        ids = extract_citation_ids(line[start:end])
        if not ids:
            continue
        if any(ident not in allowed for ident in [*ids, *earlier]):
            return False
        tickers = {allowed[ident].ticker for ident in [*ids, *earlier]}
        if len(tickers) != 1 or not set(_named_tickers(prose, companies)) <= tickers:
            return False
        named_so_far = _named_tickers(CITATION_PATTERN.sub(" ", line[:spans[index][1]]), companies)
        return next(iter(tickers)) in named_so_far
    return False


_GROUP_NOUN = re.compile(r"\b(?:companies|issuers|filers|firms|registrants|corporations)\b", re.IGNORECASE)


def _clean_sentences(answer: str, scope: ResolvedScope, state: RunState,
                     allowed: dict[str, Chunk] | None = None) -> str:
    """Drop uncited factual sentences and repeats, one sentence at a time.

    A citation covers the sentence it sits in or follows. It also covers the uncited sentences before it in the
    same paragraph line about the one company its chunks come from, when the paragraph names that company and
    no other (see ``_paragraph_citation_covers``; needs ``allowed``). Otherwise an uncited
    sentence with a number or an agreement term goes. One that only names a company stays when the next
    sentence in its paragraph is cited (a topic sentence) or when it is hedged wording. A sentence whose words
    are almost all in an earlier kept sentence is a repeat, and the first copy stays.
    """

    companies = {filing.ticker: filing.company_name for filing in scope.filings}
    kept_sets: list[set[str]] = []
    cleanup = state.sentence_cleanup
    lines = []
    for line in answer.splitlines():
        stripped = line.strip()
        spans = sentence_spans(line) if stripped and not stripped.startswith(("#", "|")) else []
        if not spans or not CITATION_PATTERN.search(line) or stripped.startswith("**Coverage."):
            lines.append(line)
            continue
        keep = []
        for index, (start, end) in enumerate(spans):
            text = line[start:end]
            prose = CITATION_PATTERN.sub(" ", text)
            words = set(novelty.tokens(prose))
            reason = None
            if not CITATION_PATTERN.search(text):
                next_cited = index + 1 < len(spans) and bool(CITATION_PATTERN.search(line[spans[index + 1][0]:spans[index + 1][1]]))
                if _has_fact_digits(prose) or _AGREEMENT.search(prose):
                    reason = "uncited_removed"
                elif not (_HEDGED.search(prose) or _ABSENCE.search(prose)):
                    if _named_tickers(prose, companies) and not next_cited:
                        reason = "uncited_removed"
                if reason and _paragraph_citation_covers(spans, index, line, prose, allowed, companies):
                    reason = None
                    cleanup["kept_by_paragraph_citation"] += 1
                    state.paragraph_covered.add(" ".join(text.split()))
            if reason is None and len(words) >= _MIN_DUPLICATE_TOKENS and any(
                    len(words & earlier) / min(len(words), len(earlier)) >= _DUPLICATE_SENTENCE
                    and len(words & earlier) / len(words | earlier) >= 0.5 for earlier in kept_sets if earlier):
                reason = "duplicate_removed"
            if reason:
                cleanup[reason] += 1
                cleanup["details"].append({"reason": reason, "text": prose.strip()[:240]})
                state.removed_components.append(f"Removed a {reason.split('_')[0]} sentence: {prose.strip()[:160]}")
                continue
            kept_sets.append(words)
            keep.append(text)
        if keep:
            lines.append(line[:spans[0][0]] + " ".join(keep))
    return "\n".join(lines)


_NUMBER_WORDS = {
    **{word: value for value, word in enumerate(
        "one two three four five six seven eight nine ten eleven twelve thirteen fourteen fifteen sixteen seventeen "
        "eighteen nineteen".split(), 1)},
    **{word: value for value, word in zip(range(20, 100, 10),
                                          "twenty thirty forty fifty sixty seventy eighty ninety".split())},
}
_TOTAL_PHRASE = re.compile(
    r"\b(?P<quant>all(?: of the)?|each of the|every one of the)\s+"
    r"(?P<number>\d{1,3}|(?:twenty|thirty|forty|fifty|sixty|seventy|eighty|ninety)(?:[- ](?:one|two|three|four|five|six|seven|eight|nine))?"
    r"|one hundred|(?:one|two|three|four|five|six|seven|eight|nine|ten|eleven|twelve|thirteen|fourteen|fifteen|"
    r"sixteen|seventeen|eighteen|nineteen))\s+(?P<adjective>(?:reviewed|assigned|sampled|corpus)\s+)?"
    r"(?P<noun>companies|issuers|filers|firms|registrants|corporations|filings|10-Ks|10-K filings|annual reports)\b",
    re.IGNORECASE,
)
_FILING_NOUNS = {"filings", "10-ks", "10-k filings", "annual reports"}


def _spoken_number(raw: str) -> int | None:
    text = raw.lower().replace("-", " ")
    if text.isdigit():
        return int(text)
    if text == "one hundred":
        return 100
    parts = text.split()
    values = [_NUMBER_WORDS.get(part) for part in parts]
    return sum(values) if values and all(value is not None for value in values) else None


def _check_totals(answer: str, scope: ResolvedScope, state: RunState) -> str:
    """Fix or soften "all N companies" claims that do not match the scope.

    A company total is checked against the number of companies in scope and a filing total against the number
    of filings. A wrong number equal to the other count is corrected. Any other wrong number is softened.
    """

    companies = len({filing.ticker for filing in scope.filings})
    filings = len(scope.filings)
    if not companies:
        return answer

    def fix(match: re.Match) -> str:
        noun = match["noun"].lower()
        expected, other = (filings, companies) if noun in _FILING_NOUNS else (companies, filings)
        number = _spoken_number(match["number"])
        if number is None or number == expected:
            return match[0]
        adjective = match["adjective"] or ""
        if number == other and other != expected:
            after = f"{match['quant']} {expected} {adjective}{match['noun']}"
            kind = "corrected"
        else:
            after = f"{match['quant']} {adjective or 'reviewed '}{match['noun']}"
            kind = "softened"
        state.count_fixes.append({"before": match[0], "after": after, "kind": kind, "expected": expected})
        return after

    return "\n".join(
        _TOTAL_PHRASE.sub(fix, line) if not line.lstrip().startswith("|") else line for line in answer.splitlines()
    )


_GROUP_COUNT = re.compile(
    r"(?<![\w,-])(?P<number>\d{1,2}|one|two|three|four|five|six|seven|eight|nine|ten|eleven|twelve|thirteen|fourteen|"
    r"fifteen|sixteen|seventeen|eighteen|nineteen|twenty|twenty[- ]one|twenty[- ]two|twenty[- ]three|twenty[- ]four)"
    r"\s+(?P<noun>companies|issuers|filers|firms)\b(?!\s+(?:of|out of|in the corpus)\b)",
    re.IGNORECASE,
)
_COUNT_WORDS = ("zero one two three four five six seven eight nine ten eleven twelve thirteen fourteen fifteen "
                "sixteen seventeen eighteen nineteen twenty").split()


def _check_group_counts(answer: str, allowed: dict, scope: ResolvedScope, state: RunState) -> str:
    """Make "Four companies did X" agree with the companies listed for it.

    Applies to a count in the first two sentences of a paragraph. When the count's own sentence lists the
    companies (it cites or names them), only that sentence is counted, and the count is corrected only when the
    companies it names and the companies it cites are the same set. Otherwise (a topic sentence such as
    "Four companies changed wording.") the companies cited in the paragraph are counted. A count equal to the
    whole scope is left to the total check.
    """

    total = len({filing.ticker for filing in scope.filings})
    companies = {filing.ticker: getattr(filing, "company_name", "") or "" for filing in scope.filings}
    lines = []
    for line in answer.splitlines():
        prose = line.lstrip()
        if not prose or prose.startswith(("|", "#")):
            lines.append(line)
            continue
        found = None
        for start, end in sentence_spans(line)[:2]:
            match = _GROUP_COUNT.search(CITATION_PATTERN.sub("", line[start:end]))
            if match:
                found = (start, end, match)
                break
        if found is None:
            lines.append(line)
            continue
        start, end, match = found
        sentence = line[start:end]
        cited_here = {allowed[ident].ticker for ident in extract_citation_ids(sentence) if ident in allowed}
        named = set(_named_tickers(CITATION_PATTERN.sub(" ", sentence), companies)) if any(companies.values()) else set()
        if cited_here or len(named) >= 2:
            listed = len(named) if named == cited_here else 0     # the sentence lists its members: both signals agree
        else:
            listed = len({allowed[ident].ticker for ident in extract_citation_ids(line) if ident in allowed})
        number = _spoken_number(match["number"])
        if number and listed >= 2 and number != listed and number != total and listed <= len(_COUNT_WORDS) - 1:
            word = match["number"]
            after_number = str(listed) if word.isdigit() else _COUNT_WORDS[listed]
            if word[:1].isupper():
                after_number = after_number.capitalize()
            pattern = re.compile(rf"(?<![\w,-]){re.escape(word)}(\s+{re.escape(match['noun'])}\b)")
            fixed, replaced = pattern.subn(lambda hit: after_number + hit[1], sentence, count=1)
            if replaced:
                line = line[:start] + fixed + line[end:]
                state.count_fixes.append({"before": f"{word} {match['noun']}", "after": f"{after_number} {match['noun']}",
                                          "kind": "group_corrected", "expected": listed})
        lines.append(line)
    return "\n".join(lines)


def _insert_after_lead(answer: str, table: str) -> str:
    """Put the table after the headline and the first paragraph of prose."""

    paragraphs = re.split(r"\n\s*\n", answer.strip())
    index = 0
    while index < len(paragraphs) and (
            re.fullmatch(r"#{1,6}\s+.*", paragraphs[index].strip())
            or re.fullmatch(r"\*\*[^*\n]+\*\*", paragraphs[index].strip())):
        index += 1
    index = min(len(paragraphs), index + 1)
    return "\n\n".join([*paragraphs[:index], table, *paragraphs[index:]]).strip()


def _verify_plan(budget: Budget, limits: ResourceLimits, concurrency: int) -> tuple[int, int] | tuple[None, str]:
    """(call cap, input tokens per call) from what the run has left, or (None, reason)."""

    out = claim_check.VERIFY_OUTPUT_TOKENS
    tokens_left = budget.input_tokens_available(0)
    attempts_left = (limits.max_provider_attempts - budget.provider_attempts - budget.held_attempts
                     - len(budget._reserved_slots()))
    waves = int(max(0.0, budget.deadline - budget.clock()) // max(1.0, budget.slot_seconds(out)))
    cap = min(claim_check.MAX_CALLS, attempts_left, waves * max(1, concurrency))
    if attempts_left <= 0:
        return None, "provider_attempt_limit"
    if cap <= 0:
        return None, "deadline"
    while cap >= 1:
        per_call = tokens_left // cap - out
        if per_call >= 1500:
            return cap, min(claim_check.CALL_INPUT_TOKENS, per_call)
        cap -= 1
    return None, "token_limit"


def _call_json(client, budget: Budget, *, stage: str, task_id: str, system: str, user: str, max_output: int,
               hold=None) -> Reply:
    """One JSON call that is safe to run on a worker thread: it records into its own trace."""

    started = perf_counter()
    reply = Reply(trace=[])
    try:
        reply.result = client.complete_json(
            stage=stage, system=system, user=user, budget=budget, trace=reply.trace, task_id=task_id,
            max_output_tokens=max_output, timeout_cap=None, retries=0, retry_prompt=None, hold=hold,
        )
    except BudgetExceeded as exc:
        reply.error = exc.code
    finally:
        budget.release_hold(hold)
    reply.seconds = perf_counter() - started
    return reply


def _check_claims(question, answer, valid, state: RunState, budget: Budget, client, limits, pool=None):
    """Check published sentences against their cited chunks: numbers first, then batched model judgements.

    Calls cover the riskiest sentences first and run on the shared thread pool. Only an explicit
    ``unsupported`` verdict removes a sentence. A skipped or failed check leaves the answer as it is.
    Returns the answer, its citations and the verification status (None when no check was asked for).
    """

    chunks = {**state.inspected, **state.synthesis_scope, **{chunk.chunk_id: chunk for chunk in valid}}
    exempt = set()
    for finding in state.synthesis_findings:
        if finding.calculation:
            exempt.update(float(op["value"]) for op in finding.calculation["operands"])
            exempt.add(float(finding.calculation["result"]))
    units = claim_check.published_units(answer, state.host_table, state.paragraph_covered)
    for unit in units:
        unit.unmatched = claim_check.unmatched_numbers(
            unit.text, [chunks[ident] for ident in unit.chunk_ids if ident in chunks], exempt,
        )
    record = {
        "enabled": state.verify_enabled, "status": "disabled", "calls": 0, "units": len(units),
        "supported": 0, "partial": 0, "unsupported": 0, "unchecked": len(units),
        "numbers_unmatched": sum(len(unit.unmatched) for unit in units), "skipped_reason": None, "details": [],
    }
    state.verification = record
    if not state.verify_enabled or not units:
        if state.verify_enabled:
            record["status"] = "skipped"
            record["skipped_reason"] = "no_cited_units"
        return answer, valid, None
    budget.verify_reserve = None  # the held slot is spent now, so the plan is made from what remains
    record["status"] = "skipped"
    cap, detail = _verify_plan(budget, limits, state.concurrency)
    calls = []
    if cap is None:
        record["skipped_reason"] = detail
    else:
        calls = claim_check.build_calls(units, chunks, input_tokens=detail, max_calls=cap)
        record["calls_planned"] = len(calls)
        if not calls:
            record["skipped_reason"] = "no_checkable_units"
    holds = []
    for call in calls:
        try:
            holds.append(budget.hold(estimate_input_tokens(call.system, call.user), claim_check.VERIFY_OUTPUT_TOKENS))
        except BudgetExceeded as exc:
            record["skipped_reason"] = record["skipped_reason"] or exc.code
            break
    calls = calls[:len(holds)]

    def send(index: int) -> Reply:
        call = calls[index]
        return _call_json(client, budget, stage="verify", task_id=f"verify-{index + 1}", system=call.system,
                          user=call.user, max_output=claim_check.VERIFY_OUTPUT_TOKENS, hold=holds[index])

    if pool is not None and len(calls) > 1:
        replies = [future.result() for future in [pool.submit(send, index) for index in range(len(calls))]]
    else:
        replies = [send(index) for index in range(len(calls))]
    for index, (call, reply) in enumerate(zip(calls, replies)):
        state.trace.extend(reply.trace)
        if reply.error:
            state.last_budget_code = reply.error
            state.unresolved.append(f"Stopped verify: {reply.error}.")
        _progress(state, budget, "verify", f"verify-{index + 1}", f"{len(call.units)} units", reply)
        if reply.result is None:
            record["skipped_reason"] = record["skipped_reason"] or reply.error or (
                budget.errors[-1] if budget.errors else "unavailable")
            continue
        record["calls"] += 1
        record["status"] = "checked"
        for number, (verdict, reason) in claim_check.parse_verdicts(reply.result, call.units).items():
            units[number].verdict, units[number].reason = verdict, reason
    if record["status"] != "checked" and not record["skipped_reason"]:
        record["skipped_reason"] = "unavailable"
    for unit in units:
        if unit.verdict == "supported" and unit.unmatched:
            unit.verdict = "partial"
            unit.reason = ("numbers not found in cited text: " + ", ".join(unit.unmatched)
                           + (f"; {unit.reason}" if unit.reason else ""))[:200]
        if unit.verdict is not None:
            record[unit.verdict] += 1
        record["details"].append({
            "unit": unit.text.strip()[:200], "verdict": unit.verdict or "unchecked", "reason": unit.reason,
            "numbers_unmatched": unit.unmatched,
        })
    record["unchecked"] = sum(unit.verdict is None for unit in units)
    if record["status"] != "checked":
        return answer, valid, "partial"
    checked = _without_empty_markdown(claim_check.apply_verdicts(answer, units).splitlines())
    kept = list({ident: chunks[ident] for ident in extract_citation_ids(checked) if ident in chunks}.values())
    if not kept:
        state.removed_components.append("Claim check removed every cited unit.")
        return ("Insufficient verified evidence: the cited excerpts did not support the synthesized claims.",
                [], "unsupported")
    done = not (record["partial"] or record["unchecked"])
    return checked, kept, "supported" if done else "partial"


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
            if phrase.startswith(("lack", "omit")):
                return "did not show, in the reviewed excerpts,"
            if phrase.startswith(("is silent", "make")):
                return "did not show, in the reviewed excerpts, any mention of"
            if phrase in ("no mention of", "no reference to"):
                word, _, tail = phrase.partition(" ")[2].partition(" ")
                return f"no {word}, in the reviewed excerpts, {tail}"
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


_OPTIONAL_NOT_RUN = {"skipped_budget", "skipped_depth", "skipped_priority", "skipped_no_progress"}


def _optional_not_run(state: RunState) -> int:
    """Follow-ups (depth > 1) that never ran. Informational: they do not make coverage partial."""

    return sum(task["depth"] > 1 and task["status"] in _OPTIONAL_NOT_RUN for task in state.tasks)


def _first_pass_incomplete(state: RunState) -> int:
    """Initial investigations (depth 1) that did not complete and left an assigned filing unanalyzed."""

    outcomes: dict[str, list[dict]] = defaultdict(list)
    for task in state.tasks:
        if task["depth"] == 1:
            outcomes[task["task_id"].split(".", 1)[0]].append(task)
    return sum(
        not any(task["status"] == "completed" for task in tasks)
        and not all(ident in state.delivered for task in tasks for ident in task["document_ids"])
        for tasks in outcomes.values()
    )


def _coverage_status(state: RunState, scope: ResolvedScope, valid: Sequence[Chunk] = ()) -> tuple[str, list[str]]:
    """Partial only when assigned filings, first-pass work or the synthesis itself fell short.

    Skipped optional follow-ups, depth prunes and conclusions left out of the synthesis context are reported
    separately. A company whose accepted findings have no citation in the published answer is a shortfall.
    """

    reasons = []
    labels = _filing_labels(scope)
    unanalyzed = [labels[filing.document_id] for filing in scope.filings if filing.document_id not in state.delivered]
    if unanalyzed:
        shown = ", ".join(unanalyzed[:4]) + (f" (+{len(unanalyzed) - 4} more)" if len(unanalyzed) > 4 else "")
        reasons.append(f"filings not analyzed: {shown}")
    if scope.missing:
        reasons.append("requested sources outside the corpus: " + ", ".join(scope.missing[:4]))
    incomplete = _first_pass_incomplete(state)
    if incomplete:
        reasons.append(f"{incomplete} first-pass investigation(s) not completed")
    if state.synthesis_status in {"fallback", "recovered", "unavailable"}:
        reasons.append(f"synthesis {state.synthesis_status}")
    if scope.filings and state.synthesis_status != "unavailable":
        cited = {chunk.ticker for chunk in valid}
        names = {chunk.ticker: chunk.company_name for finding in _local_findings(state) for chunk in finding.evidence}
        missing = sorted(
            names[ticker] for ticker in {chunk.ticker for finding in _local_findings(state) if not finding.uncertainty
                                         for chunk in finding.evidence} - cited
        )
        if missing:
            shown = ", ".join(missing[:4]) + (f" (+{len(missing) - 4} more)" if len(missing) > 4 else "")
            reasons.append(f"no published citation for companies with findings: {shown}")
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
        invalid or state.stopped_reason or scope.missing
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
    companies = len({filing.ticker for filing in scope.filings})
    years = sorted({filing.fiscal_year for filing in scope.filings})
    lines = [
        f"**Coverage.** Scope: {companies} companies, {len(assigned)} filings (one 10-K per company per fiscal year)"
        + (f", fiscal years {', '.join(str(year) for year in years)}" if years else "")
        + (". When you state a total, use these exact counts and the right noun (companies or filings). " if not final else ". ")
        + f"Excerpts were reviewed for {len(state.delivered & assigned_set)} of {len(assigned)} assigned filings. "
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
    check = state.verification
    if final and check.get("status") == "checked":
        lines.append(
            f"Claim check: {check['supported']} supported, {check['partial']} partially supported, "
            f"{check['unsupported']} removed as unsupported, {check['unchecked']} unchecked."
        )
    elif final and check.get("enabled"):
        lines.append(f"Claim check was skipped ({check.get('skipped_reason') or 'unavailable'}).")
    not_run = _optional_not_run(state)
    if final and state.synthesis_omissions:
        lines.append(f"Synthesis omitted {state.synthesis_omissions} local conclusion(s) from its context.")
    if final and not_run:
        lines.append(f"{not_run} optional follow-up investigation(s) were not run.")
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
        "query_plan": state.query_plan,
        "concurrency": state.concurrency,
        "timing": {key: round(value, 3) if isinstance(value, float) else value for key, value in state.timing.items()},
        "sentence_cleanup": state.sentence_cleanup,
        "count_fixes": state.count_fixes,
        "peak_committed_tokens": budget.peak_committed_tokens,
        "novelty_checks": state.novelty_checks,
        "verification": state.verification or {"enabled": False, "status": "disabled"},
        "ranking": None if not scope.answer_type else {
            "answer_type": scope.answer_type, "metric": scope.metric,
            "table": state.host_table, "dropped_values": state.values_dropped,
            "validated_values": [{key: row.get(key) for key in ("ticker", "display", "value", "as_of", "evidence_id", "quote_mismatch")}
                                 for row in state.values],
            "companies_without_value": (_ranking(state, scope, question) or {}).get("missing", []),
        },
        "optional_follow_ups_not_run": _optional_not_run(state),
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
