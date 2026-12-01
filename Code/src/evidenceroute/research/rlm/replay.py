"""Synthesize saved research or recover an archived answer without running retrieval."""

from __future__ import annotations

import json
from pathlib import Path
from time import perf_counter

from evidenceroute.research.rlm.corpus import CorpusView
from evidenceroute.research.rlm.findings import evidence_record, findings_from_payload, parse_payload
from evidenceroute.research.rlm.limits import Budget, ResourceLimits
from evidenceroute.research.rlm.provider import JsonClient, TextCompletion, Transport, sanitize_trace_text
from evidenceroute.research.rlm.scope import ResolvedScope
from evidenceroute.research.rlm.workflow import (
    ResearchResult,
    RunState,
    _aggregate,
    _eligible_chunks,
    _note_problems,
    _persist,
    _publish,
    _report,
    evidence_record_filing,
)


def replay_synthesis(
    report_path: str | Path,
    trace_path: str | Path,
    corpus: CorpusView,
    *,
    transport: Transport | None = None,
    limits: ResourceLimits | None = None,
    model_name: str = "claude-sonnet-4.5",
    output_report: str | Path | None = None,
    output_trace: str | Path | None = None,
) -> ResearchResult:
    """A missing transport selects offline recovery from the archived final reply."""

    source_paths = {Path(report_path).resolve(), Path(trace_path).resolve()}
    output_paths = [Path(path).resolve() for path in (output_report, output_trace) if path is not None]
    if source_paths.intersection(output_paths) or len(set(output_paths)) != len(output_paths):
        raise ValueError("Replay outputs must use distinct paths outside the source artifacts.")
    if transport is not None and limits is None:
        raise ValueError("A new synthesis requires explicit resource limits.")
    started = perf_counter()
    saved = json.loads(Path(report_path).read_text(encoding="utf-8"))
    events = [json.loads(line) for line in Path(trace_path).read_text(encoding="utf-8").splitlines() if line.strip()]
    question = saved["question"]
    original = saved["scope"]
    state = RunState()
    filings = []
    for record in original["assigned_documents"]:
        filing = corpus.filing(record["document_id"])
        if filing is not None and record == evidence_record_filing(filing):
            filings.append(filing)
        else:
            state.unresolved.append(f"Saved filing does not match the canonical corpus: {record['document_id']}")
    scope = ResolvedScope(
        original["objective"], tuple(original["criteria"]), tuple(original["queries"]), original["queries_omitted"],
        tuple(filings), tuple(original["section_ids"]), tuple(original["explicit_section_ids"]),
        tuple(original["missing"]), original["scope_source"],
    )
    assigned = {filing.document_id for filing in filings}
    state.eligible_chunks = _eligible_chunks(corpus, scope)
    inspected_ids = set(saved["inspected_evidence_ids"])
    maps = {}
    archived = None
    for event in events:
        stage = event.get("stage")
        key = stage, event.get("task_id")
        kind = event["event"]
        if kind == "evidence_aliases":
            maps[key] = event["aliases"]
        if kind == "retrieval" and event["document_id"] in assigned:
            document_id = event["document_id"]
            state.searched.add(document_id)
            if event["hit_ids"] or event.get("exact_hit_id"):
                state.retrieved.add(document_id)
        if kind == "reread":
            state.retrieved.update(
                chunk.document_id for ident in event["hit_ids"]
                if (chunk := corpus.get_chunk(ident)) is not None and chunk.document_id in assigned
            )
        if kind != "provider":
            continue
        if stage == "investigate" and event["accepted"]:
            prompt = event["request"]["user"]
            for alias, ident in maps.get(key, {}).items():
                chunk = corpus.get_chunk(ident)
                if (ident in inspected_ids and chunk is not None and chunk.document_id in assigned
                        and (not scope.explicit_section_ids or chunk.section_id.lower() in scope.explicit_section_ids)
                        and f"\n[{alias}] {chunk.document_id} | " in prompt
                        and sanitize_trace_text(chunk.text) in prompt):
                    state.inspected[ident] = chunk
        if stage == "answer" and event.get("response_text") and event.get("stop_reason") in {"end_turn", "max_tokens"}:
            archived = (event, maps.get(key, {}))

    state.delivered.update(chunk.document_id for chunk in state.inspected.values())
    state.retrieved.update(state.delivered)
    if inspected_ids.difference(state.inspected):
        state.unresolved.append(f"Could not confirm {len(inspected_ids.difference(state.inspected))} saved passage deliveries.")
    if saved["incomplete"].get("stopped_reason") or saved.get("verification_status") == "partial":
        state.unresolved.append("The source research run reported incomplete investigation or synthesis.")

    def load_findings(records):
        payload = []
        for finding in records:
            references = finding["evidence"]
            if all((chunk := state.inspected.get(ref["chunk_id"])) is not None and evidence_record(chunk) == ref
                   for ref in references):
                payload.append({**finding, "evidence_ids": [ref["chunk_id"] for ref in references]})
            else:
                state.removed_components.append(f"Saved finding has unavailable or mismatched evidence: {finding['claim'][:120]}")
        accepted, problems = findings_from_payload(parse_payload({"findings": payload}), state.inspected)
        _note_problems(state, problems)
        return accepted

    state.findings = load_findings(saved["findings"])
    if "local_answers" in saved:
        for local in saved["local_answers"]:
            state.local_answers[local["task_id"]] = load_findings(local["findings"])
            state.local_gaps[local["task_id"]] = tuple(local["unresolved"])
    else:
        state.local_answers["archive"] = state.findings
        # Legacy reports lack per-task current gaps. Source uncertainty remains on each finding.
    budget = Budget(limits or ResourceLimits(max_provider_attempts=0))
    final = None
    mode = "new_synthesis" if transport is not None else "archived_text"
    if transport is not None:
        final = _aggregate(question, JsonClient(transport, model_name), budget, state, budget.limits, scope)
    elif archived:
        event, aliases = archived
        state.synthesis_aliases = aliases
        eligible = {chunk.chunk_id for finding in state.findings for chunk in finding.evidence}
        state.synthesis_scope = {ident: state.inspected[ident] for ident in aliases.values() if ident in eligible}
        state.synthesis_findings = state.findings
        final = TextCompletion(event["response_text"], truncated=event["stop_reason"] == "max_tokens")
    else:
        state.unresolved.append("No usable final provider text was present in the archived trace.")
    response = _publish(question, state, scope, final, budget)
    source_id = saved["question_id"]
    current = _report(
        question, f"{source_id}-replay", model_name if transport is not None else saved["model_name"],
        "saved_evidence", budget.limits, budget, state, scope, (), response, perf_counter() - started,
    )
    current["replay"] = {
        "mode": mode, "source_question_id": source_id,
        "source_provider_attempts": saved["provider_attempts"], "source_total_tokens": saved["total_tokens"],
        "source_corpus_operations": saved["corpus_operations"],
    }
    _persist(current, state, output_report, output_trace)
    return ResearchResult(response, current, state.trace)
