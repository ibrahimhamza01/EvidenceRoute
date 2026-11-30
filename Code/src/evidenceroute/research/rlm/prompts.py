"""Short instructions for the plan, investigation, and synthesis calls."""

from __future__ import annotations

import json
from collections.abc import Sequence

from evidenceroute.research.rlm.findings import Finding
from evidenceroute.schemas import Chunk

PLAN_SYSTEM = """You plan research over SEC Form 10-K filings. Python resolves companies, years, and documents. Return one JSON object and nothing else.
{"objective": str, "criteria": [str], "queries": [str], "tickers": [str] or null, "fiscal_years": [int] or null, "document_ids": [str] or null, "section_ids": [str] or null}
Use null for fields without a preference. Copy exact document IDs and section IDs from the catalog. Your section choices are initial search preferences. Only the question can restrict sections. Provide short queries usable within each filing, including exact statement headings or row labels when known. Put the best query for the primary disclosure first. For quantitative questions, target the requested reporting scope and prefer directly reported results. Do not answer the research question."""

_FINDING = '{"claim": str, "evidence_ids": [str], "uncertainty": str or null}'
ANALYSIS_SYSTEM = """Analyze the delivered SEC filing excerpts. Return one JSON object with findings, follow_ups and unresolved. Cite evidence by its short alias, such as E1.
Give concise, question-responsive findings, most important first. Combine related facts and leave out incidental background. Use only facts visible in the cited excerpts. Never complete missing table rows or columns, infer unseen values from memory, or cite a passage that does not contain the stated information. When an important value or its labels are cut off, request the adjacent passage or leave the value unresolved.
For quantitative claims, establish the reporting entity, scope, period and units from headings, table headers, notes and surrounding text. Distinguish consolidated results from parent-only, subsidiary, segment and other narrower figures. Prefer direct disclosures for the requested scope, including a reported change or explanation. Distinguish management's stated drivers from inferences.
Build on prior accepted findings and report new evidence or corrections. Request distinct follow-ups only for material gaps, most important first. Skip incidental reconciliations. Use distinct search terms and include exact statement headings or table-row labels when known. If a derived figure conflicts with a reported figure, request focused evidence or state the uncertainty. Omit a derived conclusion when its scope or operands are uncertain. Report missing evidence as a gap in the indexed excerpts, never as absence of a disclosure in the filing.
For a necessary derived finding only, add calculation to that finding: {"op": "add"|"subtract"|"multiply"|"divide", "operands": [{"value": number, "unit": str, "evidence_id": str}], "result": number, "result_unit": str}. Copy operand numbers from the cited passage and use the actual reporting units. Report each arithmetic result in its own finding; avoid chained operations using unreported operands."""

_AGGREGATE_SYSTEM = (
    'Summarize the supplied SEC filing findings in one JSON object with '
    f'"findings": [{_FINDING}]. Give a compact summary per represented company. '
    "Combine related findings while retaining the requested quantities, periods, units, reporting distinctions, "
    "material uncertainty and counterevidence. Return a material finding separately if combining it would erase a distinction. "
    "Drop repetitions, peripheral details and superseded gaps. Cite the original evidence by its short "
    "alias, and include every alias needed to support the combined claims. Use only the supplied facts. Do not add arithmetic."
)
_FINAL_SYSTEM = """Answer concisely in Markdown. Start with the requested results, including directly supported figures and periods. Use cited bullets or short paragraphs for each source and the main differences. Omit incidental details and unrequested reconciliations. End every substantive paragraph or bullet with a separate marker per supporting alias, for example [chunk:E1] [chunk:E2]. If using a table, cite each substantive row in that row. Use only facts supported by the supplied findings, preserve reporting scope and units, and use only supplied checked arithmetic. Attribute each restriction, obligation and causal explanation only to the company and activity supported by the evidence. State any material evidence gaps without implying the filing lacks a disclosure. Return Markdown only. The host adds coverage."""


def plan_prompt(question: str, catalog: str, *, max_queries: int = 3) -> tuple[str, str]:
    user = f"Question:\n{question.strip()}\n\nCatalog:\n{catalog}\n\nReturn the plan JSON with at most {max_queries} queries."
    return PLAN_SYSTEM, user


def investigate_prompt(
    question: str,
    *,
    task_id: str,
    objective: str,
    criteria: tuple[str, ...],
    queries: tuple[str, ...],
    authorized: str,
    section_guidance: str,
    passages: list[Chunk],
    aliases: dict[str, str],
    prior_findings: Sequence[Finding] = (),
) -> tuple[str, str]:
    criteria_text = "\n".join(f"- {item}" for item in criteria) or "- Use the applicable part of the question."
    blocks = []
    alias_by_chunk = {ident: alias for alias, ident in aliases.items()}
    for chunk in passages:
        blocks.append(
            f"[{alias_by_chunk[chunk.chunk_id]}] {chunk.document_id} | "
            f"{chunk.ticker} FY{chunk.fiscal_year} | {chunk.section_id} {chunk.section_name}\n{chunk.text}"
        )
    evidence = "\n\n".join(blocks) if blocks else "No excerpts were retrieved."
    prior = ""
    if prior_findings:
        lines = [
            f"- {finding.claim}" + (f" (Uncertainty: {finding.uncertainty})" if finding.uncertainty else "")
            for finding in prior_findings
        ]
        prior = (
            "Earlier accepted findings for context. Any aliases in them belong to earlier calls. "
            "Cite the current excerpts for new claims.\n" + "\n".join(lines) + "\n\n"
        )
    user = (
        f"Original question for context:\n{question.strip()}\n\n"
        f"Task: {task_id}\n"
        f"Local objective: {objective}\n"
        f"Authorized documents: {authorized}\n"
        f"{section_guidance}\n"
        "Answer only the portion of the original question relevant to the authorized documents. "
        "Keep all searches within this inventory and investigate only its companies and filings. "
        "Report gaps only for this assignment. Leave cross-partition comparison to aggregation.\n"
        f"Research criteria for context (apply only those relevant to these sources):\n{criteria_text}\n"
        f"Searches run: {', '.join(queries)}\n\n"
        f"{prior}Excerpts:\n{evidence}\n\n"
        f'Return {{"findings": [{_FINDING}], "follow_ups": [{{"objective": str, "queries": [str], '
        '"document_ids": [str] or null, "section_ids": [str] or null, "evidence_ids": [str] or null, '
        '"adjacent": "before"|"after"|null}], '
        '"unresolved": [str]}. Use exact authorized document IDs in follow-ups. '
        "For a neighboring passage, set adjacent relative to the first delivered evidence_id. "
        "Cite the passage establishing the reporting scope along with the passage containing the value, if they differ. "
        "Use new, focused queries, or an empty list for a reread by itself. "
        "Report only material uncertainties about the assigned sources."
    )
    return ANALYSIS_SYSTEM, user


def synthesize_prompt(
    question: str,
    findings: list[Finding],
    *,
    final: bool,
    coverage_facts: str,
    aliases: dict[str, str],
) -> tuple[str, str]:
    evidence = {chunk.chunk_id: chunk for finding in findings for chunk in finding.evidence}
    alias_by_chunk = {ident: alias for alias, ident in aliases.items()}
    rows = []
    for finding in findings:
        refs = " ".join(f"[chunk:{alias_by_chunk[chunk.chunk_id]}]" for chunk in finding.evidence)
        uncertainty = f" (Uncertainty: {finding.uncertainty})" if finding.uncertainty else ""
        calculation = ""
        if finding.calculation:
            checked = {
                **finding.calculation,
                "operands": [
                    {**op, "evidence_id": alias_by_chunk[op["evidence_id"]]}
                    for op in finding.calculation["operands"]
                ],
            }
            calculation = f" Checked calculation: {json.dumps(checked, separators=(',', ':'))}"
        rows.append(f"- {finding.claim}{uncertainty}{calculation} {refs}")
    sources: dict[str, list[str]] = {}
    for alias, ident in aliases.items():
        chunk = evidence[ident]
        source = f"{chunk.ticker} FY{chunk.fiscal_year} ({chunk.document_id})"
        sources.setdefault(source, []).append(f"[chunk:{alias}] {chunk.section_id}")
    legend = "\n".join(f"{source}: {', '.join(refs)}" for source, refs in sources.items())
    stage = "final answer" if final else "intermediate consolidation"
    instruction = (
        f"Coverage facts:\n{coverage_facts}\n\n"
        "Answer the question from the supplied findings. Compare sources across partitions where supported."
        if final else
        "Summarize only sources represented by this batch. Leave comparisons across batches to final synthesis. "
        "Condense each company's findings, prioritizing facts needed to answer the question."
    )
    user = (
        f"Original question:\n{question.strip()}\n\n"
        f"Stage: {stage}\n"
        f"{instruction}\n\n"
        f"Evidence aliases for this call:\n{legend}\n\n"
        "Findings:\n" + ("\n".join(rows) if rows else "None.")
    )
    return (_FINAL_SYSTEM if final else _AGGREGATE_SYSTEM), user
