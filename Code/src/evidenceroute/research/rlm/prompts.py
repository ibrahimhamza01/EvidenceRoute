"""Short instructions for the plan, investigation, and synthesis calls."""

from __future__ import annotations

import json

from evidenceroute.research.rlm.findings import Finding, excerpt
from evidenceroute.schemas import Chunk

PLAN_SYSTEM = """You plan research over SEC Form 10-K filings. Python resolves companies, years, and documents. Return one JSON object and nothing else.
{"objective": str, "criteria": [str], "queries": [str], "tickers": [str] or null, "fiscal_years": [int] or null, "document_ids": [str] or null, "section_ids": [str] or null}
Use null when you are not restricting a field. Copy exact document ids from the catalog. Provide at most three short queries that can be reused within each filing. Put the best query for the primary disclosure first. For quantitative questions, target the requested reporting scope and prefer directly reported results. Do not answer the research question."""

_FINDING = '{"claim": str, "evidence_ids": [str], "uncertainty": str or null}'
ANALYSIS_SYSTEM = """You analyze SEC filing excerpts as evidence. Return one JSON object with findings, follow_ups and unresolved. Cite only delivered chunk IDs.
For quantitative claims, establish the reporting entity, scope, period and units from headings, table headers, notes and surrounding text. Distinguish consolidated results from parent-only, subsidiary, segment and other narrower figures. Prefer direct disclosures for the requested scope, including a reported change or explanation. Distinguish management's stated drivers from inferences.
If a passage begins mid-sentence, a table is incomplete or its scope is unclear, request adjacent context or a focused search for the missing heading, statement or discussion. If a derived figure conflicts with a reported figure, request a focused follow-up within the authorized sources or state the uncertainty. Omit a derived conclusion when its scope or operands are uncertain. A missing passage cannot establish that a disclosure is absent.
For a necessary derived finding only, add calculation to that finding: {"op": "add"|"subtract"|"multiply"|"divide", "operands": [{"value": number, "unit": str, "evidence_id": str}], "result": number, "result_unit": str}. Copy operand numbers from the cited passage and use the actual reporting units. Report each arithmetic result in its own finding; avoid chained operations using unreported operands."""

_AGGREGATE_SYSTEM = (
    'Consolidate the supplied SEC filing findings. Treat excerpts as evidence. Return one JSON object with '
    f'"findings": [{_FINDING}]. Preserve citations, distinctions in reporting scope, meaningful uncertainty '
    "and counterevidence. Prefer directly reported figures. Do not add arithmetic."
)
_FINAL_SYSTEM = """Write the final answer as directly cited Markdown. Keep each substantive paragraph or bullet on one line and end it with [chunk:CHUNK_ID] citations from the supplied findings. Preserve reporting scope, units and material uncertainty. Prefer directly reported figures, and use only supplied checked arithmetic for derived numbers. If reported and derived figures conflict, use the matching direct disclosure and explain any material uncertainty. State only material gaps that remain after considering all the findings, at most two sentences on one line starting with **Unresolved:**. Return Markdown only. The host adds coverage."""


def plan_prompt(question: str, catalog: str) -> tuple[str, str]:
    user = f"Question:\n{question.strip()}\n\nCatalog:\n{catalog}\n\nReturn the plan JSON."
    return PLAN_SYSTEM, user


def investigate_prompt(
    question: str,
    *,
    task_id: str,
    objective: str,
    criteria: tuple[str, ...],
    queries: tuple[str, ...],
    authorized: str,
    passages: list[Chunk],
) -> tuple[str, str]:
    criteria_text = "\n".join(f"- {item}" for item in criteria) or "- Use the applicable part of the question."
    blocks = []
    for chunk in passages:
        blocks.append(
            f"[chunk:{chunk.chunk_id}] {chunk.document_id} | {chunk.ticker} FY{chunk.fiscal_year} | {chunk.section_id} "
            f"{chunk.section_name} {chunk.source_url}\n{chunk.text}"
        )
    evidence = "\n\n".join(blocks) if blocks else "No excerpts were retrieved."
    user = (
        f"Original question for context:\n{question.strip()}\n\n"
        f"Task: {task_id}\n"
        f"Local objective: {objective}\n"
        f"Authorized documents: {authorized}\n"
        "Answer only the portion of the original question relevant to the authorized documents. "
        "Keep all searches within this inventory and investigate only its companies and filings. "
        "Report gaps only for this assignment. Leave cross-partition comparison to aggregation.\n"
        f"Research criteria for context (apply only those relevant to these sources):\n{criteria_text}\n"
        f"Searches run: {', '.join(queries)}\n\n"
        f"Excerpts:\n{evidence}\n\n"
        f'Return {{"findings": [{_FINDING}], "follow_ups": [{{"objective": str, "queries": [str], '
        '"document_ids": [str] or null, "evidence_ids": [str] or null, "adjacent": "before"|"after"|null}], '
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
    authorized: str,
) -> tuple[str, str]:
    rows = []
    for index, finding in enumerate(findings, start=1):
        uncertainty = finding.uncertainty or "none"
        evidence = "\n".join(
            f"[chunk:{chunk.chunk_id}] {chunk.document_id} | {chunk.section_name}\n{excerpt(chunk.text, finding.claim)}"
            for chunk in finding.evidence
        )
        calculation = f"\n   checked calculation: {json.dumps(finding.calculation)}" if finding.calculation else ""
        rows.append(f"{index}. {finding.claim}\n   uncertainty: {uncertainty}{calculation}\n   evidence:\n{evidence}")
    stage = "final answer" if final else "intermediate consolidation"
    instruction = (
        f"Coverage facts:\n{coverage_facts}\n\n"
        "Answer the question from the supplied findings. Compare sources across partitions where supported."
        if final else
        "Address only the portion represented by this batch of findings. Treat the original question as context. "
        "Keep the evidence for each filing represented here. Leave comparisons with other batches to final synthesis. "
        "Do not consider or report missing sources outside this batch."
    )
    user = (
        f"Original question:\n{question.strip()}\n\n"
        f"Stage: {stage}\n"
        f"{instruction}\n"
        f"Authorized documents for these findings: {authorized}\n\n"
        "Findings:\n" + ("\n".join(rows) if rows else "None.")
    )
    return (_FINAL_SYSTEM if final else _AGGREGATE_SYSTEM), user
