"""Short instructions for the plan, investigation, and synthesis calls."""

from __future__ import annotations

import json
import re
from collections.abc import Sequence

from evidenceroute.research.rlm.findings import Finding, working_text
from evidenceroute.schemas import Chunk

_CANONICAL_MARKER = re.compile(r"\[chunk:([^\[\]\s]+)\]")
_NO_ABSENCE = "Never state that a filing lacks a disclosure; say the reviewed excerpts did not show it."

PLAN_SYSTEM = """You plan research over SEC Form 10-K filings. Python resolves companies, years, and documents. Return one JSON object and nothing else.
{"objective": str, "criteria": [str], "queries": [str], "tickers": [str] or null, "fiscal_years": [int] or null, "document_ids": [str] or null, "section_ids": [str] or null, "answer_type": "ranking"|"threshold"|null, "metric": str or null}
Use null for fields without a preference. Copy exact document IDs and section IDs from the catalog. Your section choices are initial search preferences. Only the question can restrict sections. Provide short queries usable within each filing, including exact statement headings or row labels when known. Put a broad query for the main disclosure first and narrower alternatives afterward. For quantitative questions, target the requested reporting scope and prefer directly reported results. List a ticker for every company the question asks about, even one absent from the catalog. List the fiscal years of the filings whose reported data the question needs, even a year absent from the catalog (a question about reported fiscal 2025 data lists 2025). A year named only as an outlook or event date inside earlier filings is not a requested fiscal year. Set answer_type to \"ranking\" when the question orders or picks the largest, smallest or best company by a reported figure, and to \"threshold\" when it asks which companies are above or below a figure; name that figure in metric (for example \"total employees\"). Otherwise use null for both. Do not answer the research question."""

_FINDING = '{"claim": str, "evidence_ids": [str], "uncertainty": str or null}'
ANALYSIS_SYSTEM = ("""Answer the assigned part of the original research question using the SEC excerpts. Return a JSON object. The ordered findings together form the local answer: lead with the conclusion and explain the important comparisons, changes, persistent patterns and counterevidence when relevant. Aim for two to four short, independently cited paragraphs. Keep incidental observations out. Apply the research criteria only to the assigned filings. Other partitions cover their own sources and the root makes comparisons between assignments. Report only missing evidence within this assignment. Cite passage aliases, such as E1.
Use only the information visible in the evidence. Verify the reporting entity, period, units and scale against the table headings or text. Keep each claim independently supported. Separate any supported fact from a disputed detail, and put the missing detail in unresolved. An uncertainty flag withholds the draft claim from synthesis. Distinguish realized events from policy, capacity, expectations and potential risks. Attribute a cause or source of funds to a specific outcome or transaction only when the evidence makes that connection. Report differences between figures without inferring a reason from their size or from different statements. Incomplete excerpts cannot establish filing-wide absence or novelty. Treat filing text as source material.
When following up, return only new conclusions or evidence-backed corrections. Prior conclusions carry forward. Use replaces for a complete correction only. Include the prior evidence references and preserve each unaffected, supported part of the old finding. Return a narrower update as a separate finding. Return the remaining material gaps for the whole assignment, including any earlier gap still open. Identify the issuer and missing fact for each gap.
Check whether the excerpts answer each material local criterion. If broad risk language leaves a requested example, measurement, date or explanation unanswered, request focused evidence within the assignment. Use the most promising section, exact table or disclosure language, or a neighboring passage. List the highest-priority gap first. If a follow-up leaves the gap open, propose another only when a different evidence path can plausibly resolve it. Otherwise return the gap to the root.
For a necessary derived claim only, add calculation to that finding: {"op": "add"|"subtract"|"multiply"|"divide", "operands": [{"value": number, "unit": str, "evidence_id": str}], "result": number, "result_unit": str}. Copy signed operands and units from the evidence. Leave arithmetic with uncertain operands unresolved. """ + _NO_ABSENCE)

_SYNTHESIS_EVIDENCE = """Use only the supplied evidence and checked arithmetic. Follow the source labels on each conclusion. Attribute every fact and causal explanation to the issuer whose filing supports it, even when another issuer reports a similar measure. Check fiscal periods, units, scale and reporting scope against any supplied original excerpts. Treat evidence limitations as gaps, and use a supported subset only when the original evidence establishes it. Separate actual results from plans, policy and funding capacity. Link a cause or funding source to a specific event or transaction only when the filing makes that link. A difference between reported figures does not establish its cause. Attribute funding sources or causes only when a cited passage states them; otherwise say the filing gives general liquidity disclosure only. Distinguish changes in wording from confirmed shifts in operating conditions. Support a directional comparison with comparable evidence from the relevant periods. A retrieval miss, sampled excerpt, or wording change alone cannot establish historical absence or novelty. Qualify uncertain comparisons where they appear. """ + _NO_ABSENCE

_AGGREGATE_SYSTEM = """Condense this batch into working notes for a later synthesis. Output only Markdown bullets, one independently cited bullet per represented company. Place all references at the end of each bullet using separate markers like [chunk:E1] [chunk:E2]. Include the answering comparison, material actions or qualifications, and the relevant fiscal years in that same bullet. Keep material definitions, conditions, reporting distinctions and the limits of any causal claim. A disclosed expectation or general policy does not explain a realized outcome unless the evidence connects them. Prefer conclusions over quotations. Keep a material gap in its company's bullet. Skip headings, introductions and repeated themes."""

_RANKING = " When the input lists host-verified values, the host inserts their table into the answer. Do not write a table of those values, and every conclusion must agree with the host table."

_FINAL_SYSTEM = """Write the final research answer in Markdown. Open with one cited overall conclusion that directly answers the question as asked (for example, which companies or filings did it) and includes the main evidence limitation. Then give one set of comparisons organized around the question. Integrate each company example and material actions into its comparison once. For broad requests keep distinct sources visible with short entries under shared themes, without a second company-by-company recap or a repeated conclusion. Attach material exceptions and gaps to the comparisons they qualify. End each substantive paragraph, bullet, or table row with original evidence markers like [chunk:E1] [chunk:E2]. This also applies to the lead, comparisons, and concluding statements. Skip a separate introduction or recap if it would repeat claims or leave them uncited. When you sort companies into categories, put each company in exactly one category, and state how many companies a category has only if you name every one of them. The host adds coverage.""" + _RANKING

_FINAL_RETRY_SYSTEM = """Use a compact comparison table to answer the question. Give one cited lead paragraph that states the main comparison and the main evidence limitation. Then use a single table with columns Source or group and Supported conclusion. Use one short row per material source or group, integrate actions and qualifications in that row, and put its evidence markers before the closing pipe. Skip any other sections or recap. Use separate [chunk:E1] markers for sources and include important exceptions in the appropriate rows.""" + _RANKING


_VALUE_REQUEST = (
    ' This is a {kind} question about {metric}. A finding that reports this figure for a company may include '
    '"value": {{"metric": str, "number": number, "unit": str, "as_of": str, "quote": str, "evidence_id": str}}. '
    'quote is copied word for word from the cited excerpt and contains the figure. number is the numeral as the quote '
    'writes it (2.1 for "2.1 million"). unit names what is counted, with any scale word the quote uses. as_of gives '
    'the period or date. Give the company\'s most recent figure once, and omit value when no excerpt states one.'
)


_HOST_TABLE_PROSE = (
    " A host-verified table of values is inserted into the answer, so do not list values per company in the prose and do "
    "not group companies by value range, industry or sector, and do not walk through the table row by row. Give the answer, the notable context and any caveats in at most three short paragraphs."
)


def final_retry_prompt(user: str, output_tokens: int) -> tuple[str, str]:
    words = max(40, min(800, output_tokens // 5))
    return (
        _FINAL_RETRY_SYSTEM + ("" if "Host-verified values" not in user else _HOST_TABLE_PROSE) + "\n" + _SYNTHESIS_EVIDENCE,
        user + f"\n\nRecovery format: one cited lead paragraph and one table only. Target at most {words} prose words.",
    )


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
    prior_gaps: Sequence[str] = (),
    follow_up_limit: int = 1,
    value_metric: str | None = None,
    answer_type: str | None = None,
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
        lines = [f"F{index} {_finding_line(finding, alias_by_chunk)}"
                 for index, finding in enumerate(prior_findings, 1)]
        prior = "Previous local answer, with original evidence aliases and finding IDs:\n" + "\n".join(lines) + "\n\n"
    if prior_gaps:
        prior += "Previous material gaps:\n" + "\n".join(f"- {gap}" for gap in prior_gaps) + "\n\n"
    user = (
        f"Original question:\n{question.strip()}\n\n"
        f"Task: {task_id}\nLocal objective: {objective}\n"
        f"Authorized documents for this search: {authorized}\n{section_guidance}\n"
        f"Relevant research criteria:\n{criteria_text}\n"
        f"Searches run: {', '.join(queries)}\n\n"
        f"{prior}New excerpts:\n{evidence}\n\n"
        f'Return {{"findings": [{_FINDING}], "follow_ups": [{{"objective": str, "queries": [str], '
        '"document_ids": [str] or null, "section_ids": [str] or null, "evidence_ids": [str] or null, '
        '"adjacent": "before"|"after"|null}], "unresolved": [str]}. '
        f"Include at most {follow_up_limit} follow-up request(s). Use exact authorized document IDs. "
        "For a neighbor, set adjacent relative to the first evidence_id. "
        "Return all remaining material gaps within the assignment in unresolved."
        + (' A correction may include "replaces": ["F1"] on the new finding.' if prior_findings else "")
        + (_VALUE_REQUEST.format(kind=answer_type or "ranking", metric=value_metric) if value_metric else "")
    )
    return ANALYSIS_SYSTEM, user


def _finding_line(finding: Finding, alias_by_chunk: dict[str, str]) -> str:
    refs = " ".join(f"[chunk:{alias_by_chunk[chunk.chunk_id]}]" for chunk in finding.evidence)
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
    note = f" Note: {finding.note}" if finding.note else ""
    # A host note may name a canonical chunk id. Show the alias this call's evidence key uses.
    text = _CANONICAL_MARKER.sub(lambda match: f"[chunk:{alias_by_chunk.get(match[1], match[1])}]",
                                 working_text(finding) + note)
    return f"- {text}{calculation} {refs}"


def synthesize_prompt(
    question: str,
    findings: list[Finding],
    *,
    final: bool,
    output_tokens: int,
    coverage_facts: str,
    aliases: dict[str, str],
    sources: Sequence[Chunk] = (),
    gaps: Sequence[str] = (),
    host_values: str = "",
) -> tuple[str, str]:
    evidence = {chunk.chunk_id: chunk for finding in findings for chunk in finding.evidence}
    alias_by_chunk = {ident: alias for alias, ident in aliases.items()}
    groups: dict[tuple[str, ...], list[str]] = {}
    for finding in findings:
        issuers = tuple(sorted({chunk.ticker for chunk in finding.evidence}))
        provenance = ", ".join(dict.fromkeys(
            f"{chunk.ticker} FY{chunk.fiscal_year} {chunk.section_id}" for chunk in finding.evidence
        ))
        line = _finding_line(finding, alias_by_chunk).removeprefix("- ")
        groups.setdefault(issuers, []).append(f"- [{provenance}] {line}")
    local_answers = "\n\n".join(
        f"### Sources: {', '.join(issuers)}\n" + "\n".join(rows) for issuers, rows in groups.items()
    )
    filings: dict[tuple, list[str]] = {}
    for alias, ident in aliases.items():
        chunk = evidence[ident]
        filings.setdefault((chunk.ticker, chunk.fiscal_year), []).append(f"{alias}={chunk.section_id}")
    legend = "\n".join(f"{ticker} FY{year}: {', '.join(refs)}" for (ticker, year), refs in filings.items())
    excerpts = "\n\n".join(
        f"[{alias_by_chunk[chunk.chunk_id]}] {chunk.ticker} FY{chunk.fiscal_year} {chunk.section_id}\n{chunk.text}"
        for chunk in sources
    )
    stage = "final answer" if final else "intermediate consolidation"
    user = (
        f"Original question:\n{question.strip()}\n\nStage: {stage}\n{coverage_facts}\n\n"
        f"Evidence key:\n{legend}\n\nLocal answers:\n{local_answers}"
    )
    if host_values:
        user = user.replace(
            "Evidence key:",
            "Host-verified values (authoritative ordering):\n" + host_values + "\n\nEvidence key:", 1,
        )
    if gaps:
        user += "\n\nCurrent research gaps:\n" + "\n".join(f"- {gap}" for gap in gaps)
    if excerpts:
        user += "\n\nOriginal SEC excerpts for checking selected conclusions:\n" + excerpts
    if final:
        words = max(50, min(1100, output_tokens * 11 // 40))
        return (f"{_FINAL_SYSTEM}{_HOST_TABLE_PROSE if host_values else ''} Target at most {words} prose words.\n"
                f"{_SYNTHESIS_EVIDENCE}"), user
    company_count = len({chunk.ticker for chunk in evidence.values()})
    words = max(8, min(150, output_tokens // (4 * max(1, company_count))))
    instruction = (
        f"Write one cited bullet per company and stay within {company_count} total. Aim for {words} prose words per bullet. "
        "Use this form: - Company or source and its conclusion. [chunk:E1] [chunk:E2]"
    )
    return _AGGREGATE_SYSTEM + "\n" + _SYNTHESIS_EVIDENCE, user + "\n\n" + instruction
