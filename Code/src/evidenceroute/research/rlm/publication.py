"""Publish retained research evidence from the invocation ledger."""

from __future__ import annotations

import re
from collections import defaultdict
from collections.abc import Iterable
from dataclasses import dataclass, replace
from typing import Literal

from evidenceroute.research.citations import CITATION_PATTERN
from evidenceroute.research.rlm.coverage import SectionTarget
from evidenceroute.research.rlm.environment import CorpusEnvironment
from evidenceroute.research.rlm.findings import (
    Finding, _PASSAGE_LIMIT, _sentences, evidence_gap_sentence, evidence_passages, grounded_finding, normalized_claim,
    present_supported_text, render_findings, unsupported_amount, unsupported_assertion,
)
from evidenceroute.research.rlm.obligations import ObligationLedger, slot_id
from evidenceroute.research.rlm.planning import ResearchPlan
from evidenceroute.research.rlm.research_coverage import InvocationOutcome
from evidenceroute.research.rlm.synthesis import (
    ABSTENTION, AnswerDisposition, Conclusion, SourceOperand, assessed_disposition, bindings_cover,
    render_conclusion, validate_conclusion,
)
from evidenceroute.research.rlm.tools import EvidenceRef
from evidenceroute.schemas import ResearchResponse

PublicationState = Literal["selected_evidence", "partial_evidence", "insufficient_evidence", "comparison_evidence"]
_MECHANISM_ASSERTION = re.compile(
    r"[.!?;\n]|\b(?:new|newly|novel|first[- ]ever|first time|introduced|omitted|absent|never|undisclosed|no|not)\b",
    re.I,
)


@dataclass(frozen=True)
class PublishedConclusion:
    invocation_id: str
    conclusion: Conclusion
    citations: tuple[EvidenceRef, ...]


@dataclass(frozen=True)
class ResearchPublication:
    answer: str
    answer_citations: tuple[EvidenceRef, ...]
    publication_state: PublicationState
    answer_disposition: AnswerDisposition | None = None
    published_conclusions: tuple[PublishedConclusion, ...] = ()
    response_answer: str = ABSTENTION
    response_citations: tuple[EvidenceRef, ...] = ()


def research_response(question: str, answer: str, citations: Iterable[EvidenceRef],
                      corpus: CorpusEnvironment) -> ResearchResponse:
    """Project acknowledged answer citations to canonical, full chunks."""
    chunks = []
    for source in dict.fromkeys(citations):
        chunk = corpus.get_chunk(source.chunk_id)
        if EvidenceRef.from_chunk(chunk) != source:
            raise ValueError("Answer citation does not match the canonical corpus.")
        chunks.append(chunk)
    return ResearchResponse(question=question, answer=answer, strategy="rlm", citations=chunks,
                            verification_status="not_checked")


def _annotated(text: str, sources: Iterable[EvidenceRef]) -> str:
    text = CITATION_PATTERN.sub("", text).strip()
    tags = " ".join(f"[chunk:{key}]" for key in dict.fromkeys(source.chunk_id for source in sources))
    return f"{text} {tags}" if tags else text


def publish_research_findings(
    invocations: Iterable[InvocationOutcome], *, incomplete: bool, compact_comparative: bool = False,
    prior_findings: Iterable[Finding] = (), generic_plan: ResearchPlan | None = None,
) -> ResearchPublication:
    """Project recorded selections and eligible partial findings without reassessing their claims."""
    nodes = tuple(invocations)
    generic = generic_plan is not None
    known = {finding.finding_id: finding for finding in prior_findings}
    known.update((finding.finding_id, finding) for node in nodes for finding in node.findings)
    if generic:
        known = {fid: finding for fid, finding in known.items() if grounded_finding(finding)}
    children: dict[str, list[InvocationOutcome]] = defaultdict(list)
    for node in nodes:
        if node.invocation.parent_id is not None:
            children[node.invocation.parent_id].append(node)

    selected: dict[str, Finding] = {}
    partial: dict[str, Finding] = {}
    missing_selection = False
    published = []
    conclusion_lines = []
    dispositions = []
    citations: dict[str, EvidenceRef] = {}
    roots = [node for node in nodes if node.invocation.parent_id is None]
    unresolved = any(root.withheld_conclusions or (root.invocation.required_operands and not root.conclusions)
                     for root in roots)
    if generic_plan and generic_plan.intent.required_operands and not roots:
        unresolved = True
    for root in roots:
        delivered = {finding.finding_id: finding
                     for child in children[root.invocation.invocation_id] for finding in child.acknowledged_findings
                     if finding.finding_id in known}
        if root.stop_reason != "finished":
            partial.update((finding.finding_id, finding) for finding in root.findings if finding.finding_id in known)
            partial.update(delivered)
            continue
        delivered.update((fid, known[fid]) for fid in root.acknowledged_prior_finding_ids if fid in known)
        local = set(root.selected_local_finding_ids) & known.keys()
        eligible = {f.finding_id: f for f in root.findings
                    if f.finding_id in local and f.finding_id in root.acknowledged_local_finding_ids}
        eligible.update((fid, delivered[fid]) for fid in root.selected_inherited_finding_ids if fid in delivered)
        for record in root.conclusions:
            try:
                validate_conclusion(record, eligible, root.invocation.required_operands, root.invocation.partitions)
            except ValueError:
                unresolved = True
                continue
            if record.disposition == "insufficient_evidence":
                record = record.model_copy(update={"statement": ABSTENTION, "qualification": None})
            conclusion_lines.append(render_conclusion(record, known))
            dispositions.append(assessed_disposition(record, known))
            sources = tuple(dict.fromkeys(item.source for binding in record.bindings
                                          for item in known[binding.finding_id].evidence))
            published.append(PublishedConclusion(root.invocation.invocation_id, record, sources))
            for source in sources:
                citations.setdefault(source.chunk_id, source)
        selected.update((finding.finding_id, finding) for finding in root.findings if finding.finding_id in local)
        if root.findings and not local:
            missing_selection = True
        # Legacy finishes record their inherited selections only in used_finding_ids.
        for fid in root.used_finding_ids:
            if fid in delivered:
                selected[fid] = delivered[fid]
            else:
                missing_selection = True

    partial_findings = tuple(finding for fid, finding in partial.items() if fid not in selected)
    sections = []
    disposition = None
    if conclusion_lines:
        sections.append("Conclusions selected by finished roots.\n" + "\n".join(conclusion_lines))
        whole_question = len(roots) == 1 and not unresolved
        if generic_plan is not None and whole_question:
            # Evidence sufficiency is the bound conclusion. Unread chunks in an
            # authorized section do not by themselves make that conclusion partial.
            whole_question = (not generic_plan.missing_requirements
                              and set(roots[0].invocation.partitions or ()) == set(generic_plan.resolved_targets))
        disposition = ("insufficient_evidence" if all(d == "insufficient_evidence" for d in dispositions)
                       else "answered" if whole_question
                       and all(d == "answered" for d in dispositions) else "partial")
    if unresolved:
        gap = "Evidence bindings are missing or invalid for a requested conclusion."
        reasons = [issue for root in roots for issue in root.conclusion_rejections]
        if reasons:
            gap += " " + "; ".join(f"{issue.path} {issue.code}" for issue in reasons[:4]) + "."
        if generic_plan and generic_plan.intent.required_operands:
            sources = [f"{o.ticker} FY{o.filing_year} {o.section_id or '(any authorized section)'}"
                       + (f" ({o.period_text})" if o.period_text else "")
                       for o in generic_plan.intent.required_operands]
            gap += " Required together: " + ", ".join(sources) + "."
        sections.append(gap)
        disposition = disposition or "insufficient_evidence"
    if generic_plan is not None and len(roots) > 1:
        sections.append("Relationships requiring evidence from separate roots remain unresolved.")
    if disposition:
        sections.append(f"Question-level assessment (unverified): {disposition}.")
    if compact_comparative:
        sections.append("No filing-wide novelty conclusion is established. Investigator comparisons are available "
                        "in the structured report for separate semantic review.")
    if incomplete:
        sections.append("Research is incomplete for the requested scope.")
    if selected or partial_findings:
        notice = "Semantically unverified investigator findings. Claims apply to the cited passages."
        if disposition is None:
            notice += " Question-level sufficiency remains unassessed."
        sections.append(notice)
    if selected:
        sections.append("Findings selected by finished roots.\n" + render_findings(selected.values()))
    if partial_findings:
        sections.append("Partial findings from unfinished execution.\n" + render_findings(partial_findings))
    if missing_selection:
        sections.append("Some finished-root findings lack a reconstructible selection and remain in the structured records.")
    if not selected and not partial_findings:
        sections.append("Insufficient captured evidence eligible for publication.")
    sections.append("Captured findings and lexical scan results cannot establish absence across the requested scope.")
    for finding in (*selected.values(), *partial_findings):
        for item in finding.evidence:
            citations.setdefault(item.source.chunk_id, item.source)
    state: PublicationState = ("selected_evidence" if selected else
                               "partial_evidence" if partial_findings else "insufficient_evidence")
    public = []
    public_citations: dict[str, EvidenceRef] = {}
    if disposition != "answered":
        public.append(ABSTENTION if disposition == "insufficient_evidence" or not citations
                      else "The reviewed evidence supports only a partial answer.")
    answers = [item for item in published if item.conclusion.disposition != "insufficient_evidence"]
    shared_quotes = tuple(item.quote for published_item in answers for binding in published_item.conclusion.bindings
                          for item in known[binding.finding_id].evidence)
    for item in answers:
        record = item.conclusion
        notes = [note for binding in record.bindings
                 for note in (known[binding.finding_id].uncertainty, known[binding.finding_id].conflict,
                              record.qualification) if note]
        statement, notes = present_supported_text(record.statement, notes, shared_quotes)
        public.append(_annotated(" ".join((statement, *notes)), item.citations))
        public_citations.update((source.chunk_id, source) for source in item.citations)
    if not answers:
        # An abstention can report individually sourced observations. Its
        # free-form assessment cannot bypass the cross-source operand checks.
        for finding in (*selected.values(), *partial_findings):
            evidence = tuple(item.source for item in finding.evidence)
            text = " ".join(filter(None, (finding.claim, finding.uncertainty, finding.conflict)))
            public.append(_annotated(text, evidence))
            public_citations.update((source.chunk_id, source) for source in evidence)
    return ResearchPublication("\n\n".join(sections), tuple(citations.values()), state, disposition, tuple(published),
                               "\n\n".join(public), tuple(public_citations.values()))


def _information_gap(row) -> str:
    slot = row.slot
    item = slot.requirement
    label = ("reason for " if item.kind == "explanation" else "difference in " if item.kind == "difference" else "") + item.subject
    if item.related:
        label += f" involving {item.related}"
    if item.periods:
        label += " (" + " and ".join(item.periods) + ")"
    if slot.source:
        label += f" for {slot.source.ticker} FY{slot.source.filing_year}"
        if slot.source.section_id:
            label += f" in {slot.source.section_id}"
    elif slot.company:
        label += f" for {slot.company}"
    if row.gap == "scope_not_admitted":
        label += " (scope budget left its eligible locations unassigned)"
    return label



def publish_coordinated(record, findings: Iterable[Finding], plan: ResearchPlan, *,
                       required: tuple[SourceOperand, ...] = ()) -> ResearchPublication:
    """Publish actual synthesis selections across all collected trees."""
    findings = tuple(findings)
    if any(_historical_relationship(row.slot) for row in record.information or ()):
        return _publish_relationships(record, findings, plan)
    allowed = set(record.acknowledged)
    known = {item.finding_id: item for item in findings if item.finding_id in allowed}
    cited: dict[str, EvidenceRef] = {}
    conclusions = []
    public = []
    dispositions = []
    locations = {}
    paragraphs: list[tuple[str, set[EvidenceRef]]] = []
    all_quotes = evidence_passages(item for conclusion in record.conclusions
                                   if conclusion.disposition != "insufficient_evidence"
                                   for binding in conclusion.bindings
                                   for item in known[binding.finding_id].evidence)
    for conclusion in record.conclusions:
        sources = tuple(dict.fromkeys(item.source for binding in conclusion.bindings
                                      for item in known[binding.finding_id].evidence))
        disposition = assessed_disposition(conclusion, known)
        dispositions.append(disposition)
        conclusions.append(PublishedConclusion("corpus_synthesis", conclusion, sources))
        if disposition == "insufficient_evidence":
            continue
        notes = [note for binding in conclusion.bindings
                 for note in (known[binding.finding_id].uncertainty, known[binding.finding_id].conflict) if note]
        if conclusion.qualification:
            notes.append(conclusion.qualification)
        statement, notes = present_supported_text(conclusion.statement, notes, all_quotes)
        sentences = []
        for text in (statement, *notes):
            for sentence in _sentences(text):
                key = normalized_claim(sentence)
                if evidence_gap_sentence(sentence) and (_PASSAGE_LIMIT.search(sentence)
                                                       or text in notes and record.information):
                    continue
                previous = locations.get(key)
                if previous is None:
                    locations[key] = len(paragraphs)
                    sentences.append(sentence)
                elif previous < len(paragraphs):
                    paragraphs[previous][1].update(sources)
        if sentences:
            paragraphs.append((" ".join(sentences), set(sources)))
        if sentences or any(locations.get(normalized_claim(sentence)) is not None for sentence in _sentences(statement)):
            cited.update((source.chunk_id, source) for source in sources)
    public.extend(_annotated(text, (source for source in cited.values() if source in sources))
                  for text, sources in paragraphs)
    if record.comparisons:
        from evidenceroute.research.rlm.comparison import render_comparisons

        for comparison in record.comparisons:
            sources = tuple(dict.fromkeys(item.source for fid in comparison.finding_ids for item in known[fid].evidence))
            public.append(_annotated(render_comparisons((comparison,), public=True), sources))
            cited.update((source.chunk_id, source) for source in sources)
        represented = {comparison.ticker for comparison in record.comparisons}
        missing = [ticker for ticker in plan.requested_companies if ticker not in represented]
        if missing:
            public.append("The available evidence leaves the comparison unresolved for " + ", ".join(missing) + ".")
    required_missing = plan.missing_requirements
    if record.information_version >= 4 and "section_ids" in plan.intent.inferred_fields:
        resolved_documents = {pair.document_id for pair in plan.resolved_targets}
        required_missing = tuple(item for item in required_missing if item.reason != "missing_section"
                                 or not resolved_documents.intersection(item.document_ids))
    disposition = None
    gaps = []
    if plan.intent.objective == "year_over_year" and record.information_version >= 3:
        from evidenceroute.research.rlm.comparison import RESOLVED_RELATIONSHIPS
        from evidenceroute.research.rlm.obligations import slot_id

        by_id = {item.requirement_id: item for item in record.relationships}
        for row in record.information or ():
            slot = row.slot
            if not slot.company or record.information_version >= 4 and slot.dependency_of:
                if record.information_version >= 4 and row.gap and (not slot.dependency_of or row.gap == "scope_not_admitted"):
                    gaps.append(_information_gap(row))
                continue
            result = by_id.get(slot_id(slot))
            if result is None or result.status == "unresolved":
                gaps.append(f"{slot.company} ({slot.requirement.subject})")
                continue
            sources = tuple(dict.fromkeys(
                [part.source for fid in result.finding_ids for item in findings
                 if item.finding_id == fid for part in item.evidence]
                + [entry.source for entry in result.reviewed if entry.source is not None]
            ))
            label = result.status.replace("_", " ").capitalize()
            statement = ("The scoped semantic review found no qualifying evidence."
                         if result.status == "no_qualifying_evidence" else result.statement)
            public.append(_annotated(f"{result.company} — {label}. {statement}", sources))
            cited.update((source.chunk_id, source) for source in sources)
            if result.status not in RESOLVED_RELATIONSHIPS:
                gaps.append(f"{slot.company} ({slot.requirement.subject})")
        unresolved_companies = {row.slot.company for row in record.information or () if row.slot.company and row.gap}
        rendered = set()
        for finding in findings:
            source = finding.evidence[0].source
            key = (source.ticker, source.fiscal_year, normalized_claim(finding.claim))
            if (source.ticker not in unresolved_companies or key in rendered or not grounded_finding(finding)
                    or all(part.source.chunk_id in cited for part in finding.evidence)):
                continue
            if record.information_version >= 4 and not any(
                assessment.entailment == "supports" for assessment in finding.requirement_assessments
            ):
                continue
            if record.information_version >= 5:
                open_slots = [row.slot for row in record.information or ()
                              if row.gap and row.slot.company == source.ticker]
                if open_slots and not any(slot.support(finding) for slot in open_slots):
                    continue
            sources = tuple(part.source for part in finding.evidence)
            caveat = " ".join(note for note in (finding.uncertainty, finding.conflict) if note)
            public.append(_annotated(f"{source.ticker} FY{source.fiscal_year} observation. {finding.claim} {caveat}", sources))
            cited.update((part.chunk_id, part) for part in sources)
            rendered.add(key)
        if record.information_version >= 4:
            gaps.extend(f"{item.company} FY{item.fiscal_year} ({item.reason.replace('_', ' ')})" for item in required_missing)
        missing = bool(gaps or required_missing or any(row.gap for row in record.information or ()))
        disposition = ("answered" if public and not missing else "partial" if public else "insufficient_evidence")
        if gaps:
            if not public:
                public.append(ABSTENTION)
            public.append(("Still unresolved. " if record.information_version >= 4 else "Unresolved relationships. ")
                          + ", ".join(dict.fromkeys(gaps)) + ".")
    elif plan.intent.objective != "year_over_year":
        useful = bool(public)
        slots = tuple(row.slot for row in record.information or ())
        ledger = ObligationLedger((), findings=known, synthesis_acknowledged=allowed,
                                  selected=set(record.selected), information=slots)
        information = ledger.information_progress(record.conclusions)
        unadmitted = {row.slot for row in record.information or () if row.gap == "scope_not_admitted"}
        missing_information = [_information_gap(replace(row, gap="scope_not_admitted") if row.slot in unadmitted else row)
                               for row in information if row.gap]
        missing_sources = [f"{operand.ticker} FY{operand.filing_year}"
                           + (f", {operand.section_id.replace('item_', 'item ').title()}" if operand.section_id else "")
                           + (f" ({operand.period_text})" if operand.period_text else "")
                           for operand in required if not bindings_cover(record.conclusions, (operand,))]
        missing_sources.extend(f"{item.company} FY{item.fiscal_year}" for item in required_missing)
        sources_complete = bindings_cover(record.conclusions, required) and not required_missing
        if useful and sources_complete and not missing_information and (slots or required or "answered" in dispositions):
            disposition = "answered"
        elif useful:
            disposition = "partial"
        else:
            disposition = "insufficient_evidence"
        gaps = list(dict.fromkeys((*missing_information, *missing_sources)))
        if useful and gaps:
            public.append("Still unresolved—" + "; ".join(gaps) + ".")
        elif useful and disposition == "partial":
            public.append("The available evidence leaves part of the question unresolved.")
    fallback = False
    if not public and (record.stop_reason not in {"finished", "no_evidence"} or record.issues and not record.conclusions):
        # A failed synthesis cannot authorize a paraphrase or imply that a
        # source answers the question. Preserve original, acknowledged excerpts.
        scope = set(plan.resolved_targets)
        local = tuple(row.slot for row in record.information or ()
                      if record.information_version >= 6 and row.slot.requirement.effective_scope == "source_local")
        by_source = {}
        for finding in findings:
            supported = finding.finding_id in allowed and any(slot.support(finding) for slot in local)
            for source in dict.fromkeys(item.source for item in finding.evidence):
                pair = SectionTarget(source.document_id, source.section_id)
                if pair in scope:
                    old = by_source.get(pair)
                    if old is None or supported and not old[2]:
                        parts = tuple(item for item in finding.evidence if item.source == source)
                        text = " ".join(evidence_passages(parts)) if supported else parts[0].quote
                        by_source[pair] = (source, text, supported)
        if by_source:
            excerpts = list(by_source.values())[:8]
            lines = [_annotated(text, (source,)) for source, text, _ in excerpts]
            cited.update((source.chunk_id, source) for source, _, _ in excerpts)
            block = "Relevant filing excerpts.\n" + "\n\n".join(lines)
            public.extend((ABSTENTION, block))
            fallback = True
            if any(supported for _, _, supported in excerpts):
                disposition = "partial"
    if disposition == "insufficient_evidence" and gaps:
        if not public:
            public.append(ABSTENTION)
        public.append("Still unresolved—" + "; ".join(gaps) + ".")
    elif fallback and gaps:
        public.append("Still unresolved—" + "; ".join(gaps) + ".")
    state: PublicationState = (
        "partial_evidence" if fallback else "selected_evidence" if cited
        else "comparison_evidence" if record.relationships and disposition == "answered"
        else "insufficient_evidence"
    )
    answer = "\n\n".join(public) or ABSTENTION
    return ResearchPublication(answer, tuple(cited.values()), state, disposition,
                               tuple(conclusions), answer, tuple(cited.values()))


def _historical_relationship(slot) -> bool:
    return slot.requires_relationship or (
        slot.requirement.effective_scope == "cross_source" and slot.requirement.relation == "novelty")


def _publish_relationships(record, findings: tuple[Finding, ...], plan: ResearchPlan) -> ResearchPublication:
    """Render historical conclusions from relationship outcomes and attributed filing excerpts."""
    from evidenceroute.research.rlm.comparison import RESOLVED_RELATIONSHIPS
    from evidenceroute.research.rlm.spans import ends_sentence, starts_continuation

    known = {finding.finding_id: finding for finding in findings}
    acknowledged = set(record.acknowledged)
    slots = {slot_id(row.slot): row.slot for row in record.information}
    paragraphs = []
    cited = {}
    shown = set()

    def complete_excerpts(parts):
        def span_key(part):
            return int(part.span_id.split(":")[0]) if part.span_id else -1

        text, previous = "", None
        for part in sorted(parts, key=span_key):
            adjacent = (previous and previous.span_id and part.span_id
                        and 0 <= span_key(part) - int(previous.span_id.split(":")[1]) <= 8)
            if text and adjacent and starts_continuation(part.quote):
                text += " " + part.quote
            else:
                text = "" if starts_continuation(part.quote) else part.quote
            previous = part
            if text and ends_sentence(text):
                yield text
                text = ""

    def evidence_lines(selected):
        lines = []
        for finding in selected:
            sources = tuple(dict.fromkeys(part.source for part in finding.evidence))
            for source in sources:
                parts = tuple(part for part in finding.evidence if part.source == source)
                for excerpt in complete_excerpts(parts):
                    key = (source.document_id, normalized_claim(excerpt))
                    if key not in shown:
                        shown.add(key)
                        company = f"{finding.company_name} ({source.ticker})" if finding.company_name else source.ticker
                        lines.append(_annotated(f"{company} FY{source.fiscal_year} filing. {excerpt}", (source,)))
                    cited[source.chunk_id] = source
        return lines

    labels = {
        "relationship_established": "The cited sources support a relationship",
        "existing_or_unchanged": "The same mechanism appears in the cited sources",
        "supported_change": "The cited sources support a change in the mechanism",
        "expanded_description": "The cited descriptions give different levels of detail about the same mechanism",
        "changed_qualifier": "The cited disclosures describe the same mechanism with different qualifications",
        "different_mechanisms": "The cited filings describe different mechanisms",
        "confirmed_novelty": "The reviewed filings support a newly disclosed mechanism",
        "possible_change": "The cited evidence supports a possible change",
        "no_qualifying_evidence": "The complete scoped review found no qualifying evidence",
        "conflicting": "The cited sources contain conflicting evidence",
    }
    settled = set()
    for outcome in record.relationships:
        slot = slots.get(outcome.requirement_id)
        if (slot is None or not _historical_relationship(slot) or outcome.status not in labels
                or any(fid not in acknowledged or fid not in known for fid in outcome.finding_ids)):
            continue
        selected = sorted((known[fid] for fid in outcome.finding_ids),
                          key=lambda finding: (finding.evidence[0].source.ticker, finding.evidence[0].source.fiscal_year))
        title = (f"{selected[0].company_name} ({outcome.company}) — " if selected else f"{outcome.company} — ") if outcome.company else ""
        sources = tuple(dict.fromkeys([part.source for finding in selected for part in finding.evidence]
                                      + [entry.source for entry in outcome.reviewed if entry.source is not None]))
        cited.update((source.chunk_id, source) for source in sources)
        mechanism = outcome.mechanism
        quotes = evidence_passages(part for finding in selected for part in finding.evidence)
        if (not mechanism or len(mechanism.split()) > 12 or _MECHANISM_ASSERTION.search(mechanism)
                or unsupported_amount(mechanism, quotes, include_counts=True)
                or unsupported_assertion(mechanism, quotes, (source.fiscal_year for source in sources))):
            mechanism = slot.requirement.subject
        text = f"{title}{mechanism}. {labels[outcome.status]}."
        if outcome.status == "existing_or_unchanged" and slot.requirement.relation == "novelty":
            text += " The earlier disclosure establishes that this mechanism was already reported."
        paragraphs.append(_annotated(text, sources))
        paragraphs.extend(evidence_lines(selected))
        if outcome.status in RESOLVED_RELATIONSHIPS and outcome.status != "conflicting":
            settled.add(outcome.requirement_id)

    observation_slots = tuple(slot for slot in slots.values() if slot.requirement.effective_scope == "source_local")
    for slot in observation_slots:
        relevant = next((finding for finding in findings if slot.support(finding) and
                         any((part.source.document_id, normalized_claim(part.quote)) not in shown for part in finding.evidence)), None)
        if relevant:
            paragraphs.extend(evidence_lines((relevant,)))

    # A mixed request may also contain separately grounded measurements or descriptions.
    # Use only the original evidence authorized by their individual assessments.
    for conclusion in record.conclusions:
        approved = [item for item in conclusion.requirement_assessments
                    if (slot := slots.get(item.requirement_id)) is not None
                    and not _historical_relationship(slot) and item.entailment == "supports"
                    and set(item.finding_ids) <= acknowledged]
        for assessment in approved:
            paragraphs.extend(evidence_lines(known[fid] for fid in assessment.finding_ids))
        if conclusion.difference and any(
            slots[item.requirement_id].requirement.effective_scope == "derived" for item in approved
        ):
            from evidenceroute.research.rlm.synthesis import difference_statement

            sources = tuple(dict.fromkeys(part.source for fid in (
                conclusion.difference.left.finding_id, conclusion.difference.right.finding_id,
            ) for part in known[fid].evidence))
            paragraphs.append(_annotated(difference_statement(conclusion.difference, known), sources))

    by_criterion = {item.requirement_id: item for item in record.relationships}
    for aggregate in record.aggregates:
        slot = slots[aggregate.criterion_id]
        if aggregate.members != slot.dependencies or aggregate.outcome == "unresolved":
            continue
        members = [by_criterion[ident] for ident in aggregate.members]
        sources = tuple(dict.fromkeys(
            part.source for item in members for fid in item.finding_ids for part in known[fid].evidence
        ))
        label = ("The assessed companies disclosed a shared mechanism" if aggregate.outcome == "shared_mechanism"
                 else "The assessed companies disclosed different mechanisms")
        paragraphs.insert(0, _annotated(f"{slot.requirement.subject}. {label} across {len(members)} companies.", sources))
        cited.update((source.chunk_id, source) for source in sources)

    gaps = [_information_gap(row) for row in record.information
            if not row.slot.dependency_of and (row.gap or _historical_relationship(row.slot) and slot_id(row.slot) not in settled)]
    gaps.extend(f"{item.company} FY{item.fiscal_year} ({item.reason.replace('_', ' ')})"
                for item in plan.missing_requirements)
    disposition = ("answered" if paragraphs and not gaps else "partial" if paragraphs else "insufficient_evidence")
    if not paragraphs:
        paragraphs.append(ABSTENTION)
    if gaps:
        paragraphs.append("Still unresolved. " + ", ".join(dict.fromkeys(gaps)) + ".")
    answer = "\n\n".join(paragraphs)
    return ResearchPublication(answer, tuple(cited.values()),
                               "comparison_evidence" if settled else "partial_evidence" if cited else "insufficient_evidence",
                               disposition, (), answer, tuple(cited.values()))
