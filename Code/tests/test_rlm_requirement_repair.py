"""Requirement semantics, passage delivery, and publication repairs.

These tests use compact fixtures. A scripted provider may only claim text that
arrived in its packet. Historical chunk identifiers are not part of the contract.
"""

import csv
import json
from dataclasses import replace

import pytest

from evidenceroute.ingestion.processor import chunk_sections, write_parquet
from evidenceroute.schemas import Filing, Section
from evidenceroute.research.rlm import CorpusEnvironment
from evidenceroute.research.rlm.budget import SharedBudget, SharedLimits
from evidenceroute.research.rlm.controller import RootLimits
from evidenceroute.research.rlm.corpus_research import CorpusLimits, execute_corpus_research
from evidenceroute.research.rlm.coverage import SectionTarget
from evidenceroute.research.rlm.discovery import DiscoverySpec
from evidenceroute.research.rlm.findings import Finding, FindingEvidence, RequirementAssessment
from evidenceroute.research.rlm.tools import EvidenceRef
from evidenceroute.research.rlm.obligations import InformationSlot, Obligation, compile_information, slot_id
from evidenceroute.research.rlm.planning import (
    CompanyPartition, InformationRequirement, ResearchIntent, ResearchPlan, normalize_information_requirements,
)
from evidenceroute.research.rlm.recursive import RecursiveResearch
from evidenceroute.research.rlm.spans import passage_spans
from evidenceroute.research.rlm.synthesis import SourceOperand


FY2023_LEVEL = (
    "Gaming net revenue of $6.2 billion in 2023 decreased by 9%, compared to net revenue of $6.8 billion in 2022."
)
FY2023_REASON = "The decrease in net revenue was primarily due to lower semi-custom product revenue."
FY2024_LEVEL = "Gaming net revenue of $2.6 billion decreased by 58% compared to $6.2 billion in 2023."
FY2024_REASON = "The decrease in net revenue was primarily due to lower semi-custom product revenue."
DISTRACTOR = (
    "Data Center net revenue of $12.6 billion increased. Client net revenue of $4.7 billion increased. "
    "Gross margin increased, partly due to lower Gaming revenue. "
    "Embedded net revenue of $3.6 billion decreased by 33%."
)


def _intent(question, requirements, *, years=(2023, 2024), sections=("item_7", "item_1"), inferred=("section_ids",)):
    return ResearchIntent(
        company_selection="explicit", companies=("AMD",), fiscal_years=years, section_ids=sections,
        objective="year_over_year", topic="Gaming segment revenue", comprehensive=False,
        inferred_fields=inferred, scope_notes="Item 1 and Item 7 are alternative locations." if inferred else None,
        question=question, information_requirements=tuple(requirements),
    )


def test_dropped_each_report_explanation_normalizes_to_five_components():
    question = "How did AMD's Gaming segment revenue change from 2023 to 2024, and what reason did AMD give in each annual report?"
    raw = (
        {"kind": "change", "subject": "Gaming segment revenue", "periods": ["2023", "2024"], "scope": "derived"},
        {"kind": "explanation", "subject": "Gaming segment revenue change", "periods": ["2024"], "scope": "source_local"},
    )
    normalized = normalize_information_requirements(
        question, raw, fiscal_years=(2023, 2024), section_ids=("item_7", "item_1"),
        sections_explicit=False, years_explicit=True,
    )
    explanations = [item for item in normalized if item.kind == "explanation"]
    assert {item.periods for item in explanations} == {("2023",), ("2024",)}
    assert all(item.scope == "source_local" and item.section_id is None for item in explanations)
    obligations = (
        Obligation(SourceOperand(ticker="AMD", filing_year=2023, section_id=None),
                   (SectionTarget("fy2023", "item_7"), SectionTarget("fy2023", "item_1"))),
        Obligation(SourceOperand(ticker="AMD", filing_year=2024, section_id=None),
                   (SectionTarget("fy2024", "item_7"), SectionTarget("fy2024", "item_1"))),
    )
    plan = ResearchPlan(_intent(question, normalized), ("AMD",), (), ())
    slots = compile_information(plan, obligations)
    parents = [slot for slot in slots if not slot.dependency_of]
    assert [slot.requirement.kind for slot in parents] == ["change", "explanation", "explanation"]
    assert {slot.requirement.periods for slot in parents if slot.requirement.kind == "explanation"} == {("2023",), ("2024",)}
    assert all(slot.requirement.section_id is None for slot in slots)
    assert len(slots) == 5
    assert sum(slot.requirement.kind == "value" and bool(slot.dependency_of) for slot in slots) == 2


def test_single_report_restriction_is_not_copied_to_other_years():
    question = "What reason did Northwind give for the fee increase in its 2024 annual report?"
    raw = (InformationRequirement(kind="explanation", subject="fee increase", periods=("2024",), scope="source_local"),)
    normalized = normalize_information_requirements(
        question, raw, fiscal_years=(2023, 2024), section_ids=("item_7",), sections_explicit=True, years_explicit=True,
    )
    assert len(normalized) == 1
    assert normalized[0].periods == ("2024",)


def test_each_company_and_each_section_stay_specific():
    companies = normalize_information_requirements(
        "What admission price did each company report?",
        (InformationRequirement(kind="value", subject="admission price", scope="source_local"),),
        fiscal_years=(2024,), section_ids=("item_7",), sections_explicit=True,
    )
    assert companies[0].instantiation == "each_company"
    sections = normalize_information_requirements(
        "What risk did Northwind describe in each section?",
        (InformationRequirement(kind="description", subject="risk", scope="source_local"),),
        fiscal_years=(2024,), section_ids=("item_1", "item_1a"), sections_explicit=True,
    )
    assert {item.section_id for item in sections} == {"item_1", "item_1a"}
    assert all(item.instantiation == "each_section" for item in sections)


def test_unrelated_explanation_and_wrong_period_do_not_satisfy_the_requested_reason():
    requirement = InformationRequirement(
        kind="explanation", subject="Gaming segment revenue change", periods=("2024",), scope="source_local",
    )
    slot = InformationSlot(requirement, (SectionTarget("fy2024", "item_7"),),
                           SourceOperand(ticker="AMD", filing_year=2024, section_id=None),
                           check_argument_role=True)
    def finding(fid, quote, year=2024, *, claim=None):
        ref = EvidenceRef("fy2024" if year == 2024 else "fy2023", "item_7", "chunk", "AMD", year, "https://example.test")
        text = claim or quote
        assessed = (RequirementAssessment(
            requirement_id=slot_id(slot), entailment="supports", rationale="The passage states the reason.",
        ),)
        return Finding(fid, "Advanced Micro Devices", text, (FindingEvidence(ref, quote, "0:20"),),
                       "analyzed", "partial", None, None, requirement_assessments=assessed)

    accepted = finding("ok", FY2024_LEVEL + " " + FY2024_REASON)
    assert slot.support(accepted)
    assert not slot.support(finding("margin", "Gross margin increased, partly due to lower Gaming revenue."))
    assert not slot.support(finding("embedded", "Embedded net revenue of $3.6 billion decreased by 33% from $5.3 billion."))
    assert not slot.support(finding("early", FY2023_LEVEL + " " + FY2023_REASON, year=2023))
    wrong_amount = finding(
        "amount", FY2024_LEVEL + " " + FY2024_REASON,
        claim="Gaming net revenue of $9.9 billion decreased by 58% compared to $6.2 billion in 2023. " + FY2024_REASON,
    )
    assert not slot.grounded_binding((wrong_amount,), wrong_amount.claim)


def test_requirement_window_beats_a_broad_window_in_the_same_chunk():
    from types import SimpleNamespace
    from evidenceroute.research.rlm.discovery import Candidate, CandidateQuery
    from evidenceroute.research.rlm.investigator import evidence_actions

    filler = "Data Center net revenue increased. Client net revenue increased. " + " ".join(
        f"Operating note {index} is unrelated." for index in range(12)
    )
    text = filler + " " + FY2023_LEVEL + " " + FY2023_REASON
    spans = list(passage_spans(text))
    gaming = [span for span in spans if "Gaming net revenue" in text[slice(*passage_spans(text)[span])]
              or "primarily due to" in text[slice(*passage_spans(text)[span])]]
    early = spans[:3]
    assert gaming and set(gaming).isdisjoint(early)
    pair = SectionTarget("fy2023", "item_7")
    candidate = Candidate("chunk", ("gaming",), tuple(early), queries=(
        CandidateQuery("gaming revenue change", 1, 2, tuple(gaming)),
        CandidateQuery("broad topic", None, 1, tuple(early)),
    ))
    intent = _intent(
        "How did AMD's Gaming segment revenue change from 2023 to 2024, and what reason did AMD give in each annual report?",
        (InformationRequirement(kind="change", subject="Gaming segment revenue", periods=("2023", "2024"), scope="derived"),),
    )
    session = SimpleNamespace(
        invocation=SimpleNamespace(partitions=(pair,)),
        runner=SimpleNamespace(
            discovery_scan=SimpleNamespace(sections=(SimpleNamespace(pair=pair, candidates=(candidate,)),)),
            comparison_scan=None, _scope_seeds={},
            corpus=SimpleNamespace(
                get_chunk=lambda chunk_id: SimpleNamespace(chunk_id=chunk_id, text=text),
                get_filing=lambda document_id: SimpleNamespace(fiscal_year=2023),
            ),
            local_limits=SimpleNamespace(max_tool_calls=8),
            _evidence_plan=ResearchPlan(intent, ("AMD",), (), ()),
        ),
    )
    actions = [args for name, args, _ in evidence_actions(session, None) if name == "get_spans"]
    delivered = " ".join(text[slice(*passage_spans(text)[span])] for args in actions for span in args["span_ids"])
    assert FY2023_LEVEL in delivered
    assert FY2023_REASON in delivered
    assert actions[0]["span_ids"][0] not in early


def test_omitted_window_stays_eligible_and_rejected_claim_is_kept():
    from types import SimpleNamespace
    from evidenceroute.research.rlm.investigator import _packet
    from evidenceroute.research.rlm.recursive import RecursiveSession

    class Op:
        def __init__(self, observation):
            self.observation = observation
            self.delivery_error = None
            self.evidence = True

    first = {"span_ids": {"chunk": ["0:10"]}, "result": {"spans": {"0:10": "first"}}}
    second = {"span_ids": {"chunk": ["11:20"]}, "result": {"spans": {"11:20": "second"}}}
    session = SimpleNamespace(
        runner=SimpleNamespace(
            local_limits=SimpleNamespace(max_response_bytes=10_000),
            corpus=SimpleNamespace(get_filing=lambda document: SimpleNamespace(ticker="AMD", fiscal_year=2024)),
        ),
        invocation=SimpleNamespace(partitions=(SectionTarget("doc", "item_7"),)),
        requirement_aliases={}, assessment_windows={}, direct_spans={},
        acknowledged_references={}, submitted_findings={},
    )
    packet, included = _packet([Op(first), Op(second)], session, {}, cap=len(json.dumps(first)) + 180)
    packed = {(chunk, span) for observation in json.loads(packet)["observations"]
              for chunk, spans in observation["span_ids"].items() for span in spans}
    assert included == packed == {("chunk", "0:10")}
    # Force the second observation over a tight cap and confirm it is not acknowledged.
    packet, included = _packet(
        [Op(first), Op({"span_ids": {"chunk": ["11:20"]}, "result": {"spans": {"11:20": "x" * 400}}})],
        session, {}, cap=len(json.dumps({"observations": [first]})) + 220,
    )
    assert ("chunk", "0:10") in included
    assert ("chunk", "11:20") not in included
    repair, included = _packet([], session, {}, repair_draft=SimpleNamespace(claim="Gaming revenue was $9 billion."), cap=10_000)
    assert json.loads(repair)["rejected_claim_for_repair"] == "Gaming revenue was $9 billion."


def test_recovery_reads_a_later_page_when_the_first_page_is_unresponsive():
    from types import SimpleNamespace
    from evidenceroute.research.rlm.evidence_recovery import _unread_requirement_read
    from evidenceroute.research.rlm.environment import Page

    early = SimpleNamespace(chunk_id="early", text="Data Center revenue increased across the board.", fiscal_year=2024)
    later = SimpleNamespace(chunk_id="later", text=FY2024_LEVEL + " " + FY2024_REASON, fiscal_year=2024)
    pages = {
        0: Page((early,), 2, 1),
        1: Page((later,), 2, None),
    }

    class Corpus:
        def read_chunks(self, document_id, section_id, *, offset, limit):
            return pages[offset]

    slot = InformationSlot(
        InformationRequirement(kind="explanation", subject="Gaming segment revenue change", periods=("2024",),
                               scope="source_local"),
        (SectionTarget("doc", "item_7"),), check_argument_role=True,
    )
    cursors = {}
    missed = _unread_requirement_read(Corpus(), SectionTarget("doc", "item_7"), (slot,), {}, set(), cursors)
    assert missed is None
    assert cursors[SectionTarget("doc", "item_7")] == 1
    found = _unread_requirement_read(Corpus(), SectionTarget("doc", "item_7"), (slot,), {}, set(), cursors)
    assert found is not None and found.chunk_id == "later"
    shown = " ".join(later.text[slice(*passage_spans(later.text)[span])] for span in found.spans)
    assert FY2024_LEVEL in shown and FY2024_REASON in shown


def test_paraphrased_earlier_risk_is_not_novel_and_a_new_risk_can_be():
    from types import SimpleNamespace
    from evidenceroute.research.rlm.comparison import CompanyRelationship, validate_company_relationship

    early, late = SectionTarget("early", "item_1a"), SectionTarget("late", "item_1a")
    slot = InformationSlot(
        InformationRequirement(kind="relationship", subject="public access", scope="cross_source", relation="novelty"),
        (early, late), company="NWRD",
    )
    corpus = SimpleNamespace(
        get_filing=lambda doc: SimpleNamespace(fiscal_year=2023 if doc == "early" else 2024),
        read_chunks=lambda *args, **kwargs: SimpleNamespace(items=(), next_offset=None),
    )

    def sourced(fid, quote, year, document):
        ref = EvidenceRef(document, "item_1a", fid, "NWRD", year, "https://example.test")
        return Finding(fid, "Northwind", quote, (FindingEvidence(ref, quote, "0:20"),), "analyzed", "partial", None, None)

    later = sourced("later", "The site first opened to the public in 2024. In 2023 it served staff only.", 2024, "late")
    paraphrase = sourced("before", "Public access remained limited to escorted visitors.", 2023, "early")
    novel = CompanyRelationship("NWRD", slot_id(slot), "confirmed_novelty", "Public access began in 2024.",
                                "The later filing states the first public opening.", ("later",),
                                direct_history_finding_id="later")
    with pytest.raises(ValueError, match="earlier_criterion_already_observed"):
        validate_company_relationship(novel, slot, {"later": later, "before": paraphrase}, corpus)
    unrelated = sourced("staff", "The site served staff only.", 2023, "early")
    validate_company_relationship(novel, slot, {"later": later, "staff": unrelated}, corpus)


def _revenue_corpus(tmp_path):
    filings, sections, chunks = [], [], []
    texts = {2023: " ".join(f"Operating note {i}." for i in range(8)) + " " + FY2023_LEVEL + " " + FY2023_REASON + " " + DISTRACTOR,
             2024: DISTRACTOR + " " + FY2024_LEVEL + " " + FY2024_REASON}
    for year, text in texts.items():
        cik = "0000000001"
        accession = f"{cik}-{year % 100}-000001"
        document = f"{cik}_{accession}"
        url = f"https://www.sec.gov/Archives/edgar/data/{int(cik)}/{accession.replace('-', '')}/report.htm"
        filing = Filing(document_id=document, company_name="Northwind", ticker="NWRD", cik=cik,
                        accession_number=accession, form_type="10-K", fiscal_year=year,
                        report_period_end=f"{year}-12-31", filing_date=f"{year + 1}-02-01",
                        primary_document="report.htm", source_url=url)
        section = Section(document_id=document, section_id="item_7", section_name="Management discussion",
                          text=text, source_url=url)
        filings.append(filing)
        sections.append(section)
        chunks.extend(chunk_sections([section], filing))
    manifest = tmp_path / "filings_manifest.csv"
    with manifest.open("w") as handle:
        rows = [item.model_dump(mode="json", exclude_none=True) for item in filings]
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    write_parquet(sections, chunks, tmp_path)
    return CorpusEnvironment(manifest_path=manifest, processed_dir=tmp_path)


class _PacketModel:
    """Claim only sentences present in the packet."""

    def __init__(self, invocation, packets):
        self.invocation, self.packets, self.calls = invocation, packets, 0

    def bind_execution_budget(self, budget):
        self.budget = budget

    def set_host_observation(self, packet):
        self.packet = json.loads(packet)
        self.packets.append((self.invocation.depth, self.packet))

    def next_action(self, question, tools, observation, *, remaining_seconds):
        self.calls += 1
        self.budget.start_provider_attempt()
        if self.invocation.depth:
            findings = []
            for row in self.packet.get("observations", []):
                result = row.get("result", {})
                spans = list(result.get("spans", {}).items())
                texts = {span: text for span, text in spans}
                for index, (span, text) in enumerate(spans):
                    if "Gaming net revenue" in text:
                        findings.append(self._finding(result, text, [span], ("change", "value")))
                    if "primarily due to" in text.casefold():
                        previous = spans[index - 1][1] if index else ""
                        claim = (previous + " " + text).strip() if "Gaming" in previous else text
                        cited = [spans[index - 1][0], span] if "Gaming" in previous else [span]
                        if claim and all(item in texts for item in cited):
                            findings.append(self._finding(result, claim, cited, ("explanation",)))
            return {"type": "tool", "name": "submit_findings", "arguments": {
                "findings": findings[:8], "sufficiency": "sufficient" if findings else "needs_evidence",
                "empty_reason": None if findings else "nonresponsive",
            }}
        evidence = self.packet.get("evidence", [])
        conclusions = []
        for row in self.packet.get("information_required", []):
            matches = [item for item in evidence if row["id"] in (item.get("supports_if_claim_retained") or [])]
            if row.get("kind") == "change" and not matches:
                matches = [item for item in evidence if item.get("claim", "").startswith("Gaming net revenue")]
            if not matches:
                continue
            statement = " ".join(item["claim"] for item in matches)
            if row.get("kind") == "change" and "2024" not in statement:
                statement += " The 2024 annual report states the later amount."
            conclusions.append({
                "refs": [item["ref"] for item in matches], "statement": statement, "disposition": "answered",
                "requirement_assessments": [{
                    "requirement_id": row["id"], "refs": [item["ref"] for item in matches],
                    "entailment": "supports", "rationale": "The cited passage states this requested component.",
                    "answer": statement,
                }],
            })
        return {"type": "tool", "name": "synthesize_research", "arguments": {"conclusions": conclusions}}

    def _finding(self, result, claim, spans, kinds):
        rows = [row for row in self.packet.get("unresolved_information", [])
                if row.get("kind") in kinds and not row.get("company")]
        return {
            "claim": claim, "analysis_status": "analyzed",
            "evidence": [{"chunk_id": result["source"]["chunk_id"], "span_id": span} for span in spans],
            "requirement_assessments": [
                {"requirement_id": row["id"], "entailment": "supports",
                 "rationale": "The supplied passage states this component."}
                for row in rows
            ],
        }


def test_production_path_answers_from_delivered_sentences(tmp_path):
    corpus = _revenue_corpus(tmp_path)
    question = "How did Northwind's Gaming segment revenue change from 2023 to 2024, and what reason did Northwind give in each annual report?"
    intent = ResearchIntent(
        company_selection="explicit", companies=("NWRD",), fiscal_years=(2023, 2024), section_ids=("item_7",),
        objective="year_over_year", topic="Gaming segment revenue", comprehensive=False, inferred_fields=(),
        question=question, information_requirements=(
            InformationRequirement(kind="change", subject="Gaming segment revenue", periods=("2023", "2024"), scope="derived"),
            InformationRequirement(kind="explanation", subject="Gaming segment revenue change", periods=("2024",),
                                   scope="source_local"),
        ),
    )
    from evidenceroute.research.rlm.planning import resolve_research_plan
    plan = resolve_research_plan(intent, corpus)
    packets = []
    runner = RecursiveResearch(
        corpus, lambda invocation: _PacketModel(invocation, packets),
        shared_limits=SharedLimits(max_depth=1, max_delegations=2, max_partitions=4, max_provider_attempts=12,
                                   max_corpus_attempts=16, max_reported_tokens=60000),
        local_limits=RootLimits(max_iterations=8, max_tool_calls=8, max_response_bytes=6000),
    )
    result = execute_corpus_research(
        plan, runner, max_groups=1, detailed_trace=True,
        discovery=DiscoverySpec.from_intent(intent, ("gaming", "revenue", "semi-custom")),
        limits=CorpusLimits(max_batches=1, max_provider_attempts=12, max_reported_tokens=60000,
                            max_corpus_attempts=16, max_delegations=2, max_partitions=4, deadline_seconds=60),
    )
    delivered = " ".join(
        text for depth, packet in packets if depth
        for row in packet.get("observations", [])
        for text in row.get("result", {}).get("spans", {}).values()
    )
    assert FY2023_LEVEL in delivered and FY2023_REASON in delivered
    assert FY2024_LEVEL in delivered and FY2024_REASON in delivered
    assert "Operating note 0" not in delivered
    assert result.usage.corpus_attempts <= 16
    assert result.usage.provider_attempts <= 12
    assert "2.6 billion" in result.answer
    assert "semi-custom" in result.answer
    assert {item.fiscal_year for item in result.answer_citations} >= {2023, 2024}


def test_local_tool_ceiling_stops_another_submission(tmp_path):
    corpus = _revenue_corpus(tmp_path)
    question = "How did Northwind's Gaming segment revenue change from 2023 to 2024, and what reason did Northwind give in each annual report?"
    intent = ResearchIntent(
        company_selection="explicit", companies=("NWRD",), fiscal_years=(2023, 2024), section_ids=("item_7",),
        objective="year_over_year", topic="Gaming segment revenue", comprehensive=False, inferred_fields=(),
        question=question, information_requirements=(
            InformationRequirement(kind="change", subject="Gaming segment revenue", periods=("2023", "2024"), scope="derived"),
        ),
    )
    from evidenceroute.research.rlm.planning import resolve_research_plan
    plan = resolve_research_plan(intent, corpus)
    calls = []

    class Looping(_PacketModel):
        def next_action(self, question, tools, observation, *, remaining_seconds):
            calls.append(1)
            self.budget.start_provider_attempt()
            return {"type": "tool", "name": "submit_findings", "arguments": {
                "findings": [], "sufficiency": "needs_evidence", "empty_reason": "nonresponsive",
            }}

    runner = RecursiveResearch(
        corpus, lambda invocation: Looping(invocation, []),
        shared_limits=SharedLimits(max_depth=1, max_delegations=1, max_partitions=2, max_provider_attempts=12,
                                   max_corpus_attempts=16, max_reported_tokens=20000),
        local_limits=RootLimits(max_iterations=8, max_tool_calls=4, max_response_bytes=6000),
    )
    result = execute_corpus_research(
        plan, runner, max_groups=1,
        discovery=DiscoverySpec.from_intent(intent, ("gaming", "revenue")),
        limits=CorpusLimits(max_batches=1, max_provider_attempts=12, max_reported_tokens=20000,
                            max_corpus_attempts=16, max_delegations=1, max_partitions=2, deadline_seconds=30),
    )
    assert len(calls) <= 4
    assert result.usage.corpus_attempts <= 16
    assert result.usage.provider_attempts <= 12
