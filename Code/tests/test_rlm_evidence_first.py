"""Production scoped discovery -> evidence packets -> validated root synthesis, offline."""
import csv
import json
from dataclasses import replace

import pytest

from evidenceroute.ingestion.processor import chunk_sections, write_parquet
from evidenceroute.schemas import Filing, Section
from evidenceroute.research.rlm import CorpusEnvironment
from evidenceroute.research.rlm.budget import SharedLimits
from evidenceroute.research.rlm.controller import RootLimits
from evidenceroute.research.rlm.corpus_research import CorpusLimits, execute_corpus_research
from evidenceroute.research.rlm.discovery import DiscoverySpec
from evidenceroute.research.rlm.planning import ResearchIntent, InformationRequirement, resolve_research_plan
from evidenceroute.research.rlm.recursive import RecursiveResearch
from evidenceroute.research.rlm.findings import unsupported_assertion


def corpus_at(tmp_path, *, long=False):
    filings, sections, chunks = [], [], []
    for ticker, cik in (("PORT", "0000000001"), ("DOCK", "0000000002")):
        for year in (2023, 2024):
            accession = f"{cik}-{year % 100}-000001"
            document = f"{cik}_{accession}"
            url = f"https://www.sec.gov/Archives/edgar/data/{int(cik)}/{accession.replace('-', '')}/report.htm"
            filing = Filing(document_id=document, company_name=ticker, ticker=ticker, cik=cik,
                accession_number=accession, form_type="10-K", fiscal_year=year,
                report_period_end=f"{year}-12-31", filing_date=f"{year + 1}-02-01",
                primary_document="report.htm", source_url=url)
            text = f"Berth revenue in FY{year} was ${10 if year == 2023 else 19} million. "
            text += "Harbor access requires licensed pilots. "
            if long:
                text += " ".join(f"Berth service {i} requires a scheduled inspection before vessel entry." for i in range(80))
            section = Section(document_id=document, section_id="item_7", section_name="Management discussion",
                              text=text, source_url=url)
            filings.append(filing); sections.append(section)
            chunks.extend(chunk_sections([section], filing))
    manifest = tmp_path / "filings_manifest.csv"
    with manifest.open("w") as handle:
        rows = [item.model_dump(mode="json", exclude_none=True) for item in filings]
        writer = csv.DictWriter(handle, fieldnames=list(rows[0])); writer.writeheader(); writer.writerows(rows)
    write_parquet(sections, chunks, tmp_path)
    return CorpusEnvironment(manifest_path=manifest, processed_dir=tmp_path)


class EvidenceModel:
    def __init__(self, invocation, packets, *, wrong_year=False, novelty=False):
        self.invocation, self.packets = invocation, packets
        self.wrong_year, self.novelty = wrong_year, novelty

    def bind_execution_budget(self, budget):
        self.budget = budget

    def set_host_observation(self, packet):
        self.packet = json.loads(packet)
        self.packets.append((self.invocation.depth, self.packet))

    def next_action(self, question, tools, observation, *, remaining_seconds):
        self.budget.start_provider_attempt()
        if self.invocation.depth:
            assert [tool['name'] for tool in tools] == ['submit_findings']
            findings = []
            for observation in self.packet['observations']:
                result = observation.get('result', {})
                for span, text in result.get('spans', {}).items():
                    if 'Berth revenue' not in text and 'Harbor access' not in text:
                        continue
                    findings.append({'claim': ('In FY2025, ' + text if self.wrong_year else text),
                        'analysis_status': 'analyzed',
                        'evidence': [{'chunk_id': result['source']['chunk_id'], 'span_id': span}],
                        'requirement_assessments': [{'requirement_id': row['id'], 'entailment': 'supports',
                            'rationale': 'The passage explicitly states the requested observation.'}
                            for row in self.packet['unresolved_information'] if not row.get('company')]})
            return {'type': 'tool', 'name': 'submit_findings', 'arguments': {
                'findings': findings[:8], 'sufficiency': 'needs_evidence', 'empty_reason': 'nonresponsive'}}
        evidence = self.packet['evidence']
        conclusions = [{'refs': [row['ref']], 'statement': row['claim'], 'disposition': 'partial'} for row in evidence[:3]]
        relationships = []
        for row in self.packet.get('information_required', []):
            if row.get('company'):
                refs = [item['ref'] for item in evidence if item['source'][0] == row['company']]
                relationships.append({'requirement': row['id'], 'refs': refs[:8],
                    'status': 'confirmed_novelty' if self.novelty else 'existing_or_unchanged',
                    'statement': 'Harbor access requires licensed pilots.',
                    'rationale': 'Both periods explicitly describe the same access rule.'})
        return {'type': 'tool', 'name': 'synthesize_research', 'arguments': {
            'conclusions': conclusions, 'relationships': relationships}}


def run_case(tmp_path, *, long=False, wrong_year=False, relationship=False, novelty=False, attempts=16, cap=6000):
    corpus = corpus_at(tmp_path, long=long)
    question = 'Compare harbor access rules across both years.' if relationship else 'Extract berth revenue and harbor access rules for every company.'
    intent = ResearchIntent(company_selection='all', fiscal_years=(2023, 2024), section_ids=('item_7',),
        objective='year_over_year' if relationship else 'review', topic='Harbor access and berth revenue',
        comprehensive=True, inferred_fields=(), question=question,
        information_requirements=(InformationRequirement(kind='relationship' if relationship else 'description',
            subject='harbor access', scope='cross_source' if relationship else 'source_local',
            instantiation=None if relationship else "each_source",
            relation='novelty' if novelty else None),))
    plan = resolve_research_plan(intent, corpus)
    packets = []
    runner = RecursiveResearch(corpus, lambda inv: EvidenceModel(inv, packets, wrong_year=wrong_year, novelty=novelty),
        shared_limits=SharedLimits(max_depth=1, max_delegations=2, max_partitions=4, max_provider_attempts=attempts,
            max_corpus_attempts=40, max_reported_tokens=60000),
        local_limits=RootLimits(max_iterations=8, max_tool_calls=16, max_response_bytes=cap))
    result = execute_corpus_research(plan, runner, max_groups=2, detailed_trace=True,
        discovery=DiscoverySpec.from_intent(intent, ('berth revenue', 'harbor access')),
        limits=CorpusLimits(max_batches=1, max_provider_attempts=attempts, max_reported_tokens=60000,
            max_corpus_attempts=40, max_delegations=2, max_partitions=4, deadline_seconds=60.0))
    return result, packets, corpus


def test_extraction_delivers_original_evidence_and_root_aggregates(tmp_path):
    result, packets, _ = run_case(tmp_path)
    assert result.acknowledged_child_findings, result.diagnostics
    assert result.synthesis_usage.provider_attempts > 0
    assert result.answer_citations
    delivered = {obs['result']['source']['ticker'] for depth, packet in packets if depth
                 for obs in packet['observations'] if 'source' in obs.get('result', {})}
    assert delivered == {'PORT', 'DOCK'}
    assert any(not depth and packet['evidence'] for depth, packet in packets)


def test_recursive_packet_subdivision_preserves_period_coverage(tmp_path):
    result, packets, _ = run_case(tmp_path, long=True, cap=4000)
    years = {obs['result']['source']['fiscal_year'] for depth, packet in packets if depth
             for obs in packet['observations'] if 'source' in obs.get('result', {})}
    assert years == {2023, 2024}
    assert any(packet["observations"] for _, packet in packets if _)
    assert all(len(obs.get("result", {}).get("spans", {})) <= 4
                         for _, packet in packets if _
                         for obs in packet["observations"])
    filler = " ".join(text for _, packet in packets if _
                      for obs in packet["observations"]
                      for text in obs.get("result", {}).get("spans", {}).values())
    assert "Berth service 70" not in filler
    assert result.usage.provider_attempts <= 16


def test_root_recovers_relationship_without_child_relationship_turn(tmp_path):
    result, packets, _ = run_case(tmp_path, relationship=True)
    assert result.synthesis_usage.provider_attempts > 0
    assert result.synthesis.relationships, (result.synthesis, packets)
    assert all(r.status == 'existing_or_unchanged' for r in result.synthesis.relationships)


def test_unsupported_novelty_is_rejected_after_earlier_evidence_delivery(tmp_path):
    result, packets, _ = run_case(tmp_path, relationship=True, novelty=True)
    assert any(obs['result'].get('source', {}).get('fiscal_year') == 2023
               for depth, packet in packets if depth for obs in packet['observations'])
    assert not result.synthesis.relationships
    assert result.answer_disposition != 'answered'


def test_incorrect_source_year_rejected(tmp_path):
    result, _, _ = run_case(tmp_path, wrong_year=True)
    assert not result.acknowledged_child_findings
    assert result.usage.rejected_submission_records
    assert unsupported_assertion('In FY2024, servers require energy.', ['Servers require energy.'], [2023])
    assert not unsupported_assertion('FY2024 revenue was $19 million.', ['FY2024 revenue was $19 million.'], [2023])


def test_exhaustion_preserves_unresolved_dependencies(tmp_path):
    result, _, _ = run_case(tmp_path, long=True, attempts=3)
    assert result.usage.provider_attempts <= 3
    assert result.answer_disposition != 'answered'
    assert any(row.gap for row in result.synthesis.information)


def test_long_first_chunk_does_not_starve_a_different_requirement(tmp_path):
    """A long top-ranked chunk must not consume the allowance before another requirement's candidate."""
    from types import SimpleNamespace

    from evidenceroute.research.rlm.coverage import SectionTarget
    from evidenceroute.research.rlm.discovery import Candidate, CandidateQuery
    from evidenceroute.research.rlm.investigator import evidence_actions
    from evidenceroute.research.rlm.spans import passage_spans

    filler = " ".join(f"Unrelated inspection note {i} remains in this passage." for i in range(40))
    long_text = "Storage revenue was $4 million. The following sentence gives adjacent storage context. " + filler
    short_text = "The decrease was due to lower pilot fees. Dock labor stayed flat."
    long_spans = list(passage_spans(long_text))
    short_spans = list(passage_spans(short_text))
    chunks = {
        "long": SimpleNamespace(chunk_id="long", text=long_text),
        "short": SimpleNamespace(chunk_id="short", text=short_text),
    }
    pair = SectionTarget("doc", "item_7")
    candidates = (
        Candidate("long", ("storage revenue",), (long_spans[0],), queries=(
            CandidateQuery("What amount was reported for storage revenue", 1, 1, (long_spans[0],)),
        )),
        Candidate("short", ("pilot fees",), (short_spans[0],), queries=(
            CandidateQuery("Why did this change: pilot fees", 2, 1, (short_spans[0],)),
            CandidateQuery("What amount was reported for storage revenue", 1, 2, (short_spans[0],)),
        )),
    )
    section = SimpleNamespace(pair=pair, candidates=candidates)
    session = SimpleNamespace(
        invocation=SimpleNamespace(partitions=(pair,)),
        runner=SimpleNamespace(
            discovery_scan=SimpleNamespace(sections=(section,)), comparison_scan=None,
            _scope_seeds={}, corpus=SimpleNamespace(get_chunk=chunks.get),
            local_limits=SimpleNamespace(max_tool_calls=4),
        ),
    )
    actions = [item for item in evidence_actions(session, None) if item[0] == "get_spans"]
    delivered = {args["chunk_id"]: args["span_ids"] for _, args, _ in actions}
    assert set(delivered) == {"long", "short"}
    assert len(delivered["long"]) <= 4
    long_text_shown = " ".join(long_text[slice(*map(int, span.split(":")))] for span in delivered["long"])
    short_text_shown = " ".join(short_text[slice(*map(int, span.split(":")))] for span in delivered["short"])
    assert "Storage revenue was $4 million." in long_text_shown
    assert "adjacent storage context" in long_text_shown
    assert "lower pilot fees" in short_text_shown
    assert not any("Unrelated inspection note 30" in long_text_shown for _ in (0,))


def test_root_receives_every_requested_component(tmp_path):
    filings, sections, chunks = [], [], []
    ticker, cik, year = "PORT", "0000000001", 2024
    accession = f"{cik}-{year % 100}-000001"
    document = f"{cik}_{accession}"
    url = f"https://www.sec.gov/Archives/edgar/data/{int(cik)}/{accession.replace('-', '')}/report.htm"
    filing = Filing(document_id=document, company_name=ticker, ticker=ticker, cik=cik,
        accession_number=accession, form_type="10-K", fiscal_year=year,
        report_period_end=f"{year}-12-31", filing_date=f"{year + 1}-02-01",
        primary_document="report.htm", source_url=url)
    filler = " ".join(f"Unrelated inspection note {i} remains in this passage." for i in range(30))
    text = ("Storage revenue was $4 million. The following sentence gives adjacent storage context. "
            + filler + " The decrease was due to lower pilot fees.")
    section = Section(document_id=document, section_id="item_7", section_name="Management discussion",
                      text=text, source_url=url)
    filings.append(filing)
    sections.append(section)
    chunks.extend(chunk_sections([section], filing, max_chars=280, overlap_chars=0))
    manifest = tmp_path / "filings_manifest.csv"
    with manifest.open("w") as handle:
        rows = [item.model_dump(mode="json", exclude_none=True) for item in filings]
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    write_parquet(sections, chunks, tmp_path)
    corpus = CorpusEnvironment(manifest_path=manifest, processed_dir=tmp_path)
    intent = ResearchIntent(
        company_selection="explicit", companies=("PORT",), fiscal_years=(2024,), section_ids=("item_7",),
        objective="review", topic="Storage revenue and pilot fees", comprehensive=True, inferred_fields=(),
        question="What storage revenue was reported in 2024, and why did pilot fees change?",
        information_requirements=(
            InformationRequirement(kind="value", subject="storage revenue", scope="source_local", periods=("2024",)),
            InformationRequirement(kind="explanation", subject="pilot fees", scope="source_local"),
        ),
    )
    plan = resolve_research_plan(intent, corpus)
    packets = []

    class _Both(EvidenceModel):
        def next_action(self, question, tools, observation, *, remaining_seconds):
            self.budget.start_provider_attempt()
            if self.invocation.depth:
                assert [tool["name"] for tool in tools] == ["submit_findings"]
                findings = []
                for obs in self.packet["observations"]:
                    result = obs.get("result", {})
                    for span, text in result.get("spans", {}).items():
                        if "Storage revenue" not in text and "pilot fees" not in text:
                            continue
                        findings.append({
                            "claim": text, "analysis_status": "analyzed",
                            "evidence": [{"chunk_id": result["source"]["chunk_id"], "span_id": span}],
                            "requirement_assessments": [
                                {"requirement_id": row["id"], "entailment": "supports",
                                 "rationale": "The passage explicitly states the requested observation."}
                                for row in self.packet["unresolved_information"] if not row.get("company")
                            ],
                        })
                return {"type": "tool", "name": "submit_findings", "arguments": {
                    "findings": findings[:8], "sufficiency": "sufficient"}}
            return super().next_action(question, tools, observation, remaining_seconds=remaining_seconds)

    runner = RecursiveResearch(
        corpus, lambda inv: _Both(inv, packets),
        shared_limits=SharedLimits(max_depth=1, max_delegations=1, max_partitions=1, max_provider_attempts=8,
                                   max_corpus_attempts=12, max_reported_tokens=30000),
        local_limits=RootLimits(max_iterations=4, max_tool_calls=4, max_response_bytes=6000),
    )
    result = execute_corpus_research(
        plan, runner, max_groups=1, detailed_trace=True,
        discovery=DiscoverySpec.from_intent(intent, ("storage revenue", "pilot fees")),
        limits=CorpusLimits(max_batches=1, max_provider_attempts=8, max_reported_tokens=30000,
                            max_corpus_attempts=12, max_delegations=1, max_partitions=1, deadline_seconds=60.0),
    )
    child_text = " ".join(span_text for _, packet in packets if _
                          for obs in packet["observations"]
                          for span_text in obs.get("result", {}).get("spans", {}).values())
    assert "Storage revenue was $4 million." in child_text
    assert "adjacent storage context" in child_text
    assert "lower pilot fees" in child_text
    root_claims = " ".join(row["claim"] for _, packet in packets if not _
                           for row in packet.get("evidence", []))
    assert "Storage revenue was $4 million." in root_claims
    assert "lower pilot fees" in root_claims
    assert result.synthesis_usage.provider_attempts > 0


def test_failed_amd_inventory_delivers_both_filings_within_eight_operations():
    """Optional replay of a local failed inventory. Ordinary CI does not require that archive."""
    from types import SimpleNamespace

    from evidenceroute.research.rlm.coverage import SectionTarget
    from evidenceroute.research.rlm.discovery import Candidate, CandidateQuery
    from evidenceroute.research.rlm.investigator import evidence_actions
    from evidenceroute.research.rlm.planning import ResearchIntent, ResearchPlan
    from evidenceroute.research.rlm.spans import passage_spans

    from pathlib import Path

    archive = Path(__file__).resolve().parents[2] / ".rlm-runs/evidence-breadth-20261130-070938/amd-reranked/report.json"
    if not archive.is_file():
        pytest.skip("local evidence-breadth archive is not present")
    report = json.loads(archive.read_text())
    research = report["result"]["research"]
    corpus = CorpusEnvironment()
    sections = []
    for row in research["scan"]["sections"]:
        pair = SectionTarget(**row["pair"])
        if pair.section_id != "item_7":
            continue
        candidates = tuple(
            Candidate(
                item["chunk_id"], tuple(item.get("terms") or ()), tuple(item["matching_span_ids"]),
                semantic=bool(item.get("semantic")),
                ranks=tuple(tuple(rank) for rank in item.get("ranks") or ()),
                rerank_score=item.get("rerank_score"),
                queries=tuple(CandidateQuery(
                    query["query"], query["requirement_index"], query["rank"], tuple(query["span_ids"]),
                    query.get("rerank_score"), query.get("method") or "semantic",
                ) for query in item["queries"]),
            ) for item in row["candidates"]
        )
        sections.append(SimpleNamespace(pair=pair, candidates=candidates))
    partitions = tuple(section.pair for section in sections)
    intent = ResearchIntent.model_validate(research["plan"]["intent"])
    session = SimpleNamespace(
        invocation=SimpleNamespace(partitions=partitions),
        runner=SimpleNamespace(
            discovery_scan=SimpleNamespace(sections=tuple(sections)), comparison_scan=None,
            _scope_seeds={}, corpus=corpus, local_limits=SimpleNamespace(max_tool_calls=8),
            _evidence_plan=ResearchPlan(intent, ("AMD",), (), ()),
        ),
    )
    actions = [args for name, args, _ in evidence_actions(session, None) if name == "get_spans"]
    assert len(actions) <= 6
    shown = {}
    for args in actions:
        chunk = corpus.get_chunk(args["chunk_id"])
        shown[args["chunk_id"]] = " ".join(chunk.text[slice(*passage_spans(chunk.text)[span])]
                                           for span in args["span_ids"])
    earlier = " ".join(text for text in shown.values() if "2023 decreased" in text or "in 2023 decreased" in text)
    later = " ".join(text for text in shown.values() if "decreased by 58%" in text)
    assert "Gaming net revenue of $6.2 billion in 2023 decreased by 9%" in earlier
    assert "lower semi-custom product revenue" in earlier
    assert "Gaming net revenue of $2.6 billion decreased by 58%" in later
    assert "lower semi-custom product revenue" in later
