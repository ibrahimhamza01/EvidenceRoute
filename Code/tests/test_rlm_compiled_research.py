"""Offline production tests driven by original spans received over Converse."""

from collections import defaultdict
import json

import pytest

from evidenceroute.research.rlm.bedrock import BedrockConfig, BedrockRootClient
from evidenceroute.research.rlm.budget import SharedLimits
from evidenceroute.research.rlm.checkpoint import create_checkpoint, load_checkpoint, save_checkpoint
from evidenceroute.research.rlm.controller import RootLimits
from evidenceroute.research.rlm.corpus_research import CorpusLimits
from evidenceroute.research.rlm.interpretation import BedrockIntentInterpreter
from evidenceroute.research.rlm.natural_language import research_question
from evidenceroute.research.rlm.recursive import RecursiveResearch

from test_rlm_truncation_recovery import _corpus, _filing, _host_packet, _tool


class AccessResearchTransport:
    """Interpret a controlled criterion and make decisions from evidence in the current request."""

    def __init__(self, *, mode="generic_synthesis", scope="corpus", adversarial=False, aggregate=False,
                 cross_company=False, omit_aggregate_member=False, additional_mechanism=False):
        self.mode = mode
        self.scope = scope
        self.adversarial = adversarial
        self.aggregate = aggregate
        self.aggregation_packets = []
        self.cross_company = cross_company
        self.omit_aggregate_member = omit_aggregate_member
        self.additional_mechanism = additional_mechanism
        self.delivered = set()

    def send(self, payload, *, timeout_seconds):
        name = payload["toolConfig"]["toolChoice"]["tool"]["name"]
        if name == "interpret_research_question":
            return _tool(name, {
                "mode": self.mode,
                "requirements": {
                    "company_selection": "all",
                    "fiscal_years": [2024] if self.cross_company else [2023, 2024],
                    "section_selection": "explicit",
                    "section_ids": ["item_1a"],
                    "topic": "port access constraints",
                    "information_requirements": [{
                        "kind": "relationship",
                        "subject": "port access constraints",
                        "scope": self.scope,
                        "relation": "comparison" if self.cross_company else "novelty",
                        "instantiation": "once" if self.cross_company else "each_company",
                        "aggregation": "compare" if self.aggregate else None,
                    }],
                },
                "discovery_phrases": ["port access", "licensed pilot", "vessel entry"],
            })
        packet = _host_packet(payload)
        if name == "submit_findings":
            return _tool(name, self.investigate(packet))
        if name == "aggregate_relationships":
            self.aggregation_packets.append(packet)
            rows = packet["results"]
            shared = all("licensed pilot" in " ".join(example["observations"])
                         for row in rows for example in row["examples"])
            return _tool(name, {"outcome": "shared_mechanism" if shared else "unresolved",
                                "refs": [row["ref"] for row in rows[:-1 if self.omit_aggregate_member else None]],
                                "rationale": "Each supplied outcome describes a licensed pilot entry constraint."})
        assert name == "synthesize_research"
        return _tool(name, self.compare(packet))

    def investigate(self, packet):
        findings = []
        for observation in packet["observations"]:
            result = observation.get("result", {})
            source = result.get("source", {})
            for span, text in result.get("spans", {}).items():
                self.delivered.add((source["ticker"], source["fiscal_year"], text))
                if "licensed pilot" not in text and "permit delay" not in text:
                    continue
                assessments = []
                for criterion in packet["unresolved_information"]:
                    assigned = criterion.get("source", {})
                    if assigned.get("ticker") == source["ticker"] and assigned.get("filing_year") == source["fiscal_year"]:
                        assessments.append({
                            "requirement_id": criterion["id"],
                            "entailment": "supports",
                            "rationale": "The filing describes this constraint on vessel entry.",
                        })
                if assessments:
                    findings.append({
                        "claim": text,
                        "analysis_status": "analyzed",
                        "evidence": [{"chunk_id": source["chunk_id"], "span_id": span}],
                        "requirement_assessments": assessments,
                    })
        return {"findings": findings, "sufficiency": "sufficient" if findings else "needs_evidence"}

    def compare(self, packet):
        relationships = []
        conclusions = []
        for criterion in packet.get("information_required", ()):
            if criterion.get("relation") not in {"novelty", "comparison"}:
                continue
            evidence = [row for row in packet["evidence"]
                        if criterion["id"] in row.get("supports_if_claim_retained", ())]
            by_mechanism = defaultdict(list)
            for item in evidence:
                if any("licensed pilot" in quote for quote in item["quotes"]):
                    by_mechanism["licensed pilot"].append(item)
                elif any("permit delay" in quote for quote in item["quotes"]):
                    by_mechanism["permit delay"].append(item)
            if self.additional_mechanism and by_mechanism["permit delay"]:
                relationships.append({
                    "requirement": criterion["id"], "mechanism": "permit delay", "status": "possible_change",
                    "statement": "The later filing identifies permit delays.",
                    "rationale": "An earlier counterpart was not established.",
                    "refs": [item["ref"] for item in by_mechanism["permit delay"]],
                })
            for mechanism in by_mechanism.values():
                if self.cross_company and len({item["source"][0] for item in mechanism}) != 2:
                    continue
                if not self.cross_company and {item["source"][1] for item in mechanism} != {2023, 2024}:
                    continue
                refs = [item["ref"] for item in mechanism]
                bad = "The later filing introduced an entirely novel entry constraint."
                relationships.append({
                    "requirement": criterion["id"],
                    **({"mechanism": "New licensed pilot requirement"} if self.additional_mechanism else {}),
                    "status": "confirmed_novelty" if self.adversarial else "existing_or_unchanged",
                    "statement": bad if self.adversarial else "Both filings describe a licensed pilot requirement.",
                    "rationale": "Both filings describe the same constraint on vessel entry.",
                    "refs": refs,
                })
                if self.adversarial:
                    conclusions.append({"disposition": "partial", "statement": bad, "qualification": bad, "refs": refs})
        return {"relationships": relationships[:8], "conclusions": conclusions[:3]}


def _run(tmp_path, count, *, adversarial=False, aggregate=False, cross_company=False,
         omit_aggregate_member=False, additional_mechanism=False):
    companies = [f"PORT{index:02d}" for index in range(1, count + 1)]
    corpus = _corpus(tmp_path, [
        _filing(ticker, f"Port Authority {index}", str(index).zfill(10), year, [
            ("item_1a", "Vessel entry requires a licensed pilot." if year == 2023 else
             "Port access is constrained by the need to hire a licensed pilot."
             + (" A port access permit delay could also prevent vessel entry." if additional_mechanism else "")),
        ])
        for index, ticker in enumerate(companies, 1) for year in (2023, 2024)
    ])
    config = BedrockConfig(model="offline", max_retries=0, max_output_tokens=1024)
    endpoint = AccessResearchTransport(mode="review" if count == 1 else "generic_synthesis",
        scope="cross_source" if count == 1 or cross_company else "corpus",
        adversarial=adversarial, aggregate=aggregate, cross_company=cross_company,
        omit_aggregate_member=omit_aggregate_member, additional_mechanism=additional_mechanism)
    runner = RecursiveResearch(
        corpus, lambda _: BedrockRootClient(endpoint, config=config),
        shared_limits=SharedLimits(max_depth=1, max_delegations=2, max_partitions=4, max_provider_attempts=8,
                                   max_corpus_attempts=8, max_reported_tokens=300_000),
        local_limits=RootLimits(max_iterations=5, max_tool_calls=5, max_response_bytes=6000),
    )
    question = (
        "Which companies introduced a new port access constraint in FY2024? Review Item 1A of the FY2023 and "
        "FY2024 annual reports for every company in the corpus."
        + (" Determine whether the companies share an underlying mechanism." if aggregate else "")
    )
    result = research_question(
        "Compare the port access constraints across both companies in FY2024 Item 1A." if cross_company else question,
        runner, interpreter_factory=lambda: BedrockIntentInterpreter(endpoint, config=config), max_groups=2,
        limits=CorpusLimits(max_batches=(count + 1) // 2, max_provider_attempts=4 * count + 4,
                            max_reported_tokens=450_000, max_corpus_attempts=4 * count,
                            max_delegations=count, max_partitions=2 * count, deadline_seconds=80),
    )
    return result, endpoint, corpus, companies


@pytest.mark.parametrize("count,aggregate", [(1, False), (25, False), (25, True)])
def test_natural_language_compiles_and_publishes_every_company_outcome(tmp_path, count, aggregate):
    result, endpoint, corpus, companies = _run(tmp_path, count, aggregate=aggregate)
    assert result.plan.required_target_count == 2 * count
    assert {row.slot.company for row in result.research.synthesis.information if row.slot.requires_relationship} == set(companies)
    assert len({(ticker, year) for ticker, year, _text in endpoint.delivered}) == 2 * count
    assert result.research.answer_disposition == "answered", result.research.answer
    assert result.response.verification_status == "not_checked"
    assert {item.ticker for item in result.response.citations} == set(companies)
    assert len(result.response.citations) == 2 * count
    assert "The earlier disclosure establishes that this mechanism was already reported." in result.response.answer
    assert all(ticker in result.response.answer for ticker in companies)
    if aggregate:
        assert len(endpoint.aggregation_packets) > 1
        assert any(any(row["scope_size"] > 1 for row in packet["results"]) for packet in endpoint.aggregation_packets)
        assert "shared mechanism across 25 companies" in result.response.answer
        assert len(result.research.synthesis.aggregates[-1].members) == 25
    assert result.usage.corpus_attempts == sum(batch.usage.corpus_attempts for batch in result.research.batches)
    assert result.usage.provider_attempts == (len(result.interpretation.attempts)
        + sum(batch.usage.provider_attempts for batch in result.research.batches)
        + result.research.synthesis_usage.provider_attempts)
    path = tmp_path / "checkpoint.json"
    save_checkpoint(path, create_checkpoint(corpus, result))
    loaded = load_checkpoint(path, corpus)
    assert loaded.publication.answer == result.response.answer
    assert loaded.publication.answer_disposition == "answered"


def test_novelty_cannot_bypass_the_relationship_in_generic_prose(tmp_path):
    result, _, _, _ = _run(tmp_path, 1, adversarial=True)
    assert result.research.answer_disposition == "partial"
    assert not result.research.synthesis.relationships
    assert "The later filing introduced" not in result.response.answer
    assert "Still unresolved" in result.response.answer
    assert "Vessel entry requires a licensed pilot." in result.response.answer
    assert "Port access is constrained" in result.response.answer


def test_both_companies_support_cross_company_comparison_under_eight_operations(tmp_path, monkeypatch):
    monkeypatch.setenv("EVIDENCEROUTE_RLM_TRACE", "1")
    monkeypatch.setenv("EVIDENCEROUTE_RLM_TRACE_DIR", str(tmp_path / "trace"))
    result, endpoint, _, companies = _run(tmp_path, 2, cross_company=True)
    assert result.research.answer_disposition == "answered", result.response.answer
    assert {ticker for ticker, _year, _text in endpoint.delivered} == set(companies)
    assert {citation.ticker for citation in result.response.citations} == set(companies)
    assert "The same mechanism appears in the cited sources." in result.response.answer
    assert result.usage.corpus_attempts <= 8
    events = [json.loads(line) for line in (tmp_path / "trace" / "research-trace.jsonl").read_text().splitlines()]
    allocations = [event for event in events if event["stage"] == "collection_allocation"]
    assert {row["company"] for row in allocations} == set(companies)
    assert allocations[0]["corpus_operations"] == 4 and allocations[1]["corpus_operations"] >= 4


def test_incomplete_reduction_cannot_authorize_a_corpus_conclusion(tmp_path):
    result, endpoint, _, companies = _run(tmp_path, 5, aggregate=True, omit_aggregate_member=True)
    assert endpoint.aggregation_packets
    assert result.research.answer_disposition == "partial"
    assert "shared mechanism across" not in result.response.answer
    assert {citation.ticker for citation in result.response.citations} == set(companies)


def test_a_prior_disclosure_does_not_resolve_a_distinct_mechanism(tmp_path):
    result, _, corpus, _ = _run(tmp_path, 1, additional_mechanism=True)
    assert "New licensed pilot requirement" not in result.response.answer
    assert {outcome.status for outcome in result.research.synthesis.relationships} == {
        "existing_or_unchanged", "possible_change",
    }
    assert result.research.answer_disposition == "partial"
    assert "The earlier disclosure establishes that this mechanism was already reported." in result.response.answer
    assert "A port access permit delay could also prevent vessel entry." in result.response.answer
    assert "Still unresolved" in result.response.answer
    checkpoint = create_checkpoint(corpus, result)
    save_checkpoint(tmp_path / "partial.json", checkpoint)
    assert load_checkpoint(tmp_path / "partial.json", corpus).publication.answer == result.response.answer


@pytest.mark.parametrize("verdict", ["supported", "contradicted", "missing_source"])
def test_independent_relationship_review_reloads_and_controls_publication(tmp_path, verdict):
    from evidenceroute.research.rlm.verification import (
        BedrockSemanticVerifier, record_verification, verification_report, verify_checkpoint,
    )
    from evidenceroute.research.rlm.verification_records import VerificationLimits

    result, _, corpus, _ = _run(tmp_path, 1)
    checkpoint = create_checkpoint(corpus, result)
    review, = verification_report(checkpoint)["relationship_reviews"]
    assert review.status == "unverified"
    assert result.response.verification_status == "not_checked"

    class Reviewer:
        def send(self, payload, *, timeout_seconds):
            case, = json.loads(payload["messages"][0]["content"][0]["text"])["cases"]
            assert case["kind"] == "relationship" and case["outcome"] == "existing_or_unchanged"
            evidence = case["selected_evidence"]
            assert {item["year"] for item in evidence} == {2023, 2024}
            refs = [row["ref"] for row in evidence if "licensed pilot" in row["text"]]
            return _tool("submit_verification", {"reviews": [{
                "ref": case["ref"], "components": [{
                    "statement": "The filings describe the same port entry mechanism.",
                    "status": "supported" if verdict == "missing_source" else verdict,
                    "evidence": refs[:1] if verdict == "missing_source" else refs,
                }],
            }]})

    run = verify_checkpoint(
        checkpoint, corpus, BedrockSemanticVerifier(Reviewer(), config=BedrockConfig(model="offline")),
        limits=VerificationLimits(max_provider_attempts=1), relationship_ids=(review.target_id,),
        finding_ids=(), comparison_ids=(), recovery_ids=(),
    )
    checked = record_verification(checkpoint, corpus, run)
    path = tmp_path / "reviewed.json"
    save_checkpoint(path, checked)
    loaded = load_checkpoint(path, corpus)
    reviewed, = verification_report(loaded)["relationship_reviews"]
    assert reviewed.status == ("unverified" if verdict == "missing_source" else verdict)
    if verdict == "contradicted":
        assert loaded.publication.answer_disposition == "partial"
        assert "already reported" not in loaded.publication.answer
        assert "Vessel entry requires a licensed pilot." in loaded.publication.answer
    else:
        assert loaded.publication.answer_disposition == "answered"


@pytest.mark.parametrize("kind,expected", [("findings", "finding"), ("relationships", "relationship")])
def test_verification_cli_only_reviews_the_requested_kind(tmp_path, monkeypatch, kind, expected):
    import demo_rlm_verification as cli

    result, _, corpus, _ = _run(tmp_path, 1)
    source, output = tmp_path / "research.json", tmp_path / "reviewed.json"
    save_checkpoint(source, create_checkpoint(corpus, result))
    monkeypatch.setattr(cli, "CorpusEnvironment", lambda: corpus)

    assert cli.main(["--checkpoint", str(source), "--save-checkpoint", str(output), "--kind", kind]) == 0

    reviewed = load_checkpoint(output, corpus)
    assert {item.kind for item in reviewed.verification_runs[-1].items} == {expected}
