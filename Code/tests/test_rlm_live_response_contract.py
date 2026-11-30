"""Response contract regressions with unrelated documents and native Converse replies."""

from decimal import Decimal

import pytest

from evidenceroute.research.rlm.bedrock import BedrockConfig, BedrockRootClient
from evidenceroute.research.rlm.budget import FinalizationPolicy, SharedLimits
from evidenceroute.research.rlm.checkpoint import create_checkpoint, load_checkpoint, save_checkpoint
from evidenceroute.research.rlm.controller import RootLimits
from evidenceroute.research.rlm.corpus_research import CorpusLimits
from evidenceroute.research.rlm.findings import quantities
from evidenceroute.research.rlm.interpretation import BedrockIntentInterpreter
from evidenceroute.research.rlm.natural_language import research_question
from evidenceroute.research.rlm.recursive import RecursiveResearch

from test_rlm_truncation_recovery import _corpus, _filing, _host_packet, _tool


def _criterion(kind, subject, scope, **options):
    return {"kind": kind, "subject": subject, "scope": scope, **options}


def _control(tmp_path, filings, question, subject, criteria, analysis, synthesis, *, mode="review", operations=8):
    corpus = _corpus(tmp_path, [_filing(ticker, name, cik, year, [("item_1a", text)])
                               for ticker, name, cik, year, text in filings])
    years = sorted({item[3] for item in filings})
    requests = []

    class Transport:
        def send(self, payload, *, timeout_seconds):
            tool = payload["toolConfig"]["toolChoice"]["tool"]["name"]
            if tool == "interpret_research_question":
                return _tool(tool, {
                    "mode": mode, "discovery_phrases": [subject],
                    "requirements": {
                        "company_selection": "all", "fiscal_years": years, "section_selection": "explicit",
                        "section_ids": ["item_1a"], "topic": subject, "information_requirements": criteria,
                    },
                })
            requests.append((tool, payload))
            return _tool(tool, (analysis if tool == "submit_findings" else synthesis)(_host_packet(payload), payload))

    endpoint = Transport()
    config = BedrockConfig(model="offline-response-contract", max_retries=0, max_output_tokens=1024)
    runner = RecursiveResearch(corpus, lambda _: BedrockRootClient(endpoint, config=config),
        local_limits=RootLimits(max_iterations=6, max_tool_calls=8, max_response_bytes=6000),
        shared_limits=SharedLimits(max_depth=1, max_delegations=3, max_partitions=4, max_corpus_attempts=8),
        finalization=FinalizationPolicy(child_provider_attempts=5, finalization_attempts=2))
    result = research_question(question, runner, max_groups=3, detailed_trace=True,
        interpreter_factory=lambda: BedrockIntentInterpreter(endpoint, config=config),
        limits=CorpusLimits(max_batches=1, max_provider_attempts=14, max_reported_tokens=80_000,
                            max_corpus_attempts=operations, max_delegations=3, max_partitions=4, deadline_seconds=90))
    assert result.research is not None, result.interpretation
    assert result.usage.corpus_attempts <= 8
    return result, corpus, requests


def _analysis(packet, *, matches=lambda text: True):
    findings = []
    for observation in packet["observations"]:
        item = observation.get("result", {})
        if "source" not in item:
            continue
        source = item["source"]
        for span, quote in item.get("spans", {}).items():
            if not matches(quote):
                continue
            criterion = next((row for row in packet["unresolved_information"]
                              if row.get("source", {}).get("ticker", source["ticker"]) == source["ticker"]
                              and row.get("source", {}).get("filing_year", source["fiscal_year"]) == source["fiscal_year"]), None)
            if criterion:
                findings.append({"claim": quote, "analysis_status": "analyzed",
                                 "evidence": [{"chunk_id": source["chunk_id"], "span_id": span}],
                                 "requirement_assessments": [{"requirement_id": criterion["id"], "entailment": "supports",
                                                              "rationale": "The cited source states the observation."}]})
    return {"findings": findings[:4], "sufficiency": "sufficient" if findings else "needs_evidence"}


@pytest.mark.parametrize("text, expected", [
    ("FY2024 Form 10-K Item 1A, Note 3 and Exhibit 2.1. Controls: (1) Lock doors. (2) Record entry [17].", ()),
    ("1. Hold 24 backups.\n2. Service 11 depots. [chunk:123456]", (11, 24)),
    ("The fleet operates 18 vessels and maintains 6 depots.", (6, 18)),
    ("The network restored all 7 pumps (12 valves remained blocked).", (7, 12)),
])
def test_quantity_count_excludes_reference_and_list_metadata(text, expected):
    assert quantities(text, include_counts=True) == {("count", Decimal(n)) for n in expected}


@pytest.mark.parametrize("count", [18, 81])
def test_numbered_response_grounds_real_counts_and_corrects_false_counts(tmp_path, count):
    text = ("The archive stores 18 refrigerated samples. Sample storage controls include alarms to maintain "
            "their temperature.")
    fixed = False

    def synthesis(packet, payload):
        nonlocal fixed
        request_text = str(payload["messages"])
        rows = packet["evidence"]
        refs = [row["ref"] for row in rows]
        assert refs
        chosen = count
        if "One correction remains" in request_text:
            assert "unsupported_amount" in request_text or "unsupported_quantity" in request_text
            chosen = 18
            fixed = True
        statement = (f"FY2024 Form 10-K Item 1A: (1) The archive stores {chosen} refrigerated samples. "
                     "(2) It uses alarms to maintain their temperature.")
        return {"conclusions": [{"refs": refs, "statement": statement, "disposition": "answered",
                                 "requirement_assessments": [
                                     {"requirement_id": packet["information_required"][0]["id"], "entailment": "supports",
                                      "rationale": "The excerpts describe sample storage controls.", "refs": refs}]}]}

    result, _, _ = _control(tmp_path, [("ALBA", "Alba Laboratory", "0000000111", 2024, text)],
        "Describe the archive's sample storage controls for FY2024.", "sample storage controls",
        [_criterion("description", "sample storage controls", "source_local", instantiation="each_source")],
        lambda packet, payload: _analysis(packet), synthesis)
    assert fixed == (count == 81)
    assert result.research.answer_disposition == "answered", result.research.answer
    assert "18 refrigerated samples" in result.response.answer and "81 refrigerated samples" not in result.response.answer
    assert result.response.answer.count("18 refrigerated samples") == 1


@pytest.mark.parametrize("recover", [False, True])
def test_contradictory_empty_capture_replays_exact_evidence_and_checkpoint_reloads(tmp_path, recover):
    text = "Under the repair supervision rule, certified refrigeration mechanics must supervise repairs."
    snapshots = []

    def analyze(packet, payload):
        observations = {(row["result"]["source"]["fiscal_year"], source, quoted)
                        for row in packet["observations"] if "source" in row.get("result", {})
                        for source, quoted in row["result"].get("spans", {}).items()}
        snapshots.append(observations)
        assert "review_only" not in str(packet["unresolved_information"])
        if len(snapshots) == 1:
            return {"findings": [], "sufficiency": "sufficient", "empty_reason": "repeated_evidence",
                    "assessments": [{"window": w["id"], "status": "nonresponsive", "requirement_id": "r1",
                                     "rationale": "The two filings both describe certified mechanics."}
                                    for w in packet["evidence_windows"]]}
        assert packet["capture_feedback"] and observations == snapshots[0]
        return _analysis(packet) if recover else {"findings": [], "sufficiency": "needs_evidence", "empty_reason": "unresolved"}

    def synthesis(packet, payload):
        criterion, = packet["information_required"]
        if not recover:
            assert not packet["evidence"]
            return {"conclusions": [{"statement": "The comparison remains unresolved.", "disposition": "insufficient_evidence", "refs": []}]}
        observed = [row for row in packet["evidence"] if text in row["quotes"]]
        assert {row["source"][1] for row in observed} == {2022, 2024}
        return {"relationships": [{"requirement": criterion["id"], "status": "existing_or_unchanged",
            "statement": "Both filings require certified refrigeration mechanics to supervise repairs.",
            "rationale": "The same positive disclosure appears in two independent filings.",
            "mechanism": "Certified repair supervision", "refs": [row["ref"] for row in observed]}]}

    result, corpus, _ = _control(tmp_path, [("FJRD", "Fjord Cold Storage", "0000000112", year, text) for year in (2022, 2024)],
        "Was the repair supervision rule new in 2024 compared with 2022?", "repair supervision rule",
        [_criterion("relationship", "repair supervision rule", "cross_source", relation="novelty")], analyze, synthesis,
        operations=4)
    assert len(snapshots) == 2
    assert result.usage.corpus_attempts == 4  # two reads, two submitted observations
    path = tmp_path / "resume.json"
    save_checkpoint(path, create_checkpoint(corpus, result))
    loaded = load_checkpoint(path, corpus)
    assert loaded.publication.answer == result.response.answer
    if recover:
        assert result.research.answer_disposition == "answered"
        assert "Certified repair supervision" in result.response.answer
        assert {ref.fiscal_year for ref in result.response.citations} == {2022, 2024}
    else:
        assert result.research.answer_disposition == "insufficient_evidence"
        assert not loaded.findings
        assert all(not packet.finding_ids for packet in result.research.synthesis.packets)
        assert result.research.synthesis.conclusions and not result.research.synthesis.conclusions[0].bindings


def test_report_survives_checkpoint_write_failure(tmp_path, monkeypatch, capsys):
    import demo_rlm_question as demo
    import json

    # Reuse the existing public offline demo as the CLI integration fixture.
    question = next(iter(demo.OFFLINE_CASES))

    def cannot_save(*args):
        raise OSError("checkpoint output is unwritable")

    monkeypatch.setattr(demo, "save_checkpoint", cannot_save)
    assert demo.main([question, "--save-checkpoint", str(tmp_path / "failed.json")]) == 1
    report = json.loads(capsys.readouterr().out)
    assert report["result"]["research"] is not None
    assert report["checkpoint"] == {"status": "failed", "error": "checkpoint output is unwritable"}
    assert not (tmp_path / "failed.json").exists()


def test_three_source_comparison_reuses_local_binding_and_repairs_an_extra_ref(tmp_path):
    subject = "backup water access"
    filings = [
        ("REED", "Reed Foodworks", "0000000113", 2024, "Backup water access depends on a tanker delivery."),
        ("VALE", "Vale Clinics", "0000000114", 2024, "Backup water access depends on an onsite well."),
        ("GATE", "Gate Laundry", "0000000115", 2024,
         "Backup water access depends on the regional reservoir. Staff receive a winter clothing allowance."),
    ]
    corrective = False

    def analyze(packet, payload):
        assert len(packet["unresolved_information"]) <= 1  # one local semantic assignment serves both consumers
        response = _analysis(packet)
        for row in response["findings"]:
            if "clothing" in row["claim"]:
                row["requirement_assessments"][0]["entailment"] = "does_not_support"
        return response

    def synthesize(packet, payload):
        nonlocal corrective
        observations = [row for row in packet["information_required"] if row["scope"] == "source_local"]
        relation, = [row for row in packet["information_required"] if row["scope"] == "cross_source"]
        schema = payload["toolConfig"]["tools"][0]["toolSpec"]["inputSchema"]["json"]
        assert schema["$defs"]["RelationshipDraft"]["properties"]["requirement"]["enum"] == [relation["id"]]
        good = [row for row in packet["evidence"] if "depends on" in row["claim"]]
        assert {row["source"][0] for row in good} == {"REED", "VALE", "GATE"}
        assert all(relation["id"] in row["supports_if_claim_retained"] for row in good)
        refs = [row["ref"] for row in good]
        candidate = {"requirement": relation["id"], "status": "different_mechanisms", "mechanism": "Emergency water sourcing",
                     "statement": "Three sources describe different sources of backup water.",
                     "rationale": "A tanker, onsite well and regional reservoir are different dependencies.", "refs": refs}
        conclusions = []
        for slot in observations:
            ticker = slot["source"]["ticker"]
            evidence = next(row for row in good if row["source"][0] == ticker)
            conclusions.append({"statement": evidence["claim"], "disposition": "partial", "refs": [evidence["ref"]]})
        text = str(payload["messages"])
        if "One correction remains" in text:
            corrective = True
            assert "relationships[0].requirement" in text and "relationships[1].refs[3]" in text
            return {"relationships": [candidate], "conclusions": conclusions}
        unrelated = next(row for row in packet["evidence"] if "clothing" in row["claim"])
        return {"relationships": [
            {**candidate, "requirement": observations[0]["id"], "refs": refs[:1]},
            {**candidate, "refs": [*refs, unrelated["ref"]]},
            {**candidate, "refs": refs[:1], "statement": "The other sources never disclosed a backup dependency."},
        ], "conclusions": conclusions}

    result, corpus, _ = _control(tmp_path, filings, "Compare backup water access across the three companies in FY2024.",
        subject, [_criterion("description", subject, "source_local", instantiation="each_source"),
                  _criterion("relationship", subject, "cross_source", relation="comparison", instantiation="once")],
        analyze, synthesize, mode="generic_synthesis")
    assert corrective
    assert result.research.answer_disposition == "answered", result.research.errors
    assert {ref.ticker for ref in result.response.citations} == {"REED", "VALE", "GATE"}
    assert "Emergency water sourcing" in result.response.answer
    assert all(word in result.response.answer for word in ("tanker", "well", "reservoir"))
    assert "never disclosed" not in result.response.answer and "clothing" not in result.response.answer
    save_checkpoint(tmp_path / "comparison.json", create_checkpoint(corpus, result))


def test_comparison_can_retry_after_an_incomplete_semantic_component(tmp_path):
    subject = "outpatient referral routing"
    earlier = "Outpatient referral routing uses a community team when the queue exceeds\n14.\nTable of Contents | Guide\nweekly capacity, and urgent cases receive priority."
    later = "Outpatient referral routing uses a community team when the queue exceeds weekly capacity."
    saw_continuation = False
    corrected = False

    def analyze(packet, payload):
        nonlocal saw_continuation
        response = _analysis(packet, matches=lambda text: text.startswith("Outpatient"))
        saw_continuation |= any("urgent cases" in str(item) for item in packet["observations"])
        return response

    def synthesize(packet, payload):
        nonlocal corrected
        criterion, = packet["information_required"]
        rows = packet["evidence"]
        assert {row["source"][1] for row in rows} == {2021, 2024}
        if "One correction remains" in str(payload["messages"]):
            corrected = True
            assert "incomplete_comparison_context" in str(payload["messages"])
            statement = "Both filings describe referral routing through a community team."
            status = "existing_or_unchanged"
        else:
            statement = "The source excerpts establish different referral routing mechanisms."
            status = "different_mechanisms"
        return {"relationships": [{"requirement": criterion["id"], "status": status,
            "statement": statement, "mechanism": "Community team routing",
            "rationale": "The specific choice of referral team is stated.", "refs": [row["ref"] for row in rows]}]}

    result, _, _ = _control(tmp_path, [("NOVA", "Nova Health", "0000000116", 2021, earlier),
                                      ("NOVA", "Nova Health", "0000000116", 2024, later)],
        "Compare outpatient referral routing between 2021 and 2024.", subject,
        [_criterion("relationship", subject, "cross_source", relation="comparison")],
        analyze, synthesize, mode="period_comparison")
    assert saw_continuation and corrected
    assert result.research.answer_disposition == "answered", result.research.answer
    assert "Community team routing" in result.response.answer
    assert "different referral routing mechanisms" not in result.response.answer
    assert "when the queue exceeds [" not in result.response.answer
    assert {ref.fiscal_year for ref in result.response.citations} == {2021, 2024}
