"""Offline tests for the minimal RLM research path. No paid model calls."""

import json
import tarfile
from pathlib import Path
from datetime import date

import pytest

from evidenceroute.ingestion.downloader import load_canonical_manifest
from evidenceroute.research.rlm.corpus import CorpusView
from evidenceroute.research.rlm.limits import Budget, ResourceLimits
from evidenceroute.research.rlm.partition import partition_filings
from evidenceroute.research.rlm.provider import (
    JsonClient, ProviderTransportError, ScriptedTransport, TextCompletion, parse_json_object,
)
from evidenceroute.research.rlm.replay import replay_synthesis
from evidenceroute.research.rlm.scope import resolve_scope
from evidenceroute.research.rlm.findings import Finding
from evidenceroute.research.rlm.workflow import _consolidated_findings, run_research
from evidenceroute.schemas import Chunk, Filing, RetrievalResult


@pytest.fixture(autouse=True)
def _no_real_backoff(monkeypatch):
    """Provider backoff must not slow the offline suite."""

    monkeypatch.setattr("evidenceroute.research.rlm.provider._default_sleep", lambda seconds: None)


def _filing(ticker, year, name):
    return Filing(
        document_id=f"{ticker}-{year}",
        company_name=name,
        ticker=ticker,
        cik=f"{sum(ord(char) for char in ticker):010d}",
        accession_number=f"0000000000-{year % 100:02d}-000001",
        form_type="10-K",
        fiscal_year=year,
        report_period_end=date(year, 12, 31),
        filing_date=date(year, 12, 31),
        primary_document=f"{ticker.lower()}.htm",
        source_url=f"https://www.sec.gov/Archives/edgar/data/1/{ticker.lower()}-{year}.htm",
    )


def _chunk(filing, text, chunk_id, section_id="item_7"):
    return Chunk(
        chunk_id=chunk_id,
        document_id=filing.document_id,
        company_name=filing.company_name,
        ticker=filing.ticker,
        fiscal_year=filing.fiscal_year,
        section_id=section_id,
        section_name="Management discussion",
        chunk_index=0,
        text=text,
        char_start=0,
        char_end=len(text),
        source_url=filing.source_url,
    )


ALPHA = _filing("ALP", 2024, "Alpha Industries Inc.")
BETA = _filing("BET", 2024, "Beta Mills Corp")
GAMMA = _filing("GAM", 2024, "Gamma Foods Inc.")
ALPHA_2023 = _filing("ALP", 2023, "Alpha Industries Inc.")


def _plan(query="pricing", **extra):
    payload = {
        "objective": "Find the relevant disclosures",
        "criteria": ["relevant disclosure"],
        "queries": [query],
        "tickers": None,
        "fiscal_years": None,
        "document_ids": None,
        "section_ids": None,
    }
    payload.update(extra)
    return payload


def _finding(claim, *ids):
    return {"claim": claim, "evidence_ids": list(ids), "uncertainty": None}


def _analysis(findings, follow_ups=()):
    return {
        "findings": findings,
        "follow_ups": list(follow_ups),
        "unresolved": [],
    }


def _limits(**overrides):
    values = dict(
        max_depth=2,
        max_provider_attempts=12,
        max_partitions=8,
        max_tokens=100_000,
        deadline_seconds=30,
        max_retries=1,
        max_corpus_operations=40,
        passages_per_call=6,
        max_queries=3,
        aggregate_threshold=8,
    )
    values.update(overrides)
    return ResourceLimits(**values)


class MapRetriever:
    def __init__(self, pairs):
        self.pairs = list(pairs)

    def search(self, query, top_k=10, filters=None):
        rows = []
        for key, hits in self.pairs:
            if key.lower() in query.lower():
                rows = hits
                break
        if filters is not None:
            rows = [row for row in rows if filters.matches(row.chunk)]
        return rows[:top_k]


def _hit(chunk, score=1.0):
    return RetrievalResult(chunk=chunk, score=score)


def _run(question, filings, chunks, script, pairs, **kwargs):
    transport = ScriptedTransport(script, on_send=kwargs.pop("on_send", None))
    corpus = CorpusView(filings, chunks, retriever=MapRetriever(pairs))
    result = run_research(
        question,
        corpus,
        transport,
        limits=kwargs.pop("limits", _limits()),
        **kwargs,
    )
    return result, transport


def _users(transport):
    return [payload["messages"][0]["content"][0]["text"] for payload in transport.payloads]


def _companies():
    filings = [ALPHA, BETA, GAMMA]
    chunks = [
        _chunk(ALPHA, "Alpha reported pricing of 10.", "c-alp"),
        _chunk(BETA, "Beta reported pricing of 12.", "c-bet"),
        _chunk(GAMMA, "Gamma reported pricing of 14.", "c-gam"),
    ]
    pairs = [("pricing", [_hit(chunk) for chunk in chunks])]
    return filings, chunks, pairs


def test_explicit_companies_and_years_are_preserved():
    filings = [ALPHA, ALPHA_2023, BETA, GAMMA]
    scope = resolve_scope(
        "How did Alpha Industries and Beta Mills describe pricing in 2024?",
        _plan(tickers=["GAM"], fiscal_years=[2023]),
        filings,
        set(),
    )
    assert scope.scope_source == "explicit_companies"
    assert {(filing.ticker, filing.fiscal_year) for filing in scope.filings} == {("ALP", 2024), ("BET", 2024)}
    assert scope.missing == ()


def test_every_company_expands_and_unknown_targets_are_recorded():
    filings = [ALPHA, BETA, GAMMA]
    scope = resolve_scope(
        "What pricing did every company describe in 2024?",
        _plan(tickers=["NOPE"]),
        filings,
        set(),
    )
    assert scope.scope_source == "all_companies"
    assert len(scope.filings) == 3
    assert scope.missing == ("ticker NOPE",)

    unnamed = resolve_scope("Which companies described pricing?", _plan(), filings, set())
    assert unnamed.scope_source == "all_companies"
    assert len(unnamed.filings) == 3

    unknown = resolve_scope("How did liquidity change?", _plan(tickers=["NOPE"]), filings, set())
    assert unknown.filings == ()
    assert unknown.scope_source == "model"
    assert "ticker NOPE" in unknown.missing

    missing_year = resolve_scope(
        "What did Alpha Industries report in 2026?",
        _plan(),
        filings,
        set(),
    )
    assert missing_year.filings == ()
    assert "year 2026" in missing_year.missing


def test_partitions_keep_every_filing_and_are_deterministic():
    filings = [ALPHA, BETA, GAMMA, _filing("DEL", 2024, "Delta Works Inc.")]
    full = partition_filings(filings, max_partitions=4, objective="compare", queries=("pricing",))
    packed = partition_filings(filings, max_partitions=2, objective="compare", queries=("pricing",))
    assert [partition.tickers for partition in full] == [("ALP",), ("BET",), ("DEL",), ("GAM",)]
    assert len(packed) == 2
    assert sorted(doc for partition in packed for doc in partition.document_ids) == sorted(
        filing.document_id for filing in filings
    )
    again = partition_filings(filings, max_partitions=2, objective="compare", queries=("pricing",))
    assert [partition.document_ids for partition in packed] == [partition.document_ids for partition in again]
    assert partition_filings(filings, max_partitions=0, objective="compare", queries=()) == []


def test_canonical_questions_resolve_without_dropping_named_companies():
    filings = load_canonical_manifest()
    broad = resolve_scope(
        "Which companies described a supplier risk in 2024 that was not discussed in 2023?",
        _plan(tickers=["ZZZZ"]),
        filings,
        set(),
    )
    assert broad.scope_source == "all_companies"
    assert len(broad.filings) == 50
    assert {filing.fiscal_year for filing in broad.filings} == {2023, 2024}
    packed = partition_filings(broad.filings, max_partitions=5, objective="risk", queries=("supplier",))
    assert len(packed) == 5
    assert sum(len(partition.document_ids) for partition in packed) == 50

    names = sorted({(filing.ticker, filing.company_name) for filing in filings})
    first, second = names[0], names[1]
    named = resolve_scope(
        f"How did {first[1]} and {second[1]} describe liquidity in 2024?",
        _plan(),
        filings,
        set(),
    )
    assert {filing.ticker for filing in named.filings} == {first[0], second[0]}
    assert {filing.fiscal_year for filing in named.filings} == {2024}

    gate = {
        "How did Bank of America and Goldman Sachs describe the change in net interest income between 2023 and 2024, and what causes did each company give?": ({"BAC", "GS"}, {2023, 2024}),
        "How do Pfizer and Johnson & Johnson describe patent expirations or loss of exclusivity in their fiscal 2024 annual reports?": ({"PFE", "JNJ"}, {2024}),
        "Across Visa, Cisco, Intel, and Meta, what did each fiscal 2024 filing say about share repurchases, and how do those descriptions differ?": ({"V", "CSCO", "INTC", "META"}, {2024}),
    }
    for question, (tickers, years) in gate.items():
        scope = resolve_scope(question, _plan(), filings, set())
        assert {filing.ticker for filing in scope.filings} == tickers
        assert {filing.fiscal_year for filing in scope.filings} == years
        assert scope.missing == ()


def test_initial_sources_run_before_follow_ups_even_when_budget_is_tight():
    filings, chunks, pairs = _companies()
    follow = {"objective": "pondweed-followup", "queries": ["pondweed"], "document_ids": None, "evidence_ids": None}
    script = [
        _plan(),
        _analysis([_finding("Alpha priced goods.", "c-alp")], [follow]),
        _analysis([_finding("Beta priced goods.", "c-bet")]),
        "Alpha and Beta reported pricing. [chunk:c-alp] [chunk:c-bet]",
    ]
    result, transport = _run(
        "What pricing did every company describe in 2024?",
        filings,
        chunks,
        script,
        pairs,
        limits=_limits(max_provider_attempts=4),
    )
    users = _users(transport)
    assert len(users) == 4
    assert "ALP 2024" in users[1]
    assert "BET 2024" in users[2]
    assert "GAM 2024" not in "\n".join(users)
    assert "pondweed-followup" not in "\n".join(users)
    assert "Stage: final answer" in users[-1]
    assert result.report["incomplete"]["stopped_reason"] == "synthesis_reserved"
    assert result.report["coverage"]["analyzed_documents"] == [ALPHA.document_id, BETA.document_id]
    assert result.report["incomplete"]["documents_not_searched"] == [GAMMA.document_id]
    assert "c-alp" in result.report["inspected_evidence_ids"]


def test_follow_up_is_a_later_recursive_call_and_duplicate_work_is_skipped():
    overview = _chunk(ALPHA, "Alpha has two businesses: Northwind and Southwind.", "c-overview")
    north = _chunk(ALPHA, "Northwind revenue was 30.", "c-north")
    south = _chunk(ALPHA, "Southwind revenue was 20.", "c-south")
    beta = _chunk(BETA, "Beta is outside the question.", "c-beta")
    follow = [
        {"objective": "Northwind results", "queries": ["Northwind"], "document_ids": None, "evidence_ids": None},
        {"objective": "Northwind results", "queries": ["Northwind"], "document_ids": None, "evidence_ids": None},
        {"objective": "Southwind results", "queries": ["Southwind"], "document_ids": [BETA.document_id], "evidence_ids": None},
        {"objective": "Get Beta Mills results", "queries": ["Beta Mills results"], "document_ids": None},
    ]
    script = [
        _plan(query="businesses"),
        _analysis([_finding("Alpha operates Northwind and Southwind.", "c-overview")], follow),
        _analysis([_finding("Northwind produced revenue.", "c-north")]),
        "Northwind produced revenue. [chunk:c-north] Southwind was also reported. [chunk:c-south]",
    ]
    result, transport = _run(
        "What did Alpha Industries report about its businesses?",
        [ALPHA, BETA],
        [overview, north, south, beta],
        script,
        [("Northwind", [_hit(north)]), ("Southwind", [_hit(south)]), ("businesses", [_hit(overview), _hit(beta)])],
    )
    users = _users(transport)
    assert [text for text in users if "Local objective: Northwind results" in text]
    assert not any("Local objective: Southwind results" in text for text in users)
    assert users.index(next(text for text in users if "Northwind results" in text)) > users.index(
        next(text for text in users if "Task: p1" in text)
    )
    statuses = [task["status"] for task in result.report["tasks"]]
    assert statuses.count("skipped_duplicate") == 1
    assert all("Get Beta Mills results" not in text for text in users)
    assert "outside the authorized scope" not in result.response.answer
    assert {event["reason"] for event in result.trace if event["event"] == "follow_up_rejected"} == {
        "documents_outside_assignment", "objective_outside_assignment",
    }
    assert result.report["incomplete"]["unresolved"] == []
    assert result.report["findings"]
    north_finding = next(item for item in result.report["findings"] if "Northwind" in item["claim"])
    evidence = north_finding["evidence"][0]
    assert evidence["ticker"] == "ALP"
    assert evidence["source_url"] == ALPHA.source_url
    assert evidence["document_id"] == ALPHA.document_id
    assert evidence["char_start"] == 0
    assert all(chunk.ticker == "ALP" for chunk in result.response.citations)


def test_depth_limit_blocks_the_follow_up_and_keeps_the_parent_finding():
    chunk = _chunk(ALPHA, "Alpha reported a cloud segment.", "c-alp")
    script = [
        _plan(),
        _analysis(
            [_finding("Alpha has a cloud segment.", "c-alp")],
            [{"objective": "Cloud revenue", "queries": ["cloud"], "document_ids": None, "evidence_ids": None}],
        ),
        "Alpha has a cloud segment. [chunk:c-alp]",
    ]
    result, transport = _run(
        "What did Alpha Industries report about pricing?",
        [ALPHA],
        [chunk],
        script,
        [("pricing", [_hit(chunk)]), ("cloud", [_hit(chunk)])],
        limits=_limits(max_depth=1),
    )
    assert len(transport.payloads) == 3
    assert any(task["status"] == "skipped_depth" for task in result.report["tasks"])
    # A pruned optional follow-up is informational: it neither makes coverage nor status partial.
    assert result.response.verification_status == "not_checked"
    assert result.report["coverage_status"] == "complete" and result.report["optional_follow_ups_not_run"] == 1
    assert result.response.citations[0].chunk_id == "c-alp"


def test_distinct_follow_ups_run_breadth_first_and_revise_the_local_answer():
    topics = ("overview", "first", "second", "deeper")
    chunks = [_chunk(ALPHA_2023 if topic == "deeper" else ALPHA, f"Alpha reported {topic} detail.", topic)
              for topic in topics]

    def follow(topic):
        filing = ALPHA_2023 if topic == "deeper" else ALPHA
        return {"objective": f"Find {topic} detail", "queries": [topic], "document_ids": [filing.document_id]}
    result, transport = _run(
        "What did Alpha Industries report in FY2023 and FY2024?",
        [ALPHA_2023, ALPHA],
        chunks,
        [
            _plan(query="overview"),
            {**_analysis([_finding("Initial provisional conclusion.", "E1")], [follow("first"), follow("second")]),
             "unresolved": ["Earlier unresolved detail."]},
            _analysis([{**_finding("New finding from the parent.", "E1", "E2"), "replaces": ["F1"]}],
                      [follow("deeper")]),
            _analysis([_finding("Latest comparison includes both sibling findings.", "E1", "E2")]),
            _analysis([_finding("Final detail was found.", "E1")]),
            "Final detail was found. [chunk:deeper]",
        ],
        [(topic, [_hit(chunk)]) for topic, chunk in zip(topics, chunks)],
        limits=_limits(max_depth=3),
    )
    assert [task["depth"] for task in result.report["tasks"]] == [1, 2, 2, 3]
    deeper = _users(transport)[-2]
    assert "New finding from the parent." in _users(transport)[3]
    assert "Latest comparison includes both sibling findings." in deeper
    assert result.report["tasks"][-1]["document_ids"] == [ALPHA_2023.document_id]
    assert "Initial provisional conclusion." not in deeper
    assert "Earlier unresolved detail." not in _users(transport)[-1]
    assert result.report["incomplete"]["unresolved"] == []
    assert len(result.report["findings"]) == 4
    assert [item["claim"] for item in result.report["local_answers"][0]["findings"]] == [
        "New finding from the parent.", "Latest comparison includes both sibling findings.", "Final detail was found.",
    ]
    assert "Initial provisional conclusion." not in _users(transport)[-1]
    assert result.response.citations[0].chunk_id == "deeper"


def test_hierarchical_aggregation_keeps_compact_conclusions_and_original_citations():
    marker = "UNIQUE_MARKER_END"
    beta_2023 = _filing("BET", 2023, BETA.company_name)
    filings = [ALPHA_2023, ALPHA, beta_2023, BETA]
    chunks = []
    for index, filing in enumerate(filings, 1):
        text = f"Support for finding {index}. " + ("A" * 400) + " " + marker
        chunks.append(_chunk(filing, text, f"c{index}"))
    summary = ("CONSOLIDATED_ONE records 1 in the first period and the requested figure of 31 in the second, "
               "conditional on a permit renewal, with ") + ("supporting context " * 44).strip()
    script = [
        _plan(query="support"),
        _analysis([
            _finding("ORIGINAL_1 with a peripheral figure of 999 and " + "additional background " * 475, "E1", "E2"),
            _finding("ORIGINAL_2: the other requested figure was 31, conditional on a permit renewal.", "E2"),
        ]),
        _analysis([_finding("ORIGINAL_3", "E1"), _finding("ORIGINAL_4", "E2")]),
        f"- {summary}. [chunk:E1] [E1, E2]\n- CONSOLIDATED_TWO. [chunk:E3] [chunk:E99]",
        "## Synthesis\n\nConsolidated result. [E1, E3]\n\n"
        '{"answer":"The uncited answer should not be selected.","findings":[]}',
    ]
    result, transport = _run(
        "What did Alpha Industries and Beta Mills report in FY2023 and FY2024?",
        filings,
        chunks,
        script,
        [("support", [_hit(chunk) for chunk in chunks])],
        limits=_limits(aggregate_threshold=2),
    )
    users = _users(transport)
    assert any(marker in text and "Stage:" not in text for text in users)
    assert "Original SEC excerpts for checking selected conclusions" in users[-1]
    batches = [text for text in users if "Stage: intermediate" in text]
    assert len(batches) == 1
    assert "[chunk:E1] [chunk:E2]" in batches[0] and "ORIGINAL_3" in batches[0]
    assert all(f"{ticker} FY{year}" in batches[0] for ticker in ("ALP", "BET") for year in (2023, 2024))
    assert len(summary.split()) > 80 and summary in users[-1]
    assert "ORIGINAL_1" not in users[-1]
    # Preserve the material figure in the conclusion and keep incidental numbers in the report.
    assert "requested figure of 31" in users[-1] and "999" not in users[-1] and "ORIGINAL_3" in users[-1]
    assert "conditional on a permit renewal" in users[-1]
    assert "CONSOLIDATED_TWO" not in users[-1]
    assert result.response.answer.startswith("## Synthesis\n\nConsolidated result.")
    assert "The uncited answer" not in result.response.answer
    assert "[chunk:c1] [chunk:c3]" in result.response.answer
    assert len(result.report["incomplete"]["removed_components"]) == 1
    assert len(result.report["findings"]) == 4
    assert {chunk.chunk_id for chunk in result.response.citations} == {"c1", "c3"}
    alias_events = {event["task_id"]: event["aliases"] for event in result.trace if event["event"] == "evidence_aliases"}
    assert alias_events["p2"]["E1"] == alias_events["agg-1-0"]["E3"] == alias_events["answer"]["E3"] == "c3"


def test_identical_text_from_two_filings_keeps_both_provenances():
    sentence = "The company depends on one foundry."
    alpha = _chunk(ALPHA, sentence, "c-alp")
    beta = _chunk(BETA, sentence, "c-bet")
    script = [
        _plan(),
        _analysis([
            _finding("The company depends on one foundry.", "c-alp"),
            _finding("The company depends on one foundry.", "c-alp"),
            _finding("The company depends on one foundry.", "c-bet"),
        ]),
        "Both filings use the same sentence. [chunk:c-alp] [chunk:c-bet]",
    ]
    result, _transport = _run(
        "How did Alpha Industries and Beta Mills describe pricing?",
        [ALPHA, BETA],
        [alpha, beta],
        script,
        [("pricing", [_hit(alpha), _hit(beta)])],
        limits=_limits(max_partitions=1),
    )
    assert len(result.report["findings"]) == 2
    companies = {item["evidence"][0]["ticker"] for item in result.report["findings"]}
    assert companies == {"ALP", "BET"}
    assert {chunk.chunk_id for chunk in result.response.citations} == {"c-alp", "c-bet"}
    assert result.response.verification_status == "not_checked"


def test_conflicting_findings_are_both_kept():
    alpha = _chunk(ALPHA, "Alpha reported material water risk.", "c-yes")
    other = _chunk(ALPHA, "Alpha reported no water scarcity.", "c-no")
    script = [
        _plan(query="water"),
        _analysis([
            _finding("Alpha faces material water risk.", "c-yes"),
            _finding("Alpha reported no water scarcity.", "c-no"),
        ]),
        "The filing both states water risk and denies scarcity. [chunk:c-yes] [chunk:c-no]",
    ]
    result, transport = _run(
        "What did Alpha Industries report about pricing?",
        [ALPHA],
        [alpha, other],
        script,
        [("water", [_hit(alpha), _hit(other)])],
    )
    synthesis = _users(transport)[-1]
    assert "material water risk" in synthesis
    assert "no water scarcity" in synthesis
    assert len(result.report["findings"]) == 2


def test_retrieval_miss_is_not_reported_as_absence():
    chunk = _chunk(ALPHA, "Alpha discussed unrelated machinery.", "c-alp")
    result, transport = _run(
        "What did Alpha Industries report about pricing?",
        [ALPHA],
        [chunk],
        [_plan(query="missingword")],
        [("missingword", [])],
    )
    assert len(transport.payloads) == 1
    answer = result.response.answer.lower()
    assert "not an exhaustive review" in answer
    assert "retrieval miss is not evidence" in answer
    assert "absent" not in answer
    assert "no company" not in answer
    assert result.response.verification_status == "unsupported"
    assert result.response.citations == []


def test_rejected_calculations_are_removed_before_synthesis_and_publication():
    current = _chunk(ALPHA, "Net interest income was 120.", "c-now")
    prior = _chunk(ALPHA, "The prior figure was 100.", "c-then")
    good = {
        "op": "subtract",
        "operands": [
            {"value": 120, "unit": "USD", "evidence_id": "chunk:E1"},
            {"value": 100, "unit": "USD", "evidence_id": "[chunk:E2]"},
        ],
        "result": 20,
        "result_unit": "USD",
    }
    bad = {**good, "result": 50}
    mismatched = {
        "op": "add",
        "operands": [
            {"value": 120, "unit": "USD", "evidence_id": "c-now"},
            {"value": 100, "unit": "percent", "evidence_id": "c-then"},
        ],
        "result": 220,
        "result_unit": "USD",
    }
    script = [
        _plan(query="interest"),
        _analysis([
            {**_finding("Income rose by 20 USD.", "c-now", "c-then"), "calculation": good},
            {**_finding("Income rose by 50 USD.", "c-now"), "calculation": bad},
            {**_finding("Combined value was 220 USD.", "c-now"), "calculation": mismatched},
        ]),
        "Income rose by 20 USD. [chunk:c-now] [chunk:c-then]\n"
        "Income rose by 50 USD. [chunk:c-now]",
    ]
    result, transport = _run(
        "What did Alpha Industries report?",
        [ALPHA],
        [current, prior],
        script,
        [("interest", [_hit(current), _hit(prior)])],
        limits=_limits(input_usd_per_million=3.3, output_usd_per_million=16.5),
    )
    assert "20 USD" in result.response.answer
    assert "50 USD" not in result.response.answer
    assert "50 USD" not in _users(transport)[-1]
    assert "220 USD" not in _users(transport)[-1]
    assert "omitted" in result.response.answer
    assert result.response.verification_status == "partial"
    assert {chunk.chunk_id for chunk in result.response.citations} >= {"c-now", "c-then"}
    report = result.report
    assert len(report["findings"]) == 1
    assert report["findings"][0]["calculation"]["operands"][1]["evidence_id"] == "c-then"
    expected = (report["input_tokens"] * 3.3 + report["output_tokens"] * 16.5) / 1_000_000
    assert report["approximate_cost_usd"] == round(expected, 6)


def test_invalid_citation_is_removed_and_the_valid_one_is_kept():
    chunk = _chunk(ALPHA, "Alpha grew.", "c-alp")
    other = _chunk(ALPHA, "Additional details from the filing.", "c-other")
    script = [
        _plan(),
        _analysis([_finding("Alpha grew.", "c-alp")]),
        "Alpha grew. [E1, E2] Ghost. [E2, E99]",
    ]
    result, _transport = _run(
        "What did Alpha Industries report about pricing?",
        [ALPHA],
        [chunk, other],
        script,
        [("pricing", [_hit(chunk), _hit(other)])],
    )
    assert [item.chunk_id for item in result.response.citations] == ["c-alp"]
    assert "c-other" in result.report["inspected_evidence_ids"]
    assert "Ghost" not in result.response.answer
    assert "E2" not in result.response.answer and "E99" not in result.response.answer
    assert result.response.strategy == "rlm"
    assert result.response.verification_status == "partial"
    assert result.response.citations[0].source_url == ALPHA.source_url


def test_provider_failure_preserves_earlier_findings():
    filings, chunks, pairs = _companies()
    script = [
        _plan(),
        _analysis([_finding("Alpha priced goods.", "c-alp")]),
        ProviderTransportError("aws_unavailable"),
        "Alpha priced goods. [chunk:c-alp]",
    ]
    result, _transport = _run(
        "How did Alpha Industries and Beta Mills describe pricing in 2024?",
        filings,
        chunks,
        script,
        pairs,
    )
    assert result.response.citations[0].chunk_id == "c-alp"
    assert "aws_unavailable" in result.report["errors"]
    assert "BET-2024" in result.report["incomplete"]["documents_not_analyzed"]
    assert result.response.verification_status == "partial"


def test_truncation_and_retryable_failures_recover_within_the_retry_cap():
    chunk = _chunk(ALPHA, "Alpha reported pricing.", "c-alp")
    truncated, transport = _run(
        "What did Alpha Industries report about pricing?",
        [ALPHA],
        [chunk],
        [("{", "max_tokens"), _plan(), _analysis([_finding("Alpha reported pricing.", "c-alp")]),
         "Alpha reported pricing. [chunk:c-alp]"],
        [("pricing", [_hit(chunk)])],
    )
    assert truncated.response.citations[0].chunk_id == "c-alp"
    assert any(event.get("stop_reason") == "max_tokens" for event in truncated.trace)
    assert truncated.report["provider_attempts"] == 4

    recovered, retry_transport = _run(
        "What did Alpha Industries report about pricing?",
        [ALPHA],
        [chunk],
        [_plan(), ProviderTransportError("aws_throttled", retryable=True),
         _analysis([_finding("Alpha reported pricing.", "c-alp")]),
         "Alpha reported pricing. [chunk:c-alp]"],
        [("pricing", [_hit(chunk)])],
    )
    assert recovered.report["errors"] == []
    assert any(event.get("error") == "aws_throttled" for event in recovered.trace)
    assert recovered.response.verification_status == "not_checked"
    assert len(retry_transport.payloads) == 4


def test_plan_failure_still_honors_a_named_company():
    alpha = _chunk(ALPHA, "Alpha reported pricing.", "c-alp")
    beta = _chunk(BETA, "Beta reported pricing.", "c-bet")
    result, _transport = _run(
        "What did Alpha Industries report about pricing?",
        [ALPHA, BETA],
        [alpha, beta],
        [ProviderTransportError("aws_timeout"), _analysis([_finding("Alpha reported pricing.", "c-alp")]),
         "Alpha reported pricing. [chunk:c-alp]"],
        [("pricing", [_hit(alpha), _hit(beta)])],
        limits=_limits(max_retries=0),
    )
    assert {filing["ticker"] for filing in result.report["scope"]["assigned_documents"]} == {"ALP"}
    assert result.response.citations[0].chunk_id == "c-alp"


def test_deadline_corpus_and_token_limits_return_incomplete_results():
    filings, chunks, pairs = _companies()
    clock = Clock()

    def advance(_payload):
        clock.now = 1000

    deadline, transport = _run(
        "What pricing did every company describe in 2024?",
        filings,
        chunks,
        [_plan(), "too late"],
        pairs,
        limits=_limits(deadline_seconds=10),
        clock=clock,
        on_send=advance,
    )
    assert deadline.report["incomplete"]["stopped_reason"] == "deadline"
    assert deadline.report["incomplete"]["documents_not_searched"]
    assert "Research stopped early: deadline." in deadline.response.answer
    assert transport.timeouts[0] <= 10

    corpus_limited, _transport = _run(
        "What did Alpha Industries report about pricing?",
        [ALPHA],
        [chunks[0]],
        [_plan()],
        pairs,
        limits=_limits(max_corpus_operations=0),
    )
    assert corpus_limited.report["incomplete"]["stopped_reason"] == "corpus_operation_limit"

    tokens, _transport = _run(
        "What did Alpha Industries report about pricing?",
        [ALPHA],
        [chunks[0]],
        [_plan(), "too many tokens"],
        pairs,
        limits=_limits(max_tokens=1),
    )
    assert tokens.report["incomplete"]["stopped_reason"] == "token_limit"
    assert tokens.report["total_tokens"] == 0
    assert tokens.report["provider_attempts"] == 0


def test_bm25_retrieval_delivers_the_matching_chunk():
    rare = _chunk(ALPHA, "Alpha disclosed xylophonequartz capacity in the plant.", "c-rare")
    other = _chunk(ALPHA, "Alpha discussed ordinary office leases.", "c-other")
    transport = ScriptedTransport([
        _plan(query="xylophonequartz"),
        _analysis([_finding("Alpha disclosed xylophonequartz capacity.", "c-rare")]),
        "Alpha disclosed xylophonequartz capacity. [chunk:c-rare]",
    ])
    corpus = CorpusView([ALPHA], [rare, other])
    result = run_research("What did Alpha Industries report?", corpus, transport, limits=_limits())
    assert result.response.citations[0].chunk_id == "c-rare"
    assert result.report["retrieval_mode"] == "injected"


def test_failed_report_write_keeps_the_result(tmp_path):
    chunk = _chunk(ALPHA, "Alpha reported pricing.", "c-alp")
    blocked = tmp_path / "blocked"
    blocked.write_text("not a directory")
    result, _transport = _run(
        "What did Alpha Industries report about pricing?",
        [ALPHA],
        [chunk],
        [_plan(), _analysis([_finding("Alpha reported pricing.", "c-alp")]),
         "Alpha reported pricing. [chunk:c-alp]"],
        [("pricing", [_hit(chunk)])],
        question_id="persist-check",
        report_path=str(blocked / "report.json"),
        trace_path=str(tmp_path / "trace.jsonl"),
    )
    assert result.response.citations[0].chunk_id == "c-alp"
    assert any(error.startswith("report_persist_failed") for error in result.report["errors"])
    assert (tmp_path / "trace.jsonl").is_file()
    assert result.report["question_id"] == "persist-check"


def test_canonical_corpus_view_matches_filing_provenance():
    pytest.importorskip("pyarrow")
    from pathlib import Path

    processed = Path(__file__).resolve().parents[2] / "data/processed/full-v1/chunks.parquet"
    if not processed.is_file():
        pytest.skip("Canonical processed corpus unavailable")

    class Silent:
        def search(self, query, top_k=10, filters=None):
            return []

    view = CorpusView.from_canonical(retriever=Silent())
    assert len(view.filings) == 75
    assert len(view.companies()) == 25
    assert len(view.chunks) == 24766
    sample = view.chunks[0]
    filing = view.filing(sample.document_id)
    assert filing is not None
    assert filing.source_url == sample.source_url
    assert sample.chunk_id in {chunk.chunk_id for chunk in view.chunks}


def test_evidence_is_interleaved_across_required_filings():
    alphas = [_chunk(ALPHA, f"Alpha passage {index} about pricing.", f"a{index}") for index in range(4)]
    beta = _chunk(BETA, "Beta passage about pricing.", "b0")
    hits = [_hit(chunk) for chunk in alphas] + [_hit(beta)]
    _result, transport = _run(
        "How did Alpha Industries and Beta Mills describe pricing?",
        [ALPHA, BETA],
        [*alphas, beta],
        [_plan(), _analysis([_finding("Both disclosed pricing.", "a0", "b0")]),
         "Both disclosed pricing. [chunk:a0] [chunk:b0]"],
        [("pricing", hits)],
        limits=_limits(passages_per_call=2, max_partitions=1),
    )
    investigation = next(text for text in _users(transport) if "Task:" in text)
    assert "Alpha passage 0" in investigation
    assert "Beta passage" in investigation
    assert "Alpha passage 1" not in investigation


def test_passage_relevant_to_several_queries_reaches_the_window():
    primary, drivers, rates, direct = [
        _chunk(ALPHA, text, ident)
        for text, ident in [
            ("A parent-only result.", "parent"),
            ("A segment driver.", "segment"),
            ("A rate table.", "rates"),
            ("The consolidated filing states the result and drivers.", "consolidated"),
        ]
    ]
    beta = _chunk(BETA, "Beta passage.", "beta")
    pairs = [
        (query, [_hit(first), _hit(direct), _hit(beta)])
        for query, first in [("primary", primary), ("drivers", drivers), ("rates", rates)]
    ]
    result, transport = _run(
        "How did Alpha Industries and Beta Mills describe results and drivers?",
        [ALPHA, BETA],
        [primary, drivers, rates, direct, beta],
        [_plan(queries=["primary", "drivers", "rates"]), _analysis([])],
        pairs,
        limits=_limits(max_partitions=1, passages_per_call=3),
    )
    assert result.report["tasks"][0]["evidence_ids"] == ["parent", "beta", "consolidated"]
    assert len(transport.payloads) == 2


def test_large_partition_batches_filings_and_promotes_exact_row_labels():
    filings, chunks, pairs = _companies()
    row = _chunk(ALPHA, "Reported price | | 10 | | 12 |", "c-row")
    result, transport = _run(
        "What pricing did every company describe in 2024?",
        filings,
        [*chunks, row],
        [
            _plan(queries=["pricing", "reported price"]),
            _analysis([_finding("Alpha reported 10.", "E1"), _finding("Beta reported 12.", "E2")]),
            _analysis([_finding("Gamma reported 14.", "E1")]),
            "Prices varied. [chunk:c-row] [chunk:c-bet] [chunk:c-gam]",
        ],
        pairs,
        limits=_limits(max_partitions=1, passages_per_call=2),
    )
    assert len(result.report["partitions"]) == 1
    assert [task["evidence_ids"] for task in result.report["tasks"]] == [["c-row", "c-bet"], ["c-gam"]]
    assert "Reported price | | 10" in _users(transport)[1]


def test_labeled_reread_can_fetch_adjacent_heading_inside_the_filing():
    heading = _chunk(ALPHA, "Consolidated statement\nUSD millions | 2024 | 2023", "heading")
    row = _chunk(ALPHA, "Operating income | 120 | 100", "row").model_copy(update={"chunk_index": 1})
    follow = {
        "objective": "Confirm reporting scope and column labels",
        "document_ids": [f"ALP FY2024 {ALPHA.document_id}"],
        "queries": [],
        "evidence_ids": ["[chunk:E1]", "chunk:E1", "E2", "chunk:heading"],
        "adjacent": "before",
    }
    result, transport = _run(
        "What did Alpha Industries report for operating income?",
        [ALPHA],
        [heading, row],
        [
            _plan(),
            _analysis([], [follow]),
            _analysis([_finding("Consolidated operating income was USD 120 million.", "heading", "row")]),
            "Consolidated operating income was USD 120 million. [chunk:heading] [chunk:row]",
        ],
        [("pricing", [_hit(row)])],
    )
    child = result.report["tasks"][1]
    assert child["document_ids"] == [ALPHA.document_id]
    assert child["reread_ids"] == ["row"]
    assert child["evidence_ids"] == ["heading", "row"]
    assert "USD millions | 2024 | 2023" in _users(transport)[2]
    assert result.report["corpus_operations"] == 2


def test_a_filing_the_budget_cannot_reach_is_recorded():
    alpha = _chunk(ALPHA, "Alpha reported pricing.", "c-alp")
    beta = _chunk(BETA, "Beta reported pricing.", "c-bet")
    result, _transport = _run(
        "How did Alpha Industries and Beta Mills describe pricing?",
        [ALPHA, BETA],
        [alpha, beta],
        [_plan(), _analysis([_finding("Alpha reported pricing.", "E1")]),
         "Alpha reported pricing. [chunk:E1]"],
        [("pricing", [_hit(alpha), _hit(beta)])],
        limits=_limits(max_corpus_operations=1, max_partitions=1),
    )
    assert result.report["incomplete"]["stopped_reason"] == "corpus_operation_limit"
    assert result.report["incomplete"]["documents_not_reached"] == ["BET-2024"]
    assert "ALP-2024" not in result.report["incomplete"]["documents_not_reached"]
    assert result.report["corpus_operations"] == 1
    assert result.response.citations[0].chunk_id == "c-alp"


@pytest.mark.parametrize("explicit", [True, False])
def test_only_explicit_sections_remain_binding_for_follow_ups(explicit):
    locked = resolve_scope(
        "What did Alpha Industries disclose in Item 1A?",
        _plan(section_ids=["item_7", "item_1a"]),
        [ALPHA],
        {"item_1a", "item_7"},
    )
    assert locked.section_ids == ("item_1a",)
    assert locked.explicit_section_ids == ("item_1a",)
    plural = resolve_scope("Limit Alpha Industries to Items 7 and 1A.", _plan(), [ALPHA], {"item_7", "item_1a"})
    assert plural.explicit_section_ids == ("item_7", "item_1a")

    unknown = resolve_scope(
        "What did Alpha Industries report in Item 99?" if explicit else "What did Alpha Industries report?",
        _plan(section_ids=["item_99"]),
        [ALPHA],
        set(),
    )
    assert unknown.section_ids == (("item_99",) if explicit else ())
    assert ("section item_99" in unknown.missing) is explicit

    risk = _chunk(ALPHA, "Alpha risk factor detail.", "c-risk", section_id="item_1a")
    discussion = _chunk(ALPHA, "Alpha pricing discussion in management.", "c-mdna", section_id="item_7")
    follow = {
        "objective": "Find the primary disclosure",
        "queries": ["risk"],
        "section_ids": ["item_7"] if explicit else None,
    }
    child_id = "c-risk" if explicit else "c-mdna"
    result, transport = _run(
        "What did Alpha Industries report about pricing?" + (" Limit to Item 1A." if explicit else ""),
        [ALPHA],
        [risk, discussion],
        [
            _plan(query="pricing", section_ids=["item_1a"]),
            _analysis([_finding("Alpha disclosed a risk.", "c-risk")], [follow]),
            _analysis([_finding("Follow-up disclosure.", "E1")]),
            f"Follow-up disclosure. [chunk:{child_id}]",
        ],
        [("pricing", [_hit(discussion), _hit(risk)]), ("risk", [_hit(discussion), _hit(risk)])],
    )
    assert result.report["scope"]["section_ids"] == ["item_1a"]
    initial, child_prompt = _users(transport)[1:3]
    assert ("Alpha pricing discussion" in initial) is not explicit
    assert ("Alpha pricing discussion" in child_prompt) is not explicit
    child = next(task for task in result.report["tasks"] if task["parent_id"] == "p1" and task["status"] == "completed")
    assert child["section_ids"] == (["item_1a"] if explicit else [])
    assert child["evidence_ids"][0] == child_id


def test_already_compact_company_findings_skip_aggregation():
    delta = _filing("DEL", 2024, "Delta Stores Inc.")
    filings = [ALPHA, BETA, GAMMA, delta]
    chunks = [
        _chunk(ALPHA, "Alpha repurchased shares.", "c-alp"),
        _chunk(BETA, "Beta repurchased shares.", "c-bet"),
        _chunk(GAMMA, "Gamma repurchased shares.", "c-gam"),
        _chunk(delta, "Delta repurchased shares.", "c-del"),
    ]
    result, transport = _run(
        "What did Alpha Industries, Beta Mills, Gamma Foods, and Delta Stores report?",
        filings,
        chunks,
        [
            _plan(query="repurchase"),
            _analysis([
                _finding("Alpha repurchased.", "c-alp"),
                _finding("Beta repurchased.", "c-bet"),
                _finding("Gamma repurchased.", "c-gam"),
                _finding("Delta repurchased.", "c-del"),
            ]),
            "They differ. [chunk:c-alp] [chunk:c-gam]",
        ],
        [("repurchase", [_hit(chunk) for chunk in chunks])],
        limits=_limits(max_partitions=1, aggregate_threshold=2),
    )
    assert len(transport.payloads) == 3
    assert "Stage: final" in _users(transport)[-1]
    claims = [item["claim"] for item in result.report["findings"]]
    assert claims == [
        "Alpha repurchased.",
        "Beta repurchased.",
        "Gamma repurchased.",
        "Delta repurchased.",
    ]


def test_optional_work_leaves_a_final_truncation_retry():
    chunk = _chunk(ALPHA, "Alpha reported a new pricing program.", "c-alp")
    follow = {"objective": "Reconcile additional details", "queries": ["details"]}
    findings = [_finding(claim, "E1") for claim in (
        "Main finding", "Second detail", "Third detail", "Peripheral detail",
    )]
    result, transport = _run(
        "What did Alpha Industries report about pricing?",
        [ALPHA],
        [chunk],
        [_plan(), _analysis(findings, [follow]), ("Truncated answer", "max_tokens"),
         "Alpha reported a pricing program. [chunk:E1]\n\n"
         "| Source or group | Supported conclusion |\n| --- | --- |\n"
         "| Alpha | Described a new program. [chunk:E1] |"],
        [("pricing", [_hit(chunk)])],
        limits=_limits(max_provider_attempts=4, aggregate_threshold=2),
    )
    stages = [event["stage"] for event in result.trace if event["event"] == "provider"]
    assert stages == ["plan", "investigate", "answer", "answer"]
    assert "Peripheral detail" in _users(transport)[-1]
    first, retry = transport.payloads[-2:]
    assert "one set of comparisons" in first["system"][0]["text"]
    assert "single table" in retry["system"][0]["text"]
    assert "one cited lead paragraph and one table only" in _users(transport)[-1]
    assert retry["inferenceConfig"]["maxTokens"] == first["inferenceConfig"]["maxTokens"]
    assert len(result.report["findings"]) == 4
    assert result.response.answer.startswith("Alpha reported a pricing program. [chunk:c-alp]")
    assert "| Alpha | Described a new program. [chunk:c-alp] |" in result.response.answer
    assert result.report["synthesis"]["status"] == "complete"
    assert result.report["incomplete"]["stopped_reason"] == "synthesis_reserved"


def test_unsupported_statements_are_removed_and_reported():
    chunk = _chunk(ALPHA, "Alpha grew.", "c-alp")
    result, _transport = _run(
        "What did Alpha Industries report about pricing?",
        [ALPHA],
        [chunk],
        [
            _plan(),
            _analysis([_finding("Alpha grew and vanished.", "c-alp", "missing-id"),
                       _finding("Alpha grew.", "c-alp")]),
            "Ghost claim only. [chunk:not-real]\nAlpha grew. [chunk:c-alp]",
        ],
        [("pricing", [_hit(chunk)])],
    )
    assert "Ghost claim" not in result.response.answer
    assert "not-real" not in result.response.answer
    assert "Alpha grew." in result.response.answer
    assert result.response.verification_status == "partial"
    assert result.report["incomplete"]["removed_components"]
    assert [finding["claim"] for finding in result.report["findings"]] == ["Alpha grew."]


def test_publisher_removes_uncited_table_rows_without_appending_findings():
    chunk = _chunk(ALPHA, "Alpha's price rose from 10 to 20 as demand increased.", "c-alp")
    result, _transport = _run(
        "How did Alpha Industries' price change and why?",
        [ALPHA],
        [chunk],
        [
            _plan(),
            _analysis([_finding("Alpha's price rose from 10 to 20.", "E1")]),
            "## Comparison\n\n| Company | From | To |\n| --- | --- | --- |\n"
            "| Alpha | 10 | 20 |\n\n## Reason\n\nDemand increased.\n[E1]",
        ],
        [("pricing", [_hit(chunk)])],
    )
    assert all(text not in result.response.answer for text in ("## Comparison", "| Company |", "| Alpha |"))
    assert "Demand increased. [chunk:c-alp]" in result.response.answer
    assert "Alpha's price rose from 10 to 20." not in result.response.answer
    assert result.report["findings"][0]["claim"] == "Alpha's price rose from 10 to 20."
    assert result.report["incomplete"]["removed_components"] == ["| Alpha | 10 | 20 |"]


def test_token_overrun_is_reported_and_the_finding_is_kept():
    chunk = _chunk(ALPHA, "Alpha reported pricing.", "c-alp")
    analysis = json.dumps(_analysis([_finding("Alpha reported pricing.", "c-alp")]))
    result, _transport = _run(
        "What did Alpha Industries report about pricing?",
        [ALPHA],
        [chunk],
        [_plan(), (analysis, "end_turn", 90_000, 5)],
        [("pricing", [_hit(chunk)])],
        limits=_limits(max_tokens=50_000),
    )
    assert result.report["token_overrun"] is True
    assert result.report["incomplete"]["stopped_reason"] == "token_limit"
    assert result.response.citations[0].chunk_id == "c-alp"
    assert "Alpha reported pricing." in result.response.answer


def test_report_stores_the_answer_and_the_trace_is_sanitized():
    chunk = _chunk(ALPHA, "Alpha grew.", "c-alp")
    secret_plan = {
        "stopReason": "end_turn",
        "output": {"message": {"content": [
            {"reasoningContent": {"text": "HIDDEN-REASONING"}},
            {"text": json.dumps(_plan())},
        ]}},
        "usage": {"inputTokens": 10, "outputTokens": 5},
    }
    result, _transport = _run(
        "What did Alpha Industries report about pricing?",
        [ALPHA],
        [chunk],
        [
            secret_plan,
            _analysis([_finding("Alpha grew.", "c-alp")]),
            "Alpha grew. [chunk:c-alp]\nAuthorization: Bearer SECRETTOKEN",
        ],
        [("pricing", [_hit(chunk)])],
    )
    blob = json.dumps(result.trace)
    assert "HIDDEN-REASONING" not in blob
    assert "SECRETTOKEN" not in blob
    assert "[redacted]" in blob
    assert result.report["answer"] == result.response.answer
    assert "Alpha grew." in result.report["answer"]
    requests = [event.get("request", {}) for event in result.trace if event.get("event") == "provider"]
    assert any("Alpha Industries" in request.get("user", "") for request in requests)


def test_empty_question_is_rejected():
    with pytest.raises(ValueError):
        run_research("  ", CorpusView([ALPHA], [_chunk(ALPHA, "Alpha.", "c-alp")], retriever=MapRetriever([])),
                     ScriptedTransport([]))


class Clock:
    def __init__(self):
        self.now = 0.0

    def __call__(self):
        return self.now


def _require_canonical_corpus():
    """Skip (as the other canonical-corpus tests do) when full-v1 is not on disk, e.g. in CI."""
    from pathlib import Path

    processed = Path(__file__).resolve().parents[2] / "data/processed/full-v1"
    if not ((processed / "chunks.parquet").is_file() and (processed / "sections.parquet").is_file()):
        pytest.skip("Canonical processed corpus unavailable")


def test_all_canonical_filings_are_analyzed_before_optional_work():
    _require_canonical_corpus()
    corpus = CorpusView.from_canonical()
    initial = _analysis([], [{"objective": "Investigate other evidence", "queries": ["other evidence"]}])
    transport = ScriptedTransport([_plan("operations", queries=["operations", "business", "operating income"]), *([initial] * 25)])
    result = run_research(
        "What did all companies report across fiscal 2022–2024?",
        corpus, transport,
        limits=_limits(
            max_partitions=25, max_provider_attempts=28, max_corpus_operations=75,
            max_tokens=200_000, passages_per_call=3, max_retries=0,
        ),
    )
    coverage = result.report["coverage"]
    assert len(coverage["assigned_documents"]) == 75
    assert set(coverage["assigned_documents"]) == set(coverage["searched_documents"]) == set(coverage["analyzed_documents"])
    assert coverage["distinct_chunks_analyzed"] == 75
    assert coverage["eligible_chunks"] == 24_766
    assert result.report["corpus_operations"] == 75
    assert result.report["provider_attempts"] == 26
    assert result.report["incomplete"]["documents_not_analyzed"] == []
    assert result.report["verification_status"] == "unsupported"


def test_deadline_reserve_leaves_time_for_a_failed_synthesis_attempt_and_retry():
    sourcing = _chunk(ALPHA, "Alpha reported on suppliers.", "c-sourcing")
    extra = _chunk(ALPHA, "Alpha uses two suppliers.", "c-extra")
    initial = _analysis(
        [_finding("Alpha uses suppliers.", "E1")],
        [{"objective": "Supplier count", "queries": ["count"]}, {"objective": "Other facts", "queries": ["extra"]}],
    )
    replies = [
        _plan(), initial, _analysis([_finding("Alpha uses two suppliers.", "E1")]),
        ProviderTransportError("aws_timeout", retryable=True),
        "Alpha uses two suppliers. [chunk:c-extra]",
    ]
    clock = Clock()

    def elapse(payload):
        if "Stage: final answer" in payload["messages"][0]["content"][0]["text"] and len(transport.payloads) == 5:
            return
        clock.now += min(transport.timeouts[-1], 8) if len(transport.payloads) < 3 else transport.timeouts[-1]

    transport = ScriptedTransport(replies, on_send=elapse)
    corpus = CorpusView([ALPHA], [sourcing, extra], retriever=MapRetriever([
        ("pricing", [_hit(sourcing)]), ("count", [_hit(extra)]),
    ]))
    result = run_research(
        "What did Alpha Industries disclose about its suppliers?",
        corpus, transport, limits=_limits(deadline_seconds=36, request_timeout_seconds=10), clock=clock,
    )
    assert len(transport.payloads) == 5
    assert result.report["provider_attempts"] == 5
    assert result.report["unknown_usage_attempts"] == 1
    assert result.report["unknown_usage_reserved_tokens"] > 2500
    assert result.report["total_tokens"] == 60
    assert clock.now < 36
    assert result.response.citations[0].chunk_id == "c-extra"


def test_truncated_text_survives_a_failed_retry_and_excludes_incomplete_claims():
    chunk = _chunk(ALPHA, "Alpha reported water access risk.", "c-alp")
    result, _ = _run(
        "What risks did Alpha Industries disclose?",
        [ALPHA], [chunk],
        [
            _plan(),
            _analysis([_finding("Alpha reported water access risk.", "E1")]),
            ("## Summary\n\nAlpha disclosed water access risk. [chunk:E1]\n"
             "Unsupported detail. [chunk:E77]\nSeparately supported disclosure. [chunk:E1] Unfinished fragment with [chunk:E1", "max_tokens"),
            ProviderTransportError("aws_timeout", retryable=True),
        ],
        [("pricing", [_hit(chunk)])],
    )
    assert result.report["provider_attempts"] == 4
    assert result.report["synthesis"]["status"] == "recovered"
    assert result.response.verification_status == "partial"
    assert "Partial answer recovered" in result.response.answer
    assert "Alpha disclosed water access risk. [chunk:c-alp]" in result.response.answer
    assert "Separately supported disclosure. [chunk:c-alp]" in result.response.answer
    assert "Unsupported detail" not in result.response.answer
    assert "Unfinished fragment" not in result.response.answer
    assert any("Unfinished fragment" in event.get("response_text", "") for event in result.trace)


def test_exhausted_retries_publish_a_bounded_partial_answer_and_keep_research():
    chunk = _chunk(ALPHA, "Alpha reported water access risk.", "c-alp")
    findings = [_finding(f"Local conclusion {index} about water access risk.", "E1") for index in range(20)]
    result, _ = _run(
        "What risks did Alpha Industries disclose?",
        [ALPHA], [chunk],
        [_plan(), _analysis(findings), ProviderTransportError("aws_timeout", retryable=True),
         ProviderTransportError("aws_timeout", retryable=True)],
        [("pricing", [_hit(chunk)])],
        limits=_limits(max_provider_attempts=4),
    )
    assert result.report["provider_attempts"] == 4
    assert result.report["unknown_usage_attempts"] == 2
    assert result.report["errors"] == ["aws_timeout"]
    assert len(result.report["findings"]) == 20
    assert result.report["synthesis"]["status"] == "fallback"
    assert result.response.answer.count("- Local conclusion") == 4
    assert len(result.response.answer) < 2800
    assert result.response.verification_status == "partial"


def test_saved_research_resolves_canonical_passages_without_retrieval(tmp_path):
    chunk = _chunk(ALPHA, "Alpha reported water access risk.", "c-alp")
    report, trace = tmp_path / "report.json", tmp_path / "trace.jsonl"
    _run(
        "What risks did Alpha Industries disclose?",
        [ALPHA], [chunk],
        [_plan(), _analysis([_finding("Alpha reported water access risk.", "E1")]), "Water access was a risk. [chunk:E1]"],
        [("pricing", [_hit(chunk)])],
        report_path=report, trace_path=trace,
    )
    saved = json.loads(report.read_text())
    saved["findings"].append({
        "claim": "Unavailable source.",
        "evidence": [{**saved["findings"][0]["evidence"][0], "chunk_id": "missing"}],
    })
    report.write_text(json.dumps(saved))
    original, original_trace = report.read_bytes(), trace.read_bytes()
    corpus = CorpusView([ALPHA], [chunk])
    transport = ScriptedTransport(["The company reported water access risk. [chunk:E1]"])
    live_path = tmp_path / "new-report.json"
    replay = replay_synthesis(report, trace, corpus, transport=transport, limits=_limits(), output_report=live_path)
    assert replay.report["replay"]["mode"] == "new_synthesis"
    assert replay.report["replay"]["source_provider_attempts"] == 3
    assert replay.report["provider_attempts"] == 1
    assert replay.report["corpus_operations"] == 0
    assert corpus._retriever is None
    assert replay.response.question == saved["question"]
    assert replay.response.citations == [chunk]
    assert chunk.text in _users(transport)[0]
    assert "Unavailable source" not in _users(transport)[0]
    assert live_path.is_file()
    assert report.read_bytes() == original and trace.read_bytes() == original_trace
    with pytest.raises(ValueError, match="distinct paths"):
        replay_synthesis(report, trace, corpus, output_report=trace)


def test_real_archived_truncation_recovers_cited_text_without_a_paid_call():
    archive = Path(__file__).resolve().parents[2] / ".rlm-runs/corpus-q1"
    if not (archive / "trace.jsonl").is_file():
        pytest.skip("Private corpus-q1 archive is not present")
    result = replay_synthesis(archive / "report.json", archive / "trace.jsonl", CorpusView.from_canonical())
    assert result.report["synthesis"]["status"] == "recovered"
    assert result.response.verification_status == "partial"
    assert result.report["provider_attempts"] == result.report["corpus_operations"] == 0
    assert len(result.report["findings"]) == 307
    assert len(result.response.citations) == 116
    assert len({chunk.ticker for chunk in result.response.citations}) == 25
    assert result.report["coverage"]["distinct_chunks_analyzed"] == 372
    assert result.report["coverage"]["eligible_chunks"] == 24_766
    assert 1000 < len(result.response.answer.split()) < 2300
    assert "and explicitly\n" not in result.response.answer


def test_only_canonical_passage_text_can_enter_research_context():
    chunk = _chunk(ALPHA, "Alpha described ordinary production costs.", "c-alp")
    substituted = chunk.model_copy(update={"text": "Alpha reported a new risk."})
    result, transport = _run(
        "What risks did Alpha Industries disclose?",
        [ALPHA], [chunk], [_plan()],
        [("pricing", [_hit(substituted)])],
    )
    assert len(transport.payloads) == 1
    assert result.report["coverage"]["analyzed_documents"] == []
    assert result.response.citations == []
    assert result.response.verification_status == "unsupported"


def test_truncated_aggregation_keeps_complete_cited_bullets_and_unsummarized_period():
    old = _chunk(ALPHA_2023, "Alpha reported input constraints in 2023.", "older")
    new = _chunk(ALPHA, "Alpha introduced more suppliers in 2024.", "newer")
    result, transport = _run(
        "How did Alpha Industries compare FY2023 with FY2024?",
        [ALPHA_2023, ALPHA], [old, new],
        [
            _plan(), _analysis([
                _finding("There is only incidental detail about FY2023 constraints. " + "narrative context " * 575, "E1"),
                _finding("The FY2023 filing repeated that input constraints occurred for the business.", "E1"),
                _finding("The FY2024 filing describes using more suppliers to manage risk.", "E2"),
            ]),
            ("- Alpha reported input constraints in FY2023. [chunk:E1]\n"
             "- FY2024 claims that the response never completed [chunk:E2]", "max_tokens"),
            "Alpha reported FY2023 constraints and a wider supplier base in FY2024. [chunk:E1] [chunk:E2]",
        ],
        [("pricing", [_hit(old), _hit(new)])],
        limits=_limits(aggregate_threshold=2, max_provider_attempts=4, max_retries=0),
    )
    final_request = _users(transport)[-1]
    assert "only incidental detail" not in final_request
    assert "using more suppliers to manage risk" in final_request
    assert "response never completed" not in final_request
    assert len(transport.payloads) == 4
    agg = next(event for event in result.trace if event["event"] == "aggregation_input")
    assert (agg["status"], agg["summary_findings"], agg["replaced_findings"]) == ("recovered", 1, 2)
    assert [chunk.chunk_id for chunk in result.response.citations] == ["older", "newer"]


def test_gate1_archive_reproduces_all_six_failures_and_recovers_cited_lines():
    archive = Path(__file__).resolve().parents[2] / ".rlm-runs/gate1-20261201T002121Z-yRSmC3.tar.gz"
    if not archive.is_file():
        pytest.skip("Private Gate 1 archive is not present")
    with tarfile.open(archive) as bundle:
        root = archive.name.removesuffix(".tar.gz")
        report = json.load(bundle.extractfile(f"{root}/report.json"))
        events = [json.loads(line) for line in bundle.extractfile(f"{root}/trace.jsonl")]
    replies = [event for event in events if event["event"] == "provider"]
    assert len(replies) == 6
    budget = Budget(ResourceLimits(**report["limits"]))
    transport = ScriptedTransport([
        (e["response_text"], e["stop_reason"], e["input_tokens"], e["output_tokens"]) for e in replies
    ])
    client = JsonClient(transport, report["model_name"])
    trace = []

    def args(event):
        request = event["request"]
        return dict(
            stage=event["stage"], task_id=event["task_id"], system=request["system"], user=request["user"],
            max_output_tokens=request["max_tokens"], trace=trace, budget=budget,
        )

    assert [client.complete_json(**args(e), retries=0) for e in replies[:4]] == [None] * 4
    assert client.complete_text(**args(replies[4]), retries=1).truncated
    assert [e["accepted"] for e in trace] == [False] * 6
    assert [e["stop_reason"] for e in trace] == ["max_tokens"] * 2 + ["end_turn"] * 2 + ["max_tokens"] * 2
    assert budget.input_tokens + budget.output_tokens == 42_853

    corpus = CorpusView.from_canonical()
    aliases_by_task = {e["task_id"]: e["aliases"] for e in events if e["event"] == "evidence_aliases"}
    recovered = []
    for event in replies[:4]:
        aliases = aliases_by_task[event["task_id"]]
        allowed = {ident: corpus.get_chunk(ident) for ident in aliases.values()}
        draft = TextCompletion(event["response_text"], truncated=event["stop_reason"] == "max_tokens")
        findings, problems = _consolidated_findings(draft, allowed, aliases)
        assert not problems
        assert all(chunk == corpus.get_chunk(chunk.chunk_id) for f in findings for chunk in f.evidence)
        recovered.append(len(findings))
    # Long archival prose may contain uncited claims. The line reader only keeps fully cited units.
    assert recovered == [2, 0, 9, 1]


def test_estimate_mismatch_remains_accounting_and_does_not_mark_research_partial():
    chunk = _chunk(ALPHA, "Alpha outlined its pricing policy.", "c-alp")
    result, _ = _run(
        "What did Alpha Industries disclose about pricing?",
        [ALPHA], [chunk],
        [(json.dumps(_plan()), "end_turn", 2000, 30),
         _analysis([_finding("Alpha outlined its pricing policy.", "E1")]),
         "Alpha outlined its pricing policy. [chunk:E1]"],
        [("pricing", [_hit(chunk)])],
    )
    assert result.report["input_estimate_exceeded_attempts"] == 1
    assert result.report["output_cap_exceeded_attempts"] == 0
    assert result.report["unknown_usage_attempts"] == 0
    assert result.report["token_overrun"] is False
    assert result.report["incomplete"]["unresolved"] == []
    assert result.response.verification_status == "not_checked"


@pytest.fixture(scope="module")
def gate2_corpus():
    _require_canonical_corpus()
    return CorpusView.from_canonical()


@pytest.mark.parametrize("case, suffix", [
    ("nii", "20261201T010039Z-Q2M2BG"),
    ("exclusivity", "20261201T010215Z-CYmGNR"),
    ("repurchase", "20261201T010311Z-O9XCVy"),
])
def test_gate2_archived_evidence_reaches_final_prompt_without_known_information_losses(case, suffix, gate2_corpus,
                                                                                    monkeypatch):
    stem = f"gate2-{case}-{suffix}"
    path = Path(__file__).resolve().parents[2] / ".rlm-runs" / f"{stem}.tar.gz"
    if not path.is_file():
        pytest.skip("Private Gate 2 archive is not present")
    with tarfile.open(path) as bundle:
        report = json.load(bundle.extractfile(f"{stem}/report.json"))
        events = [json.loads(line) for line in bundle.extractfile(f"{stem}/trace.jsonl")]
    replies = [event for event in events if event["event"] == "provider"]
    assert all(e["accepted"] and e["stop_reason"] == "end_turn" for e in replies)
    recorded_hits = {
        (e["query"], e["document_id"], tuple(sorted(e["section_ids"]))): e["hit_ids"]
        for e in events if e["event"] == "retrieval"
    }

    class RecordedRankings:
        def search(self, query, top_k, filters):
            # Archived runs predate widening, so an unrecorded unfiltered search returns nothing.
            ids = recorded_hits.get((query, filters.document_ids[0], tuple(sorted(filters.section_ids or ()))), [])
            return [_hit(gate2_corpus.get_chunk(ident)) for ident in ids[:top_k]]

    monkeypatch.setattr(gate2_corpus, "_retriever", RecordedRankings())
    first_replies = [
        (e["response_text"], e["stop_reason"], e["input_tokens"], e["output_tokens"])
        for e in replies if e["stage"] in {"plan", "investigate"}
    ]
    archive_answer = replies[-1]["request"]["user"]
    if case == "exclusivity":
        assignments = {p["partition_id"]: p["document_ids"][0] for p in report["partitions"]}
        # The initial replies only proposed outside-assignment work. Exercise the corrected
        # request contract with two scripted local requests and canonical hits from the search probe.
        probes = [
            ("item_7", "biosimilar entrants share loss launches product sales competition", "55e40390844fdf2551f01be8",
             "Recorded local follow-up supplies the Stelara evidence."),
            ("item_1", "basic product patent expiration year by geography", "76be665bbc5cb657f05d8d9f",
             "Recorded local follow-up supplies the Ibrance evidence."),
        ]
        for index, (section, query, chunk_id, claim) in enumerate(probes, 1):
            document = assignments[f"p{index}"]
            assert gate2_corpus.get_chunk(chunk_id).document_id == document
            assert chunk_id not in report["inspected_evidence_ids"]
            recorded_hits[query, document, (section,)] = [chunk_id]
            initial = parse_json_object(first_replies[index][0])
            initial["follow_ups"] = [{"objective": claim, "queries": [query], "section_ids": [section],
                                      "document_ids": [document]}]
            first_replies[index] = json.dumps(initial), *first_replies[index][1:]
            first_replies.append(_analysis([_finding(claim, "E1")]))

    transport = ScriptedTransport([*first_replies, "A reported fact. [chunk:E1]"])
    result = run_research(report["question"], gate2_corpus, transport, limits=ResourceLimits(**report["limits"]))
    new_events = [e for e in result.trace if e["event"] == "provider"]
    assert all(e["accepted"] for e in new_events)
    assert [e for e in new_events if e["stage"] == "aggregate"] == []
    assert result.report["token_overrun"] is False
    assert result.report["input_estimate_exceeded_attempts"] >= 1
    assert result.report["unknown_usage_attempts"] == 0
    final_prompt = new_events[-1]["request"]["user"]
    assert report["question"] in final_prompt
    for task in result.report["tasks"]:
        if task["depth"] != 1:
            continue
        tickers = {gate2_corpus.filing(doc).ticker for doc in task["document_ids"]}
        assert task["objective"].startswith(f"Determine what the assigned filings for {next(iter(tickers))} establish")
        assert "The root combines this contribution" in task["objective"]

    if case == "nii":
        parent = report["tasks"][1]["findings"]
        rationale = next(f["claim"] for f in parent if "partially offset by higher interest expense" in f["claim"])
        assert rationale not in archive_answer and rationale in final_prompt
        assert "$12.882 billion" in final_prompt
        bac, gs = final_prompt.split("### Sources: BAC\n", 1)[1].split("### Sources: GS\n", 1)
        assert "[BAC FY2024 item_7]" in bac and "$841 million" in bac
        assert "Federal Reserve and other banks" not in gs.split("Original SEC excerpts", 1)[0]
    if case == "exclusivity":
        assert all(word not in archive_answer for word in ("Ibrance", "Stelara"))
        assert "supplies the Ibrance evidence" in final_prompt
        assert "supplies the Stelara evidence" in final_prompt
        # Two probe follow-ups, plus one unfiltered widening search for each of the two filings.
        assert result.report["corpus_operations"] == report["corpus_operations"] + 4
        assert sum(task["depth"] == 2 and task["status"] == "completed" for task in result.report["tasks"]) == 2
    if case == "repurchase":
        assert "cash flows improve" in final_prompt and "$7.2 billion" in final_prompt
        assert "for tax purposes on behalf of employees" in final_prompt
        assert "ongoing operations" in final_prompt


@pytest.mark.parametrize("case, suffix", [
    ("nii", "20261201T012632Z-xHYXza"),
    ("exclusivity", "20261201T012814Z-L7dSAj"),
    ("repurchase", "20261201T012954Z-6fZLVa"),
])
def test_gate2_round_two_replay_preserves_supported_evidence_and_stops_unproductive_repeats(
    case, suffix, gate2_corpus, monkeypatch,
):
    stem = f"gate2-{case}-r2-{suffix}"
    path = Path(__file__).resolve().parents[2] / ".rlm-runs" / f"{stem}.tar.gz"
    if not path.is_file():
        pytest.skip("Private Gate 2 round two archive is not present")
    with tarfile.open(path) as bundle:
        report = json.load(bundle.extractfile(f"{stem}/report.json"))
        events = [json.loads(line) for line in bundle.extractfile(f"{stem}/trace.jsonl")]
    ranks = {
        (e["query"], e["document_id"], tuple(sorted(e["section_ids"]))): e["hit_ids"]
        for e in events if e["event"] == "retrieval"
    }

    class RecordedRankings:
        def search(self, query, top_k, filters):
            ids = ranks.get((query, filters.document_ids[0], tuple(sorted(filters.section_ids or ()))), [])
            return [_hit(gate2_corpus.get_chunk(ident)) for ident in ids[:top_k]]

    monkeypatch.setattr(gate2_corpus, "_retriever", RecordedRankings())
    recorded_calls = [event for event in events if event["event"] == "provider"]
    investigation_replies = [
        (e["response_text"], e["stop_reason"], e["input_tokens"], e["output_tokens"])
        for e in recorded_calls if e["stage"] != "answer" and e["task_id"] != "p1.1.2"
    ]
    # Inspect what reaches synthesis. Replaying the old answer would hard-code its semantic errors.
    transport = ScriptedTransport([*investigation_replies, "A reported fact. [chunk:E1]"])
    result = run_research(report["question"], gate2_corpus, transport, limits=ResourceLimits(**report["limits"]))
    final = next(e for e in result.trace if e["event"] == "provider" and e["stage"] == "answer")
    prompt = final["request"]["user"]
    aliases = next(e["aliases"] for e in result.trace if e["event"] == "evidence_aliases" and e["stage"] == "answer")
    assert all(e["stop_reason"] == "end_turn" and e["accepted"] for e in result.trace if e["event"] == "provider")

    if case == "nii":
        parent_id, child_id = "11d9de56b22670609c5f649c", "fb425dc9b8d4f4fc99525c0b"
        child = next(e for e in recorded_calls if e["task_id"] == "p2.2")
        assert parse_json_object(child["response_text"])["findings"][0]["replaces"] == ["F2"]
        assert {parent_id, child_id} <= set(aliases.values())
        assert "The increase in interest income primarily related to trading assets and investments" in prompt
        assert "other interest-bearing liabilities (reflecting the impact of higher average interest rates)" in prompt
    if case == "exclusivity":
        assert "Ibrance" in prompt and "STELARA" in prompt
        assert {"76be665bbc5cb657f05d8d9f", "948736e02a0a19ec34c0ff19", "55e40390844fdf2551f01be8"} <= set(aliases.values())
        assert all(t["status"] == "completed" for t in result.report["tasks"] if t["task_id"] in {"p1.1", "p2.3"})
    if case == "repurchase":
        assert "631 million shares" in report["answer"]
        assert "631 million shares" not in prompt
        assert "draft claim withheld" in prompt and "reports dollar amounts rather than share counts" in prompt
        assert "Restricted stock unit withholdings" in prompt
        assert "Link a cause or funding source to a specific event or transaction only when the filing makes that link" in final["request"]["system"]
        initial = next(e for e in transport.payloads[1:] if "Task: p1\n" in e["messages"][0]["content"][0]["text"])
        assert "only when the evidence makes that connection" in initial["system"][0]["text"]
        assert "without inferring a reason from their size" in initial["system"][0]["text"]
        assert any(t["task_id"] == "p1.1.2" and t["status"] == "skipped_no_progress" for t in result.report["tasks"])
        assert "between the May 2024 $110 billion authorization and any prior authorization program is not disclosed" in prompt
        assert "E3 reports dollar amounts" not in prompt
        assert any("Remaining authorization amount" in gap for gap in result.report["incomplete"]["unresolved"])
        assert result.report["corpus_operations"] == 9 and result.report["provider_attempts"] == 5


def test_fallback_keeps_uncertainty_without_repeating_flagged_assertion():
    chunk = _chunk(ALPHA, "Cash used for settlements was $82 million.", "amount")
    flagged = {**_finding("Alpha paid for 82 million units.", "E1"),
               "uncertainty": "The excerpt reports cash of $82 million and gives no unit count."}
    result, _ = _run("What did Alpha Industries report about settlements?", [ALPHA], [chunk],
                     [_plan(), _analysis([flagged]), ProviderTransportError("synthesis_unavailable")],
                     [("pricing", [_hit(chunk)])], limits=_limits(max_retries=0))
    assert "82 million units" not in result.response.answer
    assert "gives no unit count" in result.response.answer
    assert "82 million units" in result.report["findings"][0]["claim"]
    assert result.report["verification_status"] == "partial"


def _section_corpus():
    partial = _chunk(ALPHA, "Alpha management discussion of pricing.", "c-mdna", section_id="item_7")
    market = _chunk(ALPHA, "Alpha repurchase table in market disclosures.", "c-item5", section_id="item_5")
    return partial, market


def test_planner_section_preference_is_widened_even_when_evidence_is_partial():
    partial, market = _section_corpus()
    result, transport = _run(
        "What did Alpha Industries report about pricing?",
        [ALPHA],
        [partial, market],
        [_plan(section_ids=["item_7"]), _analysis([_finding("Alpha reported pricing.", "E1")]),
         "Alpha reported pricing. [chunk:c-mdna]"],
        [("pricing", [_hit(partial), _hit(market)])],
    )
    assert result.report["scope"]["section_ids"] == ["item_7"]
    investigation = next(text for text in _users(transport) if "Task:" in text)
    assert "Alpha management discussion" in investigation
    assert "Alpha repurchase table" in investigation
    searched = [event["section_ids"] for event in result.trace if event["event"] == "retrieval"]
    assert searched == [["item_7"], []]


def test_section_named_in_the_question_is_never_widened():
    partial, market = _section_corpus()
    result, transport = _run(
        "What did Alpha Industries report about pricing? Limit to Item 7.",
        [ALPHA],
        [partial, market],
        [_plan(section_ids=["item_7"]), _analysis([_finding("Alpha reported pricing.", "E1")]),
         "Alpha reported pricing. [chunk:c-mdna]"],
        [("pricing", [_hit(partial), _hit(market)])],
    )
    assert result.report["scope"]["section_ids"] == ["item_7"]
    investigation = next(text for text in _users(transport) if "Task:" in text)
    assert "Alpha repurchase table" not in investigation
    searched = [event["section_ids"] for event in result.trace if event["event"] == "retrieval"]
    assert searched == [["item_7"]]


def test_widening_is_limited_by_run_size_and_spare_budget(monkeypatch):
    # 25 companies x 3 years under the Gate 3 ceiling of 350 corpus operations.
    filings = [_filing(f"C{index:02d}", year, f"Company {index:02d}") for index in range(25) for year in (2022, 2023, 2024)]
    chunks = []
    for filing in filings:
        partial = _chunk(filing, f"{filing.ticker} {filing.fiscal_year} pricing discussion.", f"m-{filing.document_id}")
        chunks.append(partial)
    hits = {chunk.document_id: [_hit(chunk)] for chunk in chunks}

    class PerFilingRetriever:
        def search(self, query, top_k=10, filters=None):
            ident = filters.document_ids[0]
            rows = hits.get(ident, [])
            return [row for row in rows if filters.matches(row.chunk)][:top_k]

    def operations(**overrides):
        transport = ScriptedTransport([_plan(section_ids=["item_7"])] + [_analysis([])] * 25)
        corpus = CorpusView(filings, chunks, retriever=PerFilingRetriever())
        result = run_research(
            "Across all companies in the corpus, how did pricing disclosures change?", corpus, transport,
            limits=_limits(max_depth=3, max_partitions=25, max_provider_attempts=60, max_corpus_operations=350,
                           max_tokens=350_000, deadline_seconds=600, passages_per_call=9, max_queries=3),
        )
        return result.report["corpus_operations"], [e for e in result.trace if e["event"] == "retrieval"]

    used, events = operations()
    assert used == 75  # one search per filing, no widening on a broad run
    assert all(event["section_ids"] == ["item_7"] for event in events)

    monkeypatch.setattr("evidenceroute.research.rlm.workflow._WIDEN_MAX_FILINGS", 75)
    widened, _events = operations()
    assert widened == 150  # widening every filing would spend 75 more of the 350 operations


def test_absence_rule_is_in_investigation_and_every_synthesis_prompt():
    from evidenceroute.research.rlm.prompts import ANALYSIS_SYSTEM, final_retry_prompt, synthesize_prompt

    rule = "Never state that a filing lacks a disclosure; say the reviewed excerpts did not show it."
    final, _ = synthesize_prompt("q", [], final=True, output_tokens=1000, coverage_facts="", aliases={})
    aggregate, _ = synthesize_prompt("q", [], final=False, output_tokens=1000, coverage_facts="", aliases={})
    retry, _ = final_retry_prompt("user", 1000)
    for system in (ANALYSIS_SYSTEM, final, aggregate, retry):
        assert rule in system


# --- timeout recovery, absence wording, out-of-scope questions, progress and coverage status ---

from evidenceroute.research.rlm.workflow import RunState, _soften_absence  # noqa: E402

_PRICING_QUESTION = "How did Alpha Industries and Beta Mills describe pricing in 2024?"


def _two_company_run(script, **kwargs):
    alpha = _chunk(ALPHA, "Alpha reported pricing of 10.", "c-alp")
    beta = _chunk(BETA, "Beta reported pricing of 12.", "c-bet")
    return _run(
        _PRICING_QUESTION, [ALPHA, BETA], [alpha, beta], script,
        [("pricing", [_hit(alpha), _hit(beta)])], **kwargs,
    )


def test_timed_out_investigation_retries_smaller_and_is_requeued_before_follow_ups():
    follow = {"objective": "Check Alpha outlook", "queries": ["pricing outlook"], "document_ids": None, "evidence_ids": None}
    timeout = ProviderTransportError("aws_timeout", retryable=True)
    script = [
        _plan(),
        _analysis([_finding("Alpha reported pricing.", "c-alp")], follow_ups=[follow]),
        timeout, timeout,                                              # Beta, both attempts
        _analysis([_finding("Beta reported pricing.", "c-bet")]),      # Beta again, ahead of the follow-up
        _analysis([_finding("Alpha outlook.", "c-alp")]),
        "Alpha reported pricing. [chunk:c-alp] Beta reported pricing. [chunk:c-bet]",
    ]
    result, transport = _two_company_run(script)
    caps = [payload["inferenceConfig"]["maxTokens"] for payload in transport.payloads]
    assert caps[2] == 1600 and caps[3] == 800 and caps[4] == 800   # first try, smaller retry, requeued task
    users = _users(transport)
    assert "Task: p2.r1" in users[4] and "Task: p1.1" in users[5]
    assert "BET-2024" in result.report["coverage"]["analyzed_documents"]
    assert {"ALP", "BET"} == {chunk.ticker for chunk in result.response.citations}
    assert result.report["coverage_status"] == "complete"


def test_authentication_failure_is_not_requeued():
    auth = ProviderTransportError("aws_authentication")
    result, _transport = _two_company_run([
        _plan(), _analysis([_finding("Alpha reported pricing.", "c-alp")]), auth,
        "Alpha reported pricing. [chunk:c-alp]",
    ])
    assert not any(task["task_id"].endswith(".r1") for task in result.report["tasks"])
    assert result.report["coverage_status"] == "partial"
    assert "Beta Mills Corp FY2024" in result.response.answer
    assert "BET-2024" not in result.response.answer


@pytest.mark.parametrize("claim", [
    "JPMorgan's filings across fiscal 2022 to 2024 do not contain explicit disclosures about supply chains.",
    "Visa's FY2023 filing contained no disclosures about supply chains.",
    "The company provided no specific examples of disruption.",
    "The company did not disclose mitigation steps.",
    "The program was not present in the FY2023 filing.",
    "The risk was not mentioned in the FY2023 filing.",
    "The theme was absent from the FY2024 filing.",
])
def test_filing_level_absence_is_rewritten_to_reviewed_excerpts(claim):
    chunk = _chunk(ALPHA, "Alpha discusses suppliers.", "c1")
    out = _soften_absence(f"- {claim} [chunk:c1]", {"c1": chunk}, RunState())
    assert "reviewed excerpts" in out
    assert _soften_absence(out, {"c1": chunk}, RunState()) == out  # idempotent
    assert out.endswith("[chunk:c1]")


def test_hedged_absence_wording_is_left_alone():
    chunk = _chunk(ALPHA, "Alpha discusses suppliers.", "c1")
    text = "- The risk was not present in the 2022 or 2023 excerpts reviewed. [chunk:c1]"
    assert _soften_absence(text, {"c1": chunk}, RunState()) == text


def test_absence_stays_when_the_cited_passage_states_it():
    item_1c = _chunk(ALPHA_2023, "Item 1C. Cybersecurity. Not applicable.", "c-na", section_id="item_1c")
    other = _chunk(ALPHA, "Alpha discusses suppliers.", "c-other")
    pool = {"c-na": item_1c, "c-other": other}
    kept = "- The FY2023 filing does not contain a cybersecurity disclosure. [chunk:c-na]"
    assert _soften_absence(kept, pool, RunState()) == kept
    changed = _soften_absence(kept.replace("c-na", "c-other"), pool, RunState())
    assert "did not show, in the reviewed excerpts," in changed


def test_published_answer_rewrites_absence_but_keeps_valid_citations():
    result, _transport = _two_company_run([
        _plan(),
        _analysis([_finding("Alpha reported pricing.", "c-alp")]),
        _analysis([_finding("Beta reported pricing.", "c-bet")]),
        "Alpha reported pricing. [chunk:c-alp] Beta's filing does not contain pricing outlook. [chunk:c-bet]",
    ])
    assert "does not contain" not in result.response.answer
    assert "did not show, in the reviewed excerpts," in result.response.answer
    assert {chunk.chunk_id for chunk in result.response.citations} == {"c-alp", "c-bet"}


def test_question_about_a_year_outside_the_corpus_abstains_after_one_planning_call():
    filings, chunks, pairs = _companies()
    result, transport = _run(
        "Which companies in the collection reported their fiscal 2025 revenue?",
        filings, chunks, [_plan(fiscal_years=[2025])], pairs,
    )
    assert result.report["provider_attempts"] == 1 and result.report["corpus_operations"] == 0
    assert result.response.answer.startswith("Insufficient evidence")
    assert "year 2025" in result.response.answer
    assert result.response.verification_status == "unsupported"
    assert result.response.citations == []
    assert result.report["coverage_status"] == "partial"


@pytest.mark.parametrize("question, years", [
    ("What did companies say about their 2025 outlook in their fiscal 2024 10-Ks?", None),
    ("What did companies say about their 2025 outlook in their fiscal 2024 10-Ks?", [2024]),
    ("Which risks did Alpha Industries expect for 2025?", [2024]),
])
def test_a_question_that_only_mentions_a_later_year_is_not_abstained(question, years):
    scope = resolve_scope(question, _plan(fiscal_years=years), [ALPHA, ALPHA_2023, BETA], set())
    assert scope.filings and scope.missing == ()
    assert {filing.fiscal_year for filing in scope.filings} == {2024}


def test_planner_decides_when_the_question_names_only_a_year_outside_the_corpus():
    question = "Which risks did Alpha Industries expect for 2025?"
    undecided = resolve_scope(question, _plan(), [ALPHA, BETA], set())
    assert undecided.filings == () and undecided.missing == ("year 2025",)
    requested = resolve_scope(question, _plan(fiscal_years=[2025]), [ALPHA, BETA], set())
    assert requested.filings == () and requested.missing == ("year 2025",)


def test_outlook_question_runs_research_and_does_not_abstain():
    result, _transport = _run(
        "Which risks did Alpha Industries expect for 2025?",
        [ALPHA], [_chunk(ALPHA, "Alpha expects pricing pressure in 2025.", "c-alp")],
        [_plan(fiscal_years=[2024]), _analysis([_finding("Alpha expects pricing pressure.", "c-alp")]),
         "Alpha expects pricing pressure in 2025. [chunk:c-alp]"],
        [("pricing", [_hit(_chunk(ALPHA, "Alpha expects pricing pressure in 2025.", "c-alp"))])],
    )
    assert not result.response.answer.startswith(("Insufficient", "**Outside"))
    assert result.response.citations[0].chunk_id == "c-alp"


def test_available_part_is_answered_and_the_missing_year_is_stated():
    alpha_2023 = _chunk(ALPHA_2023, "Alpha 2023 pricing was 9.", "c-23")
    result, _transport = _run(
        "How did Alpha Industries pricing change in 2023 and 2025?",
        [ALPHA, ALPHA_2023], [alpha_2023],
        [_plan(query="pricing", fiscal_years=[2023, 2025]),
         _analysis([_finding("Alpha 2023 pricing was 9.", "c-23")]),
         "Alpha 2023 pricing was 9. [chunk:c-23]"],
        [("pricing", [_hit(alpha_2023)])],
    )
    assert result.response.answer.startswith("**Outside the corpus.** Not available: year 2025")
    assert result.report["coverage_status"] == "partial"


def test_progress_lines_and_coverage_status_names_companies():
    lines = []
    chunk = _chunk(ALPHA, "Alpha reported pricing.", "c-alp")
    transport = ScriptedTransport([
        _plan(), _analysis([_finding("Alpha reported pricing.", "c-alp")]), "Alpha reported pricing. [chunk:c-alp]",
    ])
    result = run_research(
        "What did Alpha Industries report about pricing?", CorpusView([ALPHA], [chunk], retriever=MapRetriever([("pricing", [_hit(chunk)])])),
        transport, limits=_limits(), progress=lines.append,
    )
    assert [line.split("]")[0] for line in lines] == ["[plan", "[investigate p1 Alpha Industries Inc. FY2024", "[wave 1", "[answer answer"]
    assert all("s call" in line and "s elapsed" in line and "tokens" in line for line in lines if "wave" not in line)
    assert "retrieval" in lines[2] and "slowest" in lines[2] and "wall" in lines[2]
    assert result.report["coverage_status"] == "complete" and result.report["coverage_reasons"] == []
    assert "Coverage status: complete." in result.response.answer
    assert result.response.verification_status == "not_checked"


def test_coverage_status_is_partial_with_the_reason_when_a_filing_was_not_analyzed():
    result, _transport = _two_company_run([
        _plan(), _analysis([_finding("Alpha reported pricing.", "c-alp")]), ProviderTransportError("aws_authentication"),
        "Alpha reported pricing. [chunk:c-alp]",
    ])
    assert result.report["coverage_status"] == "partial"
    assert any("Beta Mills Corp FY2024" in reason for reason in result.report["coverage_reasons"])
    assert "Coverage status: partial (" in result.response.answer


# --- first-pass guarantee, ranking prompt, absence rewrite inside long sentences ---

from evidenceroute.research.rlm.prompts import final_retry_prompt, synthesize_prompt  # noqa: E402


def _many_companies(count, text_size=900):
    filings = [_filing(f"C{index:02d}", 2024, f"Company {index:02d} Inc.") for index in range(count)]
    chunks = [_chunk(filing, ("Employees " * text_size)[:text_size], f"c-{index:02d}") for index, filing in enumerate(filings)]
    return filings, chunks, [("employees", [_hit(chunk) for chunk in chunks])]


def _first_pass_script(count, chunks):
    analyses = [(json.dumps(_analysis([_finding("Reported headcount.", chunk.chunk_id)])), "end_turn", 4000, 100)
                for chunk in chunks]
    return [_plan(query="employees"), *analyses, "Reported headcount. [chunk:c-00]"]


def _tight_limits(**overrides):
    values = dict(max_depth=2, max_provider_attempts=40, max_partitions=25, max_tokens=150_000,
                  deadline_seconds=600, max_corpus_operations=150, passages_per_call=9, aggregate_threshold=8)
    values.update(overrides)
    return _limits(**values)


def test_every_assigned_filing_gets_a_first_pass_under_a_tight_budget():
    filings, chunks, pairs = _many_companies(25)
    result, _transport = _run(
        "Which company has the largest workforce among the fiscal 2024 filers?",
        filings, chunks, _first_pass_script(25, chunks), pairs, limits=_tight_limits(),
    )
    first_pass = [task for task in result.report["tasks"] if task["depth"] == 1]
    assert len(first_pass) == 25 and all(task["status"] == "completed" for task in first_pass)
    assert result.report["coverage"]["analyzed_documents"] == sorted(filing.document_id for filing in filings)
    assert result.report["first_pass"]["fits"] is True and result.report["first_pass"]["tasks"] == 25


def test_the_first_pass_window_shrinks_to_fit_and_never_below_three():
    filings, chunks, pairs = _many_companies(25, text_size=3000)
    tight, _ = _run("Which company has the largest workforce?", filings, chunks,
                    _first_pass_script(25, chunks), pairs, limits=_tight_limits(max_tokens=90_000))
    record = tight.report["first_pass"]
    assert record["reduced"] is True and 3 <= record["passages"] < 9
    ample, _ = _run("Which company has the largest workforce?", filings, chunks,
                    _first_pass_script(25, chunks), pairs, limits=_tight_limits(max_tokens=2_000_000))
    assert ample.report["first_pass"]["reduced"] is False and ample.report["first_pass"]["passages"] == 9
    impossible, _ = _run("Which company has the largest workforce?", filings, chunks,
                         _first_pass_script(25, chunks), pairs, limits=_tight_limits(max_tokens=20_000))
    assert impossible.report["first_pass"]["passages"] == 3 and impossible.report["first_pass"]["fits"] is False


def test_unsized_first_pass_starves_the_last_companies(monkeypatch):
    # Mutation check: with the old fixed floor the same tight run drops the last filings.
    import evidenceroute.research.rlm.workflow as workflow

    monkeypatch.setattr(workflow, "_size_first_pass", lambda *args: (9, 700 + 1600))
    filings, chunks, pairs = _many_companies(25)
    result, _transport = _run(
        "Which company has the largest workforce among the fiscal 2024 filers?",
        filings, chunks, _first_pass_script(25, chunks), pairs, limits=_tight_limits(),
    )
    assert any(task["status"] == "skipped_budget" for task in result.report["tasks"] if task["depth"] == 1)


def test_final_prompts_defer_to_the_host_table_and_no_longer_ask_for_one():
    system, _user = synthesize_prompt("Which is largest?", [], final=True, output_tokens=2000,
                                      coverage_facts="", aliases={})
    retry, _ = final_retry_prompt("user", 2000)
    for prompt in (system, retry):
        assert "agree with the host table" in prompt and "sorted by value" not in prompt
        assert "End every table row with its evidence marker" not in prompt


def test_absence_rewrite_skips_a_sentence_that_already_mentions_excerpts():
    chunk = _chunk(ALPHA, "Alpha discusses suppliers.", "c1")
    long_subject = ("The reviewed excerpts from Meta Platforms covering fiscal 2022 through fiscal 2024 and several risk "
                    "factor sections, which were all examined for headcount language in detail, did not contain a total")
    text = f"- {long_subject} employee count. [chunk:c1]"
    assert _soften_absence(text, {"c1": chunk}, RunState()) == text
    across = "- The reviewed excerpts mention suppliers. [chunk:c1] Alpha did not disclose pricing. [chunk:c1]"
    # A separate, unhedged sentence is still rewritten, once.
    out = _soften_absence(across, {"c1": chunk}, RunState())
    assert out.count("reviewed excerpts") == 2 and "Alpha did not show, in the reviewed excerpts, pricing." in out
    split = "- The reviewed excerpts cover Meta [chunk:c1] and did not contain a total headcount. [chunk:c1]"
    assert _soften_absence(split, {"c1": chunk}, RunState()) == split


# --- Phase A: recall, absence wording, coverage status, time reserve, backoff -----------------------------

def _queries_run(result):
    return [event["query"] for event in result.trace if event.get("event") == "retrieval" and not event["cache_hit"]]


def _three_query_plan():
    return _plan(query="employees", queries=["employees", "workforce headcount", "full-time staff"])


def _broad_run(**limits):
    filings, chunks, pairs = _many_companies(25)
    pairs = [("employees", pairs[0][1]), ("workforce", pairs[0][1]), ("staff", pairs[0][1])]
    script = _first_pass_script(25, chunks)
    script[0] = _three_query_plan()
    return _run("Which company has the largest workforce among the fiscal 2024 filers?",
                filings, chunks, script, pairs, limits=_tight_limits(**limits))[0]


def test_broad_run_issues_every_planned_query_per_filing_when_the_budget_allows():
    result = _broad_run(max_corpus_operations=350, max_tokens=2_000_000)
    queries = _queries_run(result)
    assert {query for query in queries} >= {"employees", "workforce headcount", "full-time staff"}
    assert sum(query == "workforce headcount" for query in queries) == 25
    assert result.report["query_plan"] == {
        "planned": 3, "used": 3, "filings": 25, "operation_budget": 350, "novelty_reserve": 0,
    }


def test_broad_run_falls_back_to_one_query_per_filing_under_a_tight_budget():
    result = _broad_run(max_corpus_operations=60)
    queries = _queries_run(result)
    assert "workforce headcount" not in queries and result.report["query_plan"]["used"] == 1
    assert result.report["coverage"]["analyzed_documents"].__len__() == 25


def test_query_count_is_the_most_that_fits_in_65_percent_of_operations():
    from evidenceroute.research.rlm.workflow import _queries_per_filing
    scope = resolve_scope("every company", None, [_filing(f"C{i:02d}", 2024, f"Co {i}") for i in range(25)], set())
    assert [_queries_per_filing(_limits(max_corpus_operations=ops), scope, 3) for ops in (40, 80, 120, 350)] == [1, 2, 3, 3]


def test_multi_year_runs_reserve_operations_for_novelty_checks():
    from evidenceroute.research.rlm.workflow import _novelty_reserve, _queries_per_filing
    filings = [_filing("ALP", 2023, "Alpha Industries Inc."), ALPHA]
    scope = resolve_scope("Alpha", None, filings, set())
    limits = _limits(max_corpus_operations=1000)
    assert _novelty_reserve(limits, scope) == 40 and _novelty_reserve(_limits(max_corpus_operations=100), scope) == 10
    assert _novelty_reserve(limits, resolve_scope("Alpha 2024", None, filings, set())) == 0
    assert _queries_per_filing(_limits(max_corpus_operations=6), scope, 3) == 1


@pytest.mark.parametrize("claim,expected", [
    ("The FY2023 filing lacks any supply chain discussion.", "did not show, in the reviewed excerpts, any supply chain"),
    ("Alpha omitted the cost of tariffs.", "did not show, in the reviewed excerpts, the cost"),
    ("Beta is silent on tariffs.", "did not show, in the reviewed excerpts, any mention of tariffs"),
    ("Beta makes no mention of tariffs.", "did not show, in the reviewed excerpts, any mention of tariffs"),
    ("There is no mention of tariffs.", "no mention, in the reviewed excerpts, of tariffs"),
    ("There is no reference to tariffs.", "no reference, in the reviewed excerpts, to tariffs"),
    ("Beta did not address tariffs.", "did not show, in the reviewed excerpts, tariffs"),
    ("Beta did not discuss tariffs.", "did not show, in the reviewed excerpts, tariffs"),
    ("Beta did not reference tariffs.", "did not show, in the reviewed excerpts, tariffs"),
    ("Beta did not report tariffs.", "did not show, in the reviewed excerpts, tariffs"),
    ("Beta did not provide tariffs.", "did not show, in the reviewed excerpts, tariffs"),
])
def test_more_absence_phrasings_are_rewritten_once(claim, expected):
    chunk = _chunk(ALPHA, "Alpha discusses suppliers.", "c1")
    out = _soften_absence(f"- {claim} [chunk:c1]", {"c1": chunk}, RunState())
    assert expected in out and out.endswith("[chunk:c1]")
    assert _soften_absence(out, {"c1": chunk}, RunState()) == out


def _status_state(**changes):
    state = RunState(synthesis_status="complete")
    state.delivered = {ALPHA.document_id}
    state.tasks = [{"task_id": "p1", "depth": 1, "status": "completed", "document_ids": [ALPHA.document_id]}]
    for key, value in changes.items():
        setattr(state, key, value)
    return state


def test_coverage_is_complete_when_only_optional_work_was_skipped():
    from evidenceroute.research.rlm.workflow import _coverage_status, _optional_not_run
    scope = resolve_scope("Alpha 2024", None, [ALPHA], set())
    state = _status_state(stopped_reason="synthesis_reserved", unresolved=["a gap"])
    state.tasks += [{"task_id": f"p1.{i}", "depth": 2, "status": status, "document_ids": [ALPHA.document_id]}
                    for i, status in enumerate(("skipped_budget", "skipped_depth", "skipped_priority"), 1)]
    assert _coverage_status(state, scope) == ("complete", [])
    assert _optional_not_run(state) == 3


@pytest.mark.parametrize("changes,reason", [
    ({"delivered": set()}, "filings not analyzed"),
    ({"tasks": [{"task_id": "p1", "depth": 1, "status": "provider_failed", "document_ids": ["ALP-2024"]}],
      "delivered": {"ALP-2024"}}, None),  # a delivered filing keeps coverage complete
    ({"synthesis_status": "fallback"}, "synthesis fallback"),
    ({"synthesis_status": "recovered"}, "synthesis recovered"),
    ({"synthesis_status": "unavailable"}, "synthesis unavailable"),
    ({"synthesis_omissions": 2}, None),   # omissions alone are information, not a shortfall
])
def test_coverage_is_partial_for_the_listed_reasons(changes, reason):
    from evidenceroute.research.rlm.workflow import _coverage_status
    scope = resolve_scope("Alpha 2024", None, [ALPHA], set())
    status, reasons = _coverage_status(_status_state(**changes), scope)
    assert (status == "complete") if reason is None else (status == "partial" and any(reason in item for item in reasons))


def test_a_first_pass_task_that_never_completed_makes_coverage_partial():
    from evidenceroute.research.rlm.workflow import _coverage_status
    scope = resolve_scope("Alpha 2024", None, [ALPHA], set())
    state = _status_state(tasks=[{"task_id": "p1", "depth": 1, "status": "provider_failed", "document_ids": ["ALP-2024"]}])
    assert any("first-pass" in reason for reason in _coverage_status(state, scope)[1]) is False  # filing was delivered
    state.delivered = set()
    assert any("first-pass" in reason for reason in _coverage_status(state, scope)[1])


def test_scope_missing_makes_coverage_partial_and_unresolved_alone_does_not_make_status_partial():
    from evidenceroute.research.rlm.workflow import _coverage_status, _status
    scope = resolve_scope("Alpha 2024", _plan(tickers=["ZZZ"]), [ALPHA], set())
    assert _coverage_status(_status_state(), scope)[0] == "partial"
    clean = resolve_scope("Alpha 2024", None, [ALPHA], set())
    chunk = _chunk(ALPHA, "x", "c1")
    state = _status_state(unresolved=["a gap"], searched={ALPHA.document_id}, retrieved={ALPHA.document_id})
    assert _status([chunk], set(), state, clean) == "not_checked"


def test_time_reserve_uses_the_observed_output_rate():
    clock = Clock()
    budget = Budget(_limits(deadline_seconds=1200, request_timeout_seconds=150, max_output_tokens=4000), clock=clock)
    budget.tail = ((1000, 4000),) * 5
    # Default 60 tok/s: 4000/60*1.3 + 10 = 96.7 s per slot, not 5 x 150 s.
    assert budget._time_before_tail() == pytest.approx(1200 - 5 * (4000 / 60 * 1.3 + 10))
    budget.record_call(4000, 20.0)           # 200 tok/s observed
    assert budget.observed_rate() == pytest.approx(200)
    assert budget._time_before_tail() == pytest.approx(1200 - 5 * (4000 / 200 * 1.3 + 10))
    slow = Budget(_limits(deadline_seconds=1200, request_timeout_seconds=150), clock=clock)
    slow.tail = ((1000, 4000),) * 5
    slow.record_call(100, 100.0)             # 1 tok/s: each slot capped at the request timeout
    assert slow._time_before_tail() == pytest.approx(1200 - 5 * 150)
    clock.now = 1190
    with pytest.raises(Exception, match="synthesis_reserved"):
        budget._time_before_tail()


def test_retryable_transport_errors_back_off_two_then_six_seconds():
    sleeps = []
    client = JsonClient(ScriptedTransport([
        ProviderTransportError("aws_throttled", retryable=True), ProviderTransportError("aws_throttled", retryable=True),
        {"findings": []},
    ]), "m", sleep=sleeps.append)
    budget = Budget(_limits(max_retries=3), clock=Clock())
    out = client.complete_json(stage="investigate", system="s", user="u", budget=budget, trace=[], task_id="t",
                               max_output_tokens=500)
    assert out == {"findings": []} and sleeps == [2.0, 6.0]


def test_backoff_is_skipped_for_parse_failures_and_clamped_to_the_deadline():
    sleeps = []
    client = JsonClient(ScriptedTransport(["not json", {"findings": []}]), "m", sleep=sleeps.append)
    client.complete_json(stage="investigate", system="s", user="u", budget=Budget(_limits(), clock=Clock()),
                         trace=[], task_id="t", max_output_tokens=500)
    assert sleeps == []
    clock = Clock()
    near = Budget(_limits(deadline_seconds=30, max_retries=1), clock=clock)
    clock.now = 27.5
    client = JsonClient(ScriptedTransport([ProviderTransportError("aws_throttled", retryable=True), {"findings": []}]),
                        "m", sleep=sleeps.append)
    client.complete_json(stage="investigate", system="s", user="u", budget=near, trace=[], task_id="t",
                         max_output_tokens=500)
    assert sleeps == [1.5]


def test_a_requeued_first_pass_task_gets_one_last_attempt_at_the_end_of_the_wave():
    timeout = ProviderTransportError("aws_timeout", retryable=True)
    script = [
        _plan(), _analysis([_finding("Alpha reported pricing.", "c-alp")]),
        timeout, timeout,                                              # Beta first try and its smaller retry
        timeout, timeout,                                              # Beta .r1: both attempts
        _analysis([_finding("Beta reported pricing.", "c-bet")]),      # Beta .r2
        "Alpha reported pricing. [chunk:c-alp] Beta reported pricing. [chunk:c-bet]",
    ]
    result, _ = _two_company_run(script, limits=_limits(max_provider_attempts=20))
    ids = [task["task_id"] for task in result.report["tasks"]]
    assert "p2.r1" in ids and "p2.r2" in ids and "p2.r2.r1" not in ids
    assert "BET-2024" in result.report["coverage"]["analyzed_documents"]
    assert result.report["coverage_status"] == "complete"


def test_a_third_failure_or_an_authentication_failure_is_not_retried_again():
    timeout = ProviderTransportError("aws_timeout", retryable=True)
    script = [_plan(), _analysis([_finding("Alpha reported pricing.", "c-alp")]), *[timeout] * 6,
              "Alpha reported pricing. [chunk:c-alp]"]
    result, _ = _two_company_run(script, limits=_limits(max_provider_attempts=20))
    ids = [task["task_id"] for task in result.report["tasks"]]
    assert ids.count("p2.r2") == 1 and not any(ident.count(".") > 1 for ident in ids)
    assert result.report["coverage_status"] == "partial"


# --- Phase B: year-over-year novelty check ----------------------------------------------------------------

_PORTS_2024 = "Alpha has experienced supply disruptions from port closures that delayed shipments of critical components in several regions."
_PORTS_2023_MODIFIED = "Alpha could experience supply disruptions from port closures that delay shipments of critical components in several regions."
_UNRELATED_2023 = "Alpha sells industrial pumps and reported steady demand from municipal water customers during the year."
_NOVELTY_QUESTION = "How did Alpha Industries describe supply disruptions in 2023 and 2024?"


def _novelty_run(earlier_text, claim="Alpha newly reported supply disruptions from port closures.", **kwargs):
    new = _chunk(ALPHA, _PORTS_2024, "c24")
    old = _chunk(ALPHA_2023, earlier_text, "c23")
    script = [
        _plan(query="supply"), _analysis([_finding(claim, "c24")]),
        "Alpha reported supply disruptions. [chunk:c24]",
    ]
    return _run(_NOVELTY_QUESTION, [ALPHA_2023, ALPHA], [new, old], script,
                [("supply", [_hit(new), _hit(old)])], **kwargs)


def test_identical_earlier_language_marks_the_new_claim_as_a_duplicate():
    result, transport = _novelty_run(_PORTS_2024)
    check, = result.report["novelty_checks"]
    assert check["outcome"] == "duplicate" and check["chunk_id"] == "c23" and check["score"] == 1.0
    assert check["earlier_year"] == 2023 and check["later_year"] == 2024
    finding = result.report["local_answers"][0]["findings"][0]
    assert finding["uncertainty"] == "Similar language appears in FY2023 [chunk:c23]"
    assert {item["chunk_id"] for item in finding["evidence"]} == {"c24", "c23"}
    final = _users(transport)[-1]
    assert "draft claim withheld" in final and "Similar language appears in FY2023" in final
    assert "Alpha newly reported supply disruptions" not in final


def test_a_reworded_earlier_sentence_is_modified_and_both_versions_reach_synthesis():
    # "could experience" became "have experienced": a real change, so the claim must not be withheld.
    result, transport = _novelty_run(_PORTS_2023_MODIFIED)
    check, = result.report["novelty_checks"]
    assert check["outcome"] == "modified" and 0.5 <= check["score"] < 0.9 and check["chunk_id"] == "c23"
    finding = result.report["local_answers"][0]["findings"][0]
    assert finding["uncertainty"] is None and finding["note"] == "Earlier wording in FY2023 [chunk:c23]"
    assert {item["chunk_id"] for item in finding["evidence"]} == {"c24", "c23"}
    final = _users(transport)[-1]
    assert "Alpha newly reported supply disruptions" in final and "Earlier wording in FY2023 [chunk:E2]" in final
    assert "[chunk:c23]" not in final.split("Local answers:")[1]


def test_genuinely_new_text_is_left_unchanged():
    result, _ = _novelty_run(_UNRELATED_2023)
    check, = result.report["novelty_checks"]
    assert check["outcome"] == "new" and check["chunk_id"] is None
    finding = result.report["local_answers"][0]["findings"][0]
    assert finding["uncertainty"] is None and "note" not in finding
    assert [item["chunk_id"] for item in finding["evidence"]] == ["c24"]


def test_a_check_costs_one_corpus_operation_and_is_cached():
    baseline, _ = _novelty_run(_PORTS_2024, claim="Alpha has experienced supply disruptions.")  # no change wording
    assert baseline.report["novelty_checks"] == []
    checked, _ = _novelty_run(_PORTS_2024)
    assert checked.report["corpus_operations"] == baseline.report["corpus_operations"] + 1


def test_same_year_or_first_year_claims_are_not_checked():
    new = _chunk(ALPHA, _PORTS_2024, "c24")
    script = [_plan(query="supply"), _analysis([_finding("Alpha newly reported supply disruptions.", "c24")]), "Done. [chunk:c24]"]
    result, _ = _run("How did Alpha Industries describe supply disruptions in 2024?", [ALPHA_2023, ALPHA], [new], script,
                     [("supply", [_hit(new)])])
    assert result.report["novelty_checks"] == []


def test_novelty_checks_are_capped_and_repeated_sentences_are_cached(monkeypatch):
    import evidenceroute.research.rlm.workflow as workflow
    monkeypatch.setattr(workflow, "_NOVELTY_MAX_CHECKS", 1)
    other = "Alpha introduced a second supplier qualification program for specialty alloys used in turbine housings."
    new = [_chunk(ALPHA, _PORTS_2024, "c24"), _chunk(ALPHA, other, "c24b")]
    old = _chunk(ALPHA_2023, _PORTS_2024, "c23")
    findings = [_finding("Alpha newly reported supply disruptions from port closures.", "c24"),
                _finding("Alpha introduced a second supplier qualification program for specialty alloys.", "c24b")]
    script = [_plan(query="supply"), _analysis(findings), "Done. [chunk:c24]"]
    result, _ = _run(_NOVELTY_QUESTION, [ALPHA_2023, ALPHA], [*new, old], script,
                     [("supply", [_hit(chunk) for chunk in (*new, old)])])
    checks = result.report["novelty_checks"]
    assert [item["outcome"] for item in checks] == ["duplicate", "skipped"] and checks[1]["reason"] == "check_cap"


# --- Phase C: host-built ranking table --------------------------------------------------------------------

_RANKING_QUESTION = "Which company has the largest workforce among the fiscal 2024 filers?"


def _valued(claim, chunk_id, number, unit, quote, **extra):
    value = {"metric": "employees", "number": number, "unit": unit, "as_of": "FY2024", "quote": quote,
             "evidence_id": chunk_id, **extra}
    return {**_finding(claim, chunk_id), "value": value}


def _ranking_run(findings, reply="Alpha is largest. [chunk:c-alp]", **kwargs):
    texts = {"c-alp": "Alpha had approximately 1,556,000 employees at year end.",
             "c-bet": "Beta employed about 2.1 million people worldwide.",
             "c-gam": "Gamma had a workforce of 900 thousand employees."}
    filings = [ALPHA, BETA, GAMMA]
    chunks = [_chunk(f, texts[cid], cid) for f, cid in zip(filings, texts)]
    script = [_plan(query="employees", answer_type="ranking", metric="total employees"),
              *[_analysis([item]) if item else _analysis([]) for item in findings], reply]
    return _run(_RANKING_QUESTION, filings, chunks, script, [("employees", [_hit(c) for c in chunks])], **kwargs)


def _table_names(answer):
    return [line.split("|")[1].strip() for line in answer.splitlines() if line.startswith("| ")][1:]


def test_host_sorts_validated_values_whatever_order_the_model_found_or_wrote_them():
    findings = [
        _valued("Alpha has 1,556,000 employees.", "c-alp", 1556000, "employees", "approximately 1,556,000 employees"),
        _valued("Beta has 2.1 million employees.", "c-bet", 2.1, "million employees", "about 2.1 million people"),
        _valued("Gamma has 900 thousand.", "c-gam", 900, "thousand employees", "workforce of 900 thousand employees"),
    ]
    result, transport = _ranking_run(findings, reply="Alpha has the largest workforce. [chunk:c-alp]")
    answer = result.response.answer
    assert _table_names(answer) == ["Beta Mills Corp", "Alpha Industries Inc.", "Gamma Foods Inc."]
    assert "| Beta Mills Corp | 2.1 million employees | FY2024 | [chunk:c-bet] |" in answer
    assert "| Alpha Industries Inc. | 1,556,000 employees | FY2024 | [chunk:c-alp] |" in answer
    assert {chunk.chunk_id for chunk in result.response.citations} >= {"c-bet", "c-alp", "c-gam"}
    final = _users(transport)[-1]
    assert "Host-verified values (authoritative ordering)" in final
    assert final.index("1. Beta Mills Corp: 2.1 million employees") < final.index("2. Alpha Industries Inc.: 1,556,000 employees")
    assert result.report["ranking"]["answer_type"] == "ranking" and result.report["ranking"]["companies_without_value"] == []


def test_invalid_values_are_dropped_recorded_and_the_company_is_listed_as_missing():
    findings = [
        _valued("Alpha has 1,556,000 employees.", "c-alp", 1556000, "employees", "approximately 1,556,000 employees"),
        _valued("Beta has 2.1 million.", "c-bet", 2.1, "million employees", "Beta employed about 3 million people"),
        _valued("Gamma has 900 thousand.", "c-gam", 9000, "thousand employees", "workforce of 900 thousand employees"),
    ]
    result, _ = _ranking_run(findings)
    ranking = result.report["ranking"]
    assert [item["reason"] for item in ranking["dropped_values"]] == ["number_not_in_quote", "number_not_in_quote"]
    assert _table_names(result.response.answer) == ["Alpha Industries Inc."]
    assert "No validated value found for: Beta Mills Corp, Gamma Foods Inc." in result.response.answer
    assert ranking["companies_without_value"] == ["Beta Mills Corp", "Gamma Foods Inc."]


def test_the_host_table_survives_when_synthesis_is_unavailable_or_drops_every_unit():
    findings = [None, _valued("Beta has 2.1 million employees.", "c-bet", 2.1, "million employees", "about 2.1 million people"),
                None]
    result, _ = _ranking_run(findings, reply="An uncited conclusion with no marker.")
    assert "| Beta Mills Corp | 2.1 million employees | FY2024 | [chunk:c-bet] |" in result.response.answer
    assert result.response.citations and "c-bet" in {chunk.chunk_id for chunk in result.response.citations}


def test_values_validate_scale_words_and_reject_inconsistent_units():
    from evidenceroute.research.rlm.values import validate_value
    chunk = _chunk(ALPHA, "We employed 2.1 million people and 1,556,000 contractors; 40 thousand were seasonal.", "c1")
    allowed = {"c1": chunk}

    def check(number, unit, quote):
        record, reason = validate_value({"number": number, "unit": unit, "quote": quote, "evidence_id": "c1"}, allowed, None)
        return (record["value"], record["display"]) if record else reason

    assert check(2.1, "million people", "2.1 million people") == (2.1e6, "2.1 million people")
    assert check(2.1, "people", "2.1 million people") == (2.1e6, "2.1 million people")      # scale stated in the quote
    assert check(2100000, "people", "2.1 million people") == (2.1e6, "2.1 million people")  # written out in full
    assert check(1556000, "contractors", "1,556,000 contractors") == (1556000.0, "1,556,000 contractors")
    assert check(40, "thousand seasonal", "40 thousand were seasonal") == (40000.0, "40 thousand seasonal")
    assert check(2.1, "billion people", "2.1 million people") == "scale_mismatch"
    assert check(3, "million people", "2.1 million people") == "number_not_in_quote"
    assert check(2.1, "million", "2.1 billion people") == "scale_mismatch"
    assert check(7, "million", "7 million people") == "quote_not_in_passage"
    assert check("n/a", "x", "2.1 million people") == "missing_number_or_quote"
    assert validate_value({"number": 1, "quote": "40 thousand", "evidence_id": "zz"}, allowed, None)[1] == "evidence_not_delivered"


def test_two_point_one_million_outranks_1556000_and_ascending_questions_reverse_the_order():
    from evidenceroute.research.rlm.values import ordered_rows
    rows = [{"ticker": "A", "value": 1556000.0, "fiscal_year": 2024}, {"ticker": "B", "value": 2.1e6, "fiscal_year": 2024}]
    assert [row["ticker"] for row in ordered_rows(rows, "Which has the largest workforce?")] == ["B", "A"]
    assert [row["ticker"] for row in ordered_rows(rows, "Which has the smallest workforce?")] == ["A", "B"]
    newer = rows + [{"ticker": "A", "value": 5.0, "fiscal_year": 2025}]
    assert [row["value"] for row in ordered_rows(newer, "largest")] == [2.1e6, 5.0]  # one row per company, latest period


def test_plan_answer_type_and_metric_are_normalized():
    scope = resolve_scope("Q", _plan(answer_type=" Ranking ", metric="  total   employees "), [ALPHA], set())
    assert (scope.answer_type, scope.metric) == ("ranking", "total employees")
    for bad in ("compare", None, 5):
        scope = resolve_scope("Q", _plan(answer_type=bad, metric="total employees"), [ALPHA], set())
        assert (scope.answer_type, scope.metric) == (None, None)


def test_value_request_is_only_in_ranking_investigation_prompts():
    result, transport = _ranking_run([None, None, None])
    assert '"value": {"metric"' in _users(transport)[1] and "total employees" in _users(transport)[1]
    plain, plain_transport = _two_company_run([_plan(), _analysis([]), _analysis([]), "x [chunk:c-alp]"])
    assert '"value": {"metric"' not in _users(plain_transport)[1]


# --- Phase D: claim support check -------------------------------------------------------------------------

_TWO_BULLETS = "- Alpha reported pricing of 10. [chunk:c-alp]\n- Beta reported pricing of 12. [chunk:c-bet]"


def _verdicts(*entries):
    return {"verdicts": [{"unit": number, "verdict": verdict, "reason": f"reason {number}"} for number, verdict in entries]}


def _verified_run(final, verdicts, **kwargs):
    script = [_plan(), _analysis([_finding("Alpha reported pricing.", "c-alp")]),
              _analysis([_finding("Beta reported pricing.", "c-bet")]), final]
    if verdicts is not None:
        script.append(verdicts)
    return _two_company_run(script, verify=True, **kwargs)


def test_all_supported_units_give_supported_status_and_one_excerpt_copy_per_call():
    result, transport = _verified_run(_TWO_BULLETS, _verdicts((1, "supported"), (2, "supported")))
    record = result.report["verification"]
    assert result.response.verification_status == "supported"
    assert (record["status"], record["calls"], record["supported"], record["partial"], record["unsupported"],
            record["unchecked"], record["numbers_unmatched"]) == ("checked", 1, 2, 0, 0, 0, 0)
    assert "(partially supported)" not in result.response.answer and "Claim check: 2 supported" in result.response.answer
    prompt = _users(transport)[-1]
    assert prompt.count("[S1]") == 1 and prompt.count("[S2]") == 1 and "U1 (cites S1)" in prompt and "U2 (cites S2)" in prompt
    assert prompt.count("Alpha reported pricing of 10.") == 1 + 1  # once as the excerpt, once inside unit 1


def test_partial_is_marked_unsupported_is_removed_and_unlisted_units_are_kept():
    final = _TWO_BULLETS + "\n- Both companies raised prices together. [chunk:c-alp] [chunk:c-bet]"
    result, _ = _verified_run(final, _verdicts((1, "partial"), (2, "unsupported")))
    answer = result.response.answer
    assert "- Alpha reported pricing of 10. [chunk:c-alp]" in answer and "(partially supported)" not in answer
    assert "Beta reported pricing of 12." not in answer
    assert "Both companies raised prices together. [chunk:c-alp] [chunk:c-bet]" in answer      # no verdict: kept
    record = result.report["verification"]
    assert (record["partial"], record["unsupported"], record["unchecked"]) == (1, 1, 1)
    assert result.response.verification_status == "partial"
    assert {chunk.chunk_id for chunk in result.response.citations} == {"c-alp", "c-bet"}


def test_a_number_missing_from_the_cited_text_caps_a_supported_unit_at_partial():
    result, _ = _verified_run("- Alpha reported pricing of 99. [chunk:c-alp]\n" + _TWO_BULLETS.splitlines()[1],
                              _verdicts((1, "supported"), (2, "supported")))
    record = result.report["verification"]
    assert "pricing of 99. [chunk:c-alp]" in result.response.answer
    assert "(partially supported)" not in result.response.answer
    assert record["details"][0]["verdict"] == "partial"           # the verdict stays in the report
    assert record["numbers_unmatched"] == 1 and record["partial"] == 1 and record["details"][0]["numbers_unmatched"] == ["99"]
    assert result.response.verification_status == "partial"


@pytest.mark.parametrize("reply", [None, "this is not json", {"verdicts": "nope"}, {"verdicts": [{"unit": 9, "verdict": "unsupported"}]}])
def test_failed_or_unusable_verification_leaves_the_answer_unchanged(reply):
    unchecked, _ = _verified_run(_TWO_BULLETS, reply)
    baseline, _ = _two_company_run([_plan(), _analysis([_finding("Alpha reported pricing.", "c-alp")]),
                                    _analysis([_finding("Beta reported pricing.", "c-bet")]), _TWO_BULLETS])
    strip = lambda text: text.split("**Coverage.**")[0]  # noqa: E731
    assert strip(unchecked.response.answer) == strip(baseline.response.answer)
    assert unchecked.response.verification_status == "partial"
    record = unchecked.report["verification"]
    assert record["unsupported"] == 0 and record["unchecked"] == 2
    assert record["status"] in {"skipped", "checked"}


def test_every_unit_removed_gives_an_unsupported_answer_without_citations():
    result, _ = _verified_run(_TWO_BULLETS, _verdicts((1, "unsupported"), (2, "unsupported")))
    assert result.response.verification_status == "unsupported" and result.response.citations == []
    assert "Insufficient verified evidence" in result.response.answer


def test_verification_is_skipped_and_recorded_when_no_attempt_is_left():
    result, transport = _verified_run(_TWO_BULLETS, None, limits=_limits(max_provider_attempts=4))
    record = result.report["verification"]
    assert record["status"] == "skipped" and record["skipped_reason"] == "provider_attempt_limit"
    assert len(transport.payloads) == 4 and result.response.verification_status == "partial"
    assert result.report["incomplete"]["stopped_reason"] != "provider_attempt_limit"


def test_a_verification_call_is_held_back_so_research_cannot_spend_it():
    follow = {"objective": "More pricing", "queries": ["pricing"], "document_ids": None, "evidence_ids": None}
    script = [_plan(), _analysis([_finding("Alpha reported pricing.", "c-alp")], [follow]),
              _analysis([_finding("Beta reported pricing.", "c-bet")]),
              _TWO_BULLETS, _verdicts((1, "supported"), (2, "supported"))]
    result, transport = _two_company_run(script, verify=True, limits=_limits(max_provider_attempts=5))
    assert len(transport.payloads) == 5 and result.report["verification"]["status"] == "checked"
    assert not any(task["task_id"] == "p1.1" and task["status"] == "completed" for task in result.report["tasks"])


def test_verification_is_off_by_default_and_numbers_are_still_counted():
    script = [_plan(), _analysis([_finding("Alpha reported pricing.", "c-alp")]),
              _analysis([_finding("Beta reported pricing.", "c-bet")]), "- Alpha reported pricing of 77. [chunk:c-alp]"]
    result, transport = _two_company_run(script)
    assert len(transport.payloads) == 4 and result.report["verification"]["status"] == "disabled"
    assert result.report["verification"]["numbers_unmatched"] == 1
    assert result.response.verification_status != "supported"


def test_the_host_table_is_not_checked_or_removed():
    findings = [
        _valued("Alpha has 1,556,000 employees.", "c-alp", 1556000, "employees", "approximately 1,556,000 employees"),
        None, None,
    ]
    result, transport = _ranking_run(findings, reply="Alpha is the only reported value. [chunk:c-alp]", verify=True)
    # The script has no verification reply, so the check is skipped, and the table stays.
    assert "| Alpha Industries Inc. | 1,556,000 employees | FY2024 | [chunk:c-alp] |" in result.response.answer
    prompts = [text for text in _users(transport) if "Units:" in text]
    assert all("| Alpha Industries Inc." not in prompt.split("Units:")[1] for prompt in prompts)


def test_numbers_skip_years_citations_items_forms_and_checked_arithmetic():
    from evidenceroute.research.rlm.verify import unmatched_numbers
    chunk = _chunk(ALPHA, "Revenue was $56,931 million, up 27% from 2.1 million units in 2023.", "c1")
    text = "In FY2024 (Item 1A, Form 10-K) revenue was $56,931 million [chunk:c1], up 27% on 2.1 million units; 871 fell; 3.5 rose."
    assert unmatched_numbers(text, [chunk]) == ["871", "3.5"]
    assert unmatched_numbers(text, [chunk], {871.0, 3.5}) == []


# --- Phase E: concurrency ---------------------------------------------------------------------------------

import re as _re
import threading as _threading


class _KeyedTransport:
    """Chooses each reply from the prompt, so the answer does not depend on the order calls arrive in."""

    def __init__(self, respond, hold=0.0):
        self.respond, self.hold = respond, hold
        self.lock = _threading.Lock()
        self.payloads, self.inflight, self.max_inflight = [], 0, 0

    def send(self, payload, *, timeout_seconds):
        user = payload["messages"][0]["content"][0]["text"]
        with self.lock:
            self.payloads.append(user)
            self.inflight += 1
            self.max_inflight = max(self.max_inflight, self.inflight)
        try:
            _threading.Event().wait(self.hold)
            return ScriptedTransport([self.respond(user)]).send(payload, timeout_seconds=timeout_seconds)
        finally:
            with self.lock:
                self.inflight -= 1


def _respond(user):
    if "Catalog:" in user:
        return _plan(query="employees")
    if "Stage: final answer" in user:
        return "Employees were reported. " + " ".join(f"[chunk:c-{number:02d}]" for number in range(6))
    task = _re.search(r"Task: (\S+)", user)[1]
    ticker = _re.search(r"- (C\d\d) 2024", user)[1]
    number = ticker[1:]
    follow = [{"objective": f"Detail for {ticker}", "queries": ["headcount"], "document_ids": None,
               "evidence_ids": None}] if task in {"p1", "p2", "p4"} else []
    claim = f"{ticker} headcount detail." if "." in task else f"{ticker} reported headcount."
    return _analysis([_finding(claim, f"c-{number}")], follow)


def _concurrent_run(concurrency, count=6, **kwargs):
    filings, chunks, _ = _many_companies(count)
    pairs = [("employees", [_hit(chunk) for chunk in chunks]), ("headcount", [_hit(chunk) for chunk in chunks])]
    transport = kwargs.pop("transport", None) or _KeyedTransport(_respond, hold=0.01)
    corpus = CorpusView(filings, chunks, retriever=MapRetriever(pairs))
    result = run_research(
        "Which company has the largest workforce among the fiscal 2024 filers?", corpus, transport,
        limits=kwargs.pop("limits", _tight_limits(max_provider_attempts=40, max_tokens=400_000)),
        concurrency=concurrency, **kwargs,
    )
    return result, transport


def _comparable(report):
    return {key: value for key, value in report.items()
            if key not in {"latency_seconds", "concurrency", "peak_committed_tokens", "timing"}}


def test_four_workers_produce_the_same_report_as_one():
    one, serial = _concurrent_run(1)
    four, parallel = _concurrent_run(4)
    assert serial.max_inflight == 1 and parallel.max_inflight > 1       # the calls really overlapped
    assert _comparable(four.report) == _comparable(one.report)
    assert four.response.answer == one.response.answer
    assert [task["task_id"] for task in four.report["tasks"]] == [task["task_id"] for task in one.report["tasks"]]
    assert four.report["concurrency"] == 4 and one.report["concurrency"] == 1
    assert any(task["depth"] == 2 and task["status"] == "completed" for task in four.report["tasks"])


def test_concurrent_progress_lines_and_trace_come_back_in_task_order():
    lines = []
    four, _ = _concurrent_run(4, progress=lines.append)
    order = [line.split("]")[0] for line in lines if line.startswith("[investigate")]
    names = [item.split()[1] for item in order]
    assert names[:6] == ["p1", "p2", "p3", "p4", "p5", "p6"]
    providers = [event["task_id"] for event in four.trace if event.get("event") == "provider" and event["stage"] == "investigate"]
    assert providers[:6] == ["p1", "p2", "p3", "p4", "p5", "p6"]


def test_follow_ups_of_one_root_are_never_in_the_same_round():
    # Two follow-ups of the same parent run one after the other, so the second sees the first one's findings.
    filings = [ALPHA]
    chunk = _chunk(ALPHA, "Alpha reported pricing of 10 and cloud revenue of 5.", "c-alp")
    follow = [{"objective": "Cloud", "queries": ["cloud"], "document_ids": None, "evidence_ids": None},
              {"objective": "Outlook", "queries": ["outlook"], "document_ids": None, "evidence_ids": None}]
    script = [_plan(), _analysis([_finding("Alpha priced goods.", "c-alp")], follow),
              _analysis([_finding("Alpha cloud revenue was 5.", "c-alp")]),
              _analysis([_finding("Alpha outlook is stable.", "c-alp")]),
              "Alpha priced goods. [chunk:c-alp]"]
    result, transport = _run("What did Alpha Industries report about pricing in 2024?", filings, [chunk], script,
                             [("pricing", [_hit(chunk)]), ("cloud", [_hit(chunk)]), ("outlook", [_hit(chunk)])],
                             concurrency=4, limits=_limits(max_depth=2))
    users = _users(transport)
    assert "Alpha cloud revenue was 5." in users[3]            # the second follow-up carries the first one's result
    assert result.report["concurrency"] == 4


def test_the_budget_never_admits_more_than_the_limits_with_calls_in_flight():
    from evidenceroute.research.rlm.limits import BudgetExceeded
    for limits, expected in ((ResourceLimits(max_tokens=10_000, max_provider_attempts=100), 6),
                             (ResourceLimits(max_tokens=1_000_000, max_provider_attempts=4), 4)):
        budget = Budget(limits)
        admitted, rejected = [], []
        arrive, release = _threading.Barrier(9), _threading.Event()

        def worker():
            try:
                hold = budget.hold(1000, 500)
                budget.begin_provider_attempt(1000, 500, hold=hold)
            except BudgetExceeded:
                rejected.append(1)
                arrive.wait(timeout=5)
                return
            admitted.append(1)
            arrive.wait(timeout=5)
            release.wait(timeout=5)
            budget.add_usage(800, 300, estimated_input=1000, reserved_output=500)

        threads = [_threading.Thread(target=worker) for _ in range(8)]
        for thread in threads:
            thread.start()
        arrive.wait(timeout=5)
        committed = budget.input_tokens + budget.output_tokens + budget.held_tokens + budget.inflight_tokens
        assert len(admitted) == expected and len(rejected) == 8 - expected
        assert committed <= limits.max_tokens and budget.provider_attempts == expected
        release.set()
        for thread in threads:
            thread.join()
        assert budget.inflight_tokens == 0 and budget.held_tokens == 0 and budget.held_attempts == 0
        assert budget.input_tokens == 800 * expected and budget.peak_committed_tokens <= limits.max_tokens


def test_a_hold_is_released_when_its_call_is_refused_or_fails():
    from evidenceroute.research.rlm.limits import BudgetExceeded
    budget = Budget(ResourceLimits(max_tokens=100_000, max_provider_attempts=10))
    hold = budget.hold(1000, 500)
    assert budget.held_attempts == 1 and budget.held_tokens == 1500
    budget.release_hold(hold)
    budget.release_hold(hold)                      # releasing twice changes nothing
    assert budget.held_attempts == 0 and budget.held_tokens == 0
    with pytest.raises(BudgetExceeded):
        budget.hold(200_000, 500)
    assert budget.held_tokens == 0


def test_a_failing_transport_releases_its_reservation():
    class Boom:
        def send(self, payload, *, timeout_seconds):
            raise RuntimeError("boom")

    budget = Budget(_limits())
    with pytest.raises(RuntimeError):
        JsonClient(Boom(), "m").complete_json(stage="investigate", system="s", user="u", budget=budget, trace=[],
                                              task_id="t", max_output_tokens=500)
    assert budget.inflight_tokens == 0


def test_throttling_stays_retryable_under_concurrency():
    attempts = {}

    def respond(user):
        if "Task: p2" in user:
            attempts["p2"] = attempts.get("p2", 0) + 1
            if attempts["p2"] == 1:
                return ProviderTransportError("aws_throttled", retryable=True)
        return _respond(user)

    class Throttling(_KeyedTransport):
        def send(self, payload, *, timeout_seconds):
            reply = self.respond(payload["messages"][0]["content"][0]["text"])
            if isinstance(reply, ProviderTransportError):
                raise reply
            return super().send(payload, timeout_seconds=timeout_seconds)

    result, _ = _concurrent_run(4, transport=Throttling(respond, hold=0.01), sleep=lambda seconds: None)
    assert result.report["coverage_status"] == "complete" and attempts["p2"] >= 2


# --- Step-2 fixes ------------------------------------------------------------------------------------------

import time as _time  # noqa: E402

from evidenceroute.research.rlm import verify as claim_check  # noqa: E402
from evidenceroute.research.rlm.sentences import split_sentences  # noqa: E402
from evidenceroute.research.rlm.workflow import (  # noqa: E402
    _check_totals, _clean_sentences, _coverage_status, _insert_after_lead,
)

# Sentences taken from the corpus-q1-r4, cyber-history-r2 and bench-q058-r3b answers.
_CISCO = ('Cisco reported in fiscal 2022 that industry-wide component shortages negatively impacted product gross margin '
          'by 2.1 percentage points through freight, expedites, and higher component costs, then disclosed in fiscal 2023 '
          '"an overall improvement in supply constraints" [chunk:c3ebf0a790ee7358e99cabb9] [chunk:beda26a653e0b300bbce7740].')
_INTEL = ('Intel focused on critical capabilities, achieving approximately $0.8 billion in annual pre-tax cost savings with '
          'total project costs of approximately $2.2 billion [chunk:8eb6db5b7a80fd4e88f63bc8].')
_BOFA = ('BANK OF AMERICA CORP /DE/ employed approximately 213,000 employees at December 31, 2024, unchanged from December 31, '
         '2023 [chunk:6a5c90e292d860804577d391] [chunk:dbfeee93198e50a26bbd387d].')


@pytest.mark.parametrize("text", [_CISCO, _INTEL, _BOFA,
                                  "Apple Inc. reported sales in the U.S. of approx. 3.1 percent vs. peers, e.g. in fiscal 2024 [chunk:a].",
                                  "Costco Wholesale Corp. and Co. Ltd. were reviewed in No. 5 of the series [chunk:a]."])
def test_sentence_splitter_keeps_abbreviations_decimals_and_amounts_whole(text):
    assert split_sentences(text) == [text]


def test_sentence_splitter_splits_real_boundaries_and_keeps_markers_with_their_sentence():
    text = "Cisco rose 2.1 points in fiscal 2022. Intel fell $2.2 billion [chunk:a] [chunk:b]. Then more. (Note) done."
    assert split_sentences(text) == [
        "Cisco rose 2.1 points in fiscal 2022.", "Intel fell $2.2 billion [chunk:a] [chunk:b].", "Then more.", "(Note) done.",
    ]
    assert split_sentences("Revenue grew in fiscal 2024. and continued") == ["Revenue grew in fiscal 2024. and continued"]
    assert split_sentences("- First bullet. Second one.") == ["First bullet.", "Second one."]


# 1. counts
def _scope(tickers=25, years=(2023, 2024)):
    filings = [_filing(f"T{n:02d}", year, f"Company {n:02d} Inc.") for n in range(tickers) for year in years]
    return resolve_scope("every company", None, filings, set())


@pytest.mark.parametrize("sentence,expected", [
    ("All 50 companies disclosed third-party risk.", "All 25 companies disclosed third-party risk."),
    ("All fifty companies disclosed it.", "All 25 companies disclosed it."),
    ("Each of the 50 reviewed companies did.", "Each of the 25 reviewed companies did."),
    ("All 25 filings described it.", "All 50 filings described it."),
    ("All 30 companies disclosed it.", "All reviewed companies disclosed it."),
    ("All 50 annual reports said so.", "All 50 annual reports said so."),
    ("All 25 companies disclosed it.", "All 25 companies disclosed it."),
    ("Only 20 of the 25 companies disclosed it.", "Only 20 of the 25 companies disclosed it."),
])
def test_total_claims_are_checked_against_the_scope_counts(sentence, expected):
    state = RunState()
    assert _check_totals(sentence, _scope(), state) == expected
    assert bool(state.count_fixes) == (sentence != expected)


def test_a_total_that_cannot_be_mapped_is_softened_and_the_scope_line_reaches_the_prompt():
    scope = _scope(tickers=25, years=(2024,))          # 25 companies and 25 filings
    state = RunState()
    assert _check_totals("All 50 companies agree.", scope, state) == "All reviewed companies agree."
    assert state.count_fixes[0]["kind"] == "softened"
    from evidenceroute.research.rlm.workflow import _coverage_note
    text = _coverage_note(RunState(), _scope())
    assert "Scope: 25 companies, 50 filings" in text and "fiscal years 2023, 2024" in text and "use these exact counts" in text
    assert "use these exact counts" not in _coverage_note(RunState(), _scope(), final=True)


# 4. sentence cleanup
_TOPIC_PARAGRAPH = (
    "**Networking and Hardware Equipment** showed measurable easing followed by residual exposure. " + _CISCO)
_LIMITS_PARAGRAPH = (
    "**Evidence Limitations** constrain several conclusions. The reviewed excerpts did not show capacity expansion "
    "agreements or quantitative changes in manufacturing capacity commitments with any foundry partner for AMD across the "
    "three fiscal years, beyond the previously disclosed GlobalFoundries WSA and the general prepayment increases noted in "
    "fiscal 2022. The absence of supply chain disruption disclosures in reviewed excerpts for UnitedHealth Group does not "
    "establish that the 2023 filing contains no such disclosure elsewhere [chunk:061b6d17accc2c624e9cf598]. "
    "The reviewed excerpts from Visa's Management Discussion and Analysis sections for fiscal 2022, 2023, and 2024 do not "
    "contain any disclosures about supply chain disruptions [chunk:3e272c7688b202114578e049]. "
    "The reviewed excerpts from Visa's Management Discussion and Analysis sections for fiscal 2022, 2023, and 2024 do not "
    "contain any disclosures about supply chain disruptions, focusing instead on client incentives and legal matters "
    "[chunk:d96270c64411893257102937].")


def _corpus_scope():
    companies = [("AMD", "Advanced Micro Devices, Inc."), ("UNH", "UnitedHealth Group"), ("V", "Visa Inc."),
                 ("CSCO", "Cisco Systems, Inc.")]
    return resolve_scope("every company", None, [_filing(t, 2024, name) for t, name in companies], set())


def test_corpus_q1_r4_answer_loses_the_uncited_agreement_sentence_and_the_repeat_but_keeps_topic_sentences():
    state = RunState()
    cleaned = _clean_sentences(_TOPIC_PARAGRAPH + "\n\n" + _LIMITS_PARAGRAPH, _corpus_scope(), state)
    assert "GlobalFoundries" not in cleaned                                        # uncited, digits and an agreement term
    assert cleaned.count("Visa's Management Discussion") == 1                       # the longer repeat is dropped
    assert "focusing instead" not in cleaned
    assert "**Networking and Hardware Equipment** showed measurable easing followed by residual exposure." in cleaned
    assert "**Evidence Limitations** constrain several conclusions." in cleaned     # topic sentence, cited paragraph
    assert "The absence of supply chain disruption disclosures" in cleaned          # hedged and cited
    assert state.sentence_cleanup["uncited_removed"] == 1 and state.sentence_cleanup["duplicate_removed"] == 1
    assert state.sentence_cleanup["details"][0]["text"].startswith("The reviewed excerpts did not show capacity")


@pytest.mark.parametrize("sentence,dropped", [
    ("Visa reached 12 agreements with suppliers. Cisco rose [chunk:a].", True),
    ("Cisco signed a partnership with a foundry. Cisco rose [chunk:a].", True),
    ("Visa saw easing across the period. Cisco rose [chunk:a].", False),          # names a company, next sentence cited
    ("Visa saw easing across the period. A closing remark. Cisco rose [chunk:a].", True),   # next sentence uncited
    ("The reviewed excerpts did not show Visa disclosures. Cisco rose [chunk:a].", False),  # hedged
    ("Themes were mixed overall. Cisco rose [chunk:a].", False),
])
def test_uncited_sentences_are_dropped_only_when_they_state_facts(sentence, dropped):
    scope = _corpus_scope()
    cleaned = _clean_sentences(sentence, scope, RunState())
    first = sentence.split(". ")[0]
    assert (first not in cleaned) == dropped


# 2. claim check on sentences
def _verify_chunk(text, cid="c1", year=2024):
    return _chunk(ALPHA if year == 2024 else ALPHA_2023, text, cid)


def test_units_are_sentences_that_use_their_own_citations_or_their_lines():
    answer = ("# Title\n\nAlpha rose 5 percent [chunk:a]. Beta fell [chunk:b]. Gamma stayed flat.\n"
              "- Bullet one [chunk:c]. Bullet two.\n| Co | Val | Src |\n|---|---|---|\n| X | 1 | [chunk:d] |")
    units = claim_check.published_units(answer)
    assert [(unit.text.strip(), unit.chunk_ids) for unit in units] == [
        ("Alpha rose 5 percent [chunk:a].", ("a",)), ("Beta fell [chunk:b].", ("b",)),
        ("Gamma stayed flat.", ("a", "b")), ("Bullet one [chunk:c].", ("c",)), ("Bullet two.", ("c",)),
        ("| X | 1 | [chunk:d] |", ("d",)),
    ]
    assert units[-1].row


def test_windows_pick_the_best_matching_sentence_and_short_chunks_go_whole():
    filler = "Unrelated boilerplate sentence about general operations. " * 60
    text = filler + "Alpha employed 2.1 million people at year end. " + filler
    start, end, score = claim_check.best_window(text, "Alpha employed 2.1 million people")
    assert end - start == claim_check.WINDOW_CHARS and "2.1 million people" in text[start:end] and score > 0
    assert claim_check.best_window("Short text.", "anything") == (0, 11, 0)


def _many_units(count):
    chunks = {f"c{i}": _verify_chunk("Alpha statement number %d. " % i * 8, f"c{i}") for i in range(10)}
    units = [claim_check.Unit(0, 0, 10, f"Claim {i} reported {i + 3} items [chunk:c{i % 10}].", (f"c{i % 10}",))
             for i in range(count)]
    for number, unit in enumerate(units):
        unit.line = number
    return units, chunks


def test_many_sentences_pack_into_few_calls_and_the_riskiest_come_first_when_the_cap_binds():
    units, chunks = _many_units(60)
    calls = claim_check.build_calls(units, chunks, input_tokens=7000, max_calls=8)
    assert 1 <= len(calls) <= 2 and sum(len(call.units) for call in calls) == 60
    for call in calls:
        labels = [line.split("]")[0] for line in call.user.split("Units:")[0].splitlines() if line.startswith("[S")]
        assert len(labels) == len(set(labels))
    units[5].text = "Every one of the filings said so, and 99 changed [chunk:c5]."
    units[7].text = "A plain statement [chunk:c7]."
    capped = claim_check.build_calls(units, chunks, input_tokens=600, max_calls=1)
    assert 5 in capped[0].units and 7 not in capped[0].units
    assert len(capped[0].units) < 60


def test_only_unsupported_removes_text_and_partial_units_are_published_without_a_tag():
    answer = "Alpha rose [chunk:a]. Beta fell [chunk:b]. Gamma stayed flat [chunk:c]. Delta moved [chunk:d].\n- Only [chunk:e]."
    units = claim_check.published_units(answer)
    for unit, verdict in zip(units, ["partial", "unsupported", None, "supported", "unsupported"]):
        unit.verdict = verdict
    assert claim_check.apply_verdicts(answer, units).strip() == (
        "Alpha rose [chunk:a]. Gamma stayed flat [chunk:c]. Delta moved [chunk:d].")
    rows = "| A | x [chunk:a] |\n| B | y [chunk:b] |"
    cells = claim_check.published_units(rows)
    cells[0].verdict, cells[1].verdict = "partial", "unsupported"
    assert claim_check.apply_verdicts(rows, cells) == "| A | x [chunk:a] |\n"


def test_verification_calls_run_concurrently_on_the_shared_pool_and_check_more_than_three_units():
    sentences = " ".join(f"Alpha reported {number} widgets in segment {number}. [chunk:c-alp]" for number in range(1, 30))
    chunk = _chunk(ALPHA, " ".join(f"Alpha reported {n} widgets in segment {n}." for n in range(1, 30)), "c-alp")
    seen = {"now": 0, "peak": 0}
    lock = _threading.Lock()

    def verdicts(user):
        numbers = [int(item) for item in _re.findall(r"^U(\d+) ", user, _re.MULTILINE)]
        return {"verdicts": [{"unit": number, "verdict": "supported", "reason": "ok"} for number in numbers]}

    class Pooled(_KeyedTransport):
        def send(self, payload, *, timeout_seconds):
            user = payload["messages"][0]["content"][0]["text"]
            if "Units:" in user:
                with lock:
                    seen["now"] += 1
                    seen["peak"] = max(seen["peak"], seen["now"])
                _time.sleep(0.05)
                with lock:
                    seen["now"] -= 1
            return super().send(payload, timeout_seconds=timeout_seconds)

    def respond(user):
        if "Catalog:" in user:
            return _plan()
        if "Units:" in user:
            return verdicts(user)
        if "Stage: final answer" in user:
            return sentences
        return _analysis([_finding("Alpha reported widgets.", "c-alp")])

    transport = Pooled(respond)
    corpus = CorpusView([ALPHA], [chunk], retriever=MapRetriever([("pricing", [_hit(chunk)])]))
    monkeypatched = claim_check.MAX_UNITS_PER_CALL
    claim_check.MAX_UNITS_PER_CALL = 10
    try:
        result = run_research("What did Alpha Industries report about pricing?", corpus, transport, limits=_limits(),
                              verify=True, concurrency=4)
    finally:
        claim_check.MAX_UNITS_PER_CALL = monkeypatched
    record = result.report["verification"]
    assert record["calls"] == 3 and record["supported"] == 29 and record["unchecked"] == 0
    assert seen["peak"] > 1 and result.response.verification_status == "supported"


# 3. novelty
_STRICT_2023 = "Alpha relies on third party vendors to host its systems and any failure of those vendors could disrupt operations."
_STRICT_2024 = "Alpha relies on third party vendors to host its systems and any failure of those vendors could disrupt operations."


def _unchanged_run(earlier_text, claim, **kwargs):
    new = _chunk(ALPHA, _STRICT_2024, "c24")
    old = _chunk(ALPHA_2023, earlier_text, "c23")
    script = [_plan(query="vendors"), _analysis([_finding(claim, "c24")]), "Alpha relies on vendors. [chunk:c24]"]
    return _run("How did Alpha Industries describe vendor risk in 2023 and 2024?", [ALPHA_2023, ALPHA], [new, old], script,
                [("vendors", [_hit(new), _hit(old)])], **kwargs)


_EDITED_2023 = "Alpha depends on third party vendors to host certain systems and any failure of those vendors could disrupt its operations."
_OTHER_2023 = "Alpha designs industrial pumps and sells them to municipal water customers across several regions."


@pytest.mark.parametrize("claim,earlier,outcome,withheld", [
    ("The vendor risk language is identical in both years.", _STRICT_2023, "duplicate", False),
    ("The vendor risk language is identical in both years.", _EDITED_2023, "modified", True),
    ("The vendor risk language is identical in both years.", _OTHER_2023, "new", True),
    ("The vendor risk language is substantially similar in both years.", _EDITED_2023, "modified", False),
    ("The vendor risk language is substantially similar in both years.", _OTHER_2023, "new", True),
    ("The vendor risk disclosure remained consistent language across years.", _STRICT_2023, "duplicate", False),
])
def test_unchanged_wording_claims_are_checked_strictly_or_loosely(claim, earlier, outcome, withheld):
    result, _ = _unchanged_run(earlier, claim)
    check, = result.report["novelty_checks"]
    assert check["outcome"] == outcome and check["kind"] in {"strict", "loose"}
    finding = result.report["local_answers"][0]["findings"][0]
    assert bool(finding["uncertainty"]) == withheld
    if withheld:
        assert "not confirmed" in finding["uncertainty"]
    elif outcome != "new":
        assert {item["chunk_id"] for item in finding["evidence"]} == {"c24", "c23"}


@pytest.mark.parametrize("claim,kind", [
    ("The labor market remained tight.", None),
    ("Alpha's disclosure language remained substantively unchanged.", "loose"),
    ("Alpha used identical language.", "strict"), ("The text is word-for-word the same.", "strict"),
    ("There was no new language and the wording is verbatim.", "strict"),
    ("Alpha added a new risk factor.", "change"), ("Alpha added new language that is otherwise identical.", "change"),
])
def test_claim_kinds_ignore_plain_remained_and_separate_strict_from_loose(claim, kind):
    from evidenceroute.research.rlm.novelty import claim_kind
    assert claim_kind(claim) == kind


def test_novelty_still_runs_when_research_stopped_for_the_synthesis_reserve():
    result, _ = _novelty_run(_PORTS_2024, limits=_limits(max_provider_attempts=3))
    assert result.report["incomplete"]["stopped_reason"] in {"synthesis_reserved", None, "provider_attempt_limit"}
    assert [check["outcome"] for check in result.report["novelty_checks"]] == ["duplicate"]


def test_findings_citing_both_years_are_compared_against_the_cited_earlier_chunk_for_free():
    new = _chunk(ALPHA, _PORTS_2024, "c24")
    old = _chunk(ALPHA_2023, _PORTS_2023_MODIFIED, "c23")
    script = [_plan(query="supply"), _analysis([_finding("Alpha added port closure disruption language in FY2024.", "c24", "c23")]),
              "Alpha reported disruptions. [chunk:c24]"]
    base, _ = _run(_NOVELTY_QUESTION, [ALPHA_2023, ALPHA], [new, old], list(script), [("supply", [_hit(new), _hit(old)])])
    check, = base.report["novelty_checks"]
    assert check["outcome"] == "modified" and check["chunk_id"] == "c23"


def test_the_novelty_reserve_keeps_operations_that_research_cannot_spend():
    budget = Budget(_limits(max_corpus_operations=10))
    budget.corpus_reserve = 4
    for _ in range(6):
        budget.begin_corpus_operation()
    with pytest.raises(Exception, match="corpus_operation_limit"):
        budget.begin_corpus_operation()
    for _ in range(4):
        budget.begin_local_operation()
    with pytest.raises(Exception, match="corpus_operation_limit"):
        budget.begin_local_operation()


def test_the_audit_script_flags_a_duplicate_claim_the_answer_still_calls_new():
    import importlib.util
    spec = importlib.util.spec_from_file_location("novelty_audit", Path(__file__).parents[1] / "examples" / "novelty_audit.py")
    audit = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(audit)
    report = {"answer": "Alpha introduced new port closure risk language in FY2024. Beta stayed identical.",
              "scope": {"assigned_documents": [{"ticker": "ALP", "company_name": "Alpha Industries Inc."},
                                               {"ticker": "BET", "company_name": "Beta Mills Corp"}]},
              "novelty_checks": [
                  {"claim": "Alpha introduced new port closure risk language in FY2024.", "kind": "change",
                   "ticker": "ALP", "outcome": "duplicate", "score": 1.0},
                  {"claim": "Beta wording is identical between years.", "kind": "strict", "ticker": "BET",
                   "outcome": "modified", "score": 0.7}]}
    rows = audit.audit_rows(report)
    assert [row["flag"] for row in rows] == [True, True]


# 5. coverage
def test_omitted_conclusions_alone_do_not_make_a_run_partial_but_an_uncited_company_does():
    scope = resolve_scope("Alpha and Beta 2024", None, [ALPHA, BETA], set())
    state = _status_state(synthesis_omissions=3)
    state.delivered = {ALPHA.document_id, BETA.document_id}
    alpha = _chunk(ALPHA, "a", "c1")
    beta = _chunk(BETA, "b", "c2")
    state.local_answers = {"p1": [Finding("A claim.", (alpha,)), Finding("B claim.", (beta,))]}
    assert _coverage_status(state, scope, [alpha, beta]) == ("complete", [])
    status, reasons = _coverage_status(state, scope, [alpha])
    assert status == "partial" and "Beta Mills Corp" in reasons[0] and "no published citation" in reasons[0]


def test_the_coverage_line_prints_the_omission_count_as_information():
    from evidenceroute.research.rlm.workflow import _coverage_note
    scope = resolve_scope("Alpha 2024", None, [ALPHA], set())
    state = _status_state(synthesis_omissions=16)
    assert "Synthesis omitted 16 local conclusion(s) from its context." in _coverage_note(state, scope, final=True)


# 6. host table
def test_the_host_table_lands_after_the_headline_and_lead_paragraph():
    table = "| A | B |\n|---|---|\n| 1 | 2 |"
    answer = "# Walmart is largest\n\nWalmart leads with 2.1 million [chunk:a].\n\nMore detail [chunk:b]."
    assert _insert_after_lead(answer, table) == (
        "# Walmart is largest\n\nWalmart leads with 2.1 million [chunk:a].\n\n" + table + "\n\nMore detail [chunk:b].")
    banner = "**Partial answer**\n\n## Head\n\nLead [chunk:a].\n\nRest."
    assert _insert_after_lead(banner, table).splitlines()[6:9] == table.splitlines()
    assert _insert_after_lead("Only lead [chunk:a].", table) == "Only lead [chunk:a].\n\n" + table


def test_the_final_prompt_asks_for_context_not_a_value_list_when_the_host_table_exists():
    system, _ = synthesize_prompt("Which is largest?", [], final=True, output_tokens=2000, coverage_facts="", aliases={},
                                  host_values="1. A: 5")
    assert "do not list values per company" in system.lower() and "range, industry or sector" in system
    plain, _ = synthesize_prompt("Which is largest?", [], final=True, output_tokens=2000, coverage_facts="", aliases={})
    assert "range or sector" not in plain
    retry, _ = final_retry_prompt("Host-verified values (authoritative ordering):\n1. A: 5", 2000)
    assert "range, industry or sector" in retry


def test_the_published_table_follows_the_lead_paragraph_in_a_real_run():
    findings = [None, _valued("Beta has 2.1 million.", "c-bet", 2.1, "million employees", "about 2.1 million people"), None]
    result, _ = _ranking_run(findings, reply="# Beta is largest\n\nBeta has the largest workforce [chunk:c-bet].\n\nAlpha is smaller [chunk:c-alp].")
    lines = result.response.answer.splitlines()
    assert lines[0] == "# Beta is largest" and lines[2].startswith("Beta has the largest") and "Host-verified values" in lines[4]


def test_a_quote_spliced_across_a_chunk_boundary_is_accepted_when_the_figure_is_in_the_cited_chunk():
    from evidenceroute.research.rlm.values import validate_value
    chunk = _chunk(ALPHA, "December 29, 2024 and December 31, 2023 the number of employees was approximately:\n"
                          "| 2024 | 2023\nEmployees (1) | 139,800 | | 134,400 |\nFull-time equivalent (FTE) positions (2) | 138,100 |", "c1")
    raw = {"metric": "employees", "number": 139800, "unit": "employees", "as_of": "December 29, 2024", "evidence_id": "c1",
           "quote": "As of December 29, 2024 and December 31, 2023 the number of employees was approximately: "
                    "| 2024 | 2023 Employees (1) | 139,800 | | 134,400 |"}
    record, reason = validate_value(raw, {"c1": chunk}, None)
    assert reason == "ok" and record["quote_mismatch"] is True and record["value"] == 139800.0 and record["display"] == "139,800 employees"
    exact, _ = validate_value({**raw, "quote": "Employees (1) | 139,800"}, {"c1": chunk}, None)
    assert exact["quote_mismatch"] is False
    assert validate_value({**raw, "number": 150000}, {"c1": chunk}, None)[1] == "number_not_in_quote"
    assert validate_value({**raw, "unit": "billion employees"}, {"c1": chunk}, None)[1] == "scale_mismatch"
    other = _chunk(ALPHA, "The company had 138,100 FTE positions.", "c2")
    assert validate_value(raw, {"c2": other}, None)[1] == "evidence_not_delivered"
    assert validate_value({**raw, "evidence_id": "c2"}, {"c2": other}, None)[1] == "quote_not_in_passage"


# 7. overlapped retrieval
class _SlowRetriever(MapRetriever):
    def __init__(self, pairs, delay):
        super().__init__(pairs)
        self.delay, self.threads = delay, set()

    def search(self, query, top_k=10, filters=None):
        self.threads.add(_threading.current_thread().name)
        _time.sleep(self.delay)
        return super().search(query, top_k, filters)


def _overlap_run(concurrency, *, retrieval=0.05, call=0.2, count=8, overlap=True, retriever=None):
    filings, chunks, _ = _many_companies(count)
    pairs = [("employees", [_hit(chunk) for chunk in chunks])]
    retriever = retriever or _SlowRetriever(pairs, retrieval)
    transport = _KeyedTransport(_respond, hold=call)
    corpus = CorpusView(filings, chunks, retriever=retriever)
    result = run_research(
        "Which company has the largest workforce among the fiscal 2024 filers?", corpus, transport,
        limits=_tight_limits(max_provider_attempts=60, max_tokens=500_000, max_depth=1),
        concurrency=concurrency, overlap=overlap,
    )
    return result, retriever


def test_overlapped_retrieval_finishes_a_wave_near_its_slowest_call():
    serial, _ = _overlap_run(1)
    rounds, _ = _overlap_run(4, overlap=False)
    overlapped, retriever = _overlap_run(4)
    wall = lambda run: run.report["timing"]["investigation_wall_seconds"]  # noqa: E731
    assert overlapped.report["timing"]["overlapped_waves"] >= 1 and rounds.report["timing"]["overlapped_waves"] == 0
    assert wall(overlapped) < wall(serial) * 0.6
    assert wall(overlapped) < wall(rounds)
    # Calls are 0.2 s each, 8 tasks on 4 workers, retrieval is 0.05 s per task on one thread.
    assert wall(overlapped) < 8 * 0.05 + 2 * 0.2 + 0.6
    assert any(name == "rlm-retrieval" for name in retriever.threads)
    assert overlapped.report["timing"]["retrieval_seconds"] > 0.3 and overlapped.report["timing"]["call_seconds_max"] >= 0.2
    assert _comparable(overlapped.report) == _comparable(serial.report)


def test_a_failing_overlap_path_finishes_the_wave_sequentially(monkeypatch):
    import evidenceroute.research.rlm.workflow as workflow
    real = workflow._prepare_task
    calls = {"count": 0}

    def flaky(*args, **kwargs):
        calls["count"] += 1
        if calls["count"] == 3 and _threading.current_thread().name == "rlm-retrieval":
            raise RuntimeError("index handle is not usable from this thread")
        return real(*args, **kwargs)

    monkeypatch.setattr(workflow, "_prepare_task", flaky)
    baseline, _ = _overlap_run(1, retrieval=0, call=0)
    calls["count"] = 0
    result, _ = _overlap_run(4, retrieval=0, call=0)
    assert result.report["timing"]["overlap_fallbacks"] >= 1
    assert any(event.get("event") == "overlap_failed" and "RuntimeError" in event["error"] for event in result.trace)
    assert _comparable(result.report) == _comparable(baseline.report)
    assert result.report["coverage"]["analyzed_documents"] == baseline.report["coverage"]["analyzed_documents"]


def test_a_stopped_wave_releases_every_held_call():
    result, _ = _overlap_run(4, retrieval=0, call=0.01, count=8)
    budget_report = result.report
    assert budget_report["provider_attempts"] > 0
    stop, _ = _overlap_run(4, retrieval=0, call=0.01, count=8)
    assert stop.report["tasks"]


# --- Years are not facts in the uncited-sentence test ------------------------------------------------------

@pytest.mark.parametrize("sentence,only_years", [
    ("JPMorgan Chase's supply chain disclosures remained limited across fiscal 2022, 2023, and 2024.", True),
    ("Goldman Sachs described vendor reliance in FY2022, FY 2023 and FY2024.", True),
    ("The majority of companies disclosed similar risks in both FY2023 and FY2024.", True),
    ("A subset of companies added governance sections in fiscal year 2024, often under the new Item 1C requirement.", True),
    ("Items 1A and 7 were reviewed for fiscal 2023.", True),
    ("A subset added 12 sections under Item 1C.", False),
    ("Disclosures changed between 2022–2024 and fiscal 2022-2024.", True),
    ("Intel spent $2.2 billion over fiscal years 2023 and 2024.", False),
    ("Revenue rose 3.1 percent in 2024.", False),
    ("Costco had 333,000 employees in 2024.", False),
    ("The filing was dated December 31, 2024.", False),
    ("All 50 companies disclosed it.", False),
])
def test_years_do_not_make_an_uncited_sentence_factual(sentence, only_years):
    from evidenceroute.research.rlm.workflow import _has_fact_digits
    assert _has_fact_digits(sentence) is (not only_years)


def test_year_only_topic_sentences_survive_when_the_next_sentence_is_cited():
    scope = _corpus_scope()
    scope = resolve_scope("every company", None, [*scope.filings, _filing("JPM", 2024, "JPMorgan Chase & Co"),
                                                  _filing("GS", 2024, "Goldman Sachs Group Inc")], set())
    paragraph = ("JPMorgan Chase's supply chain disruption disclosures remained limited across fiscal 2022, 2023, and 2024. "
                 "JPMorgan Chase referenced vendors only in broader risk discussions [chunk:a]. "
                 "Goldman Sachs disclosed persistent third-party risks in FY2022, FY2023 and FY2024. "
                 "Goldman Sachs described vendor oversight [chunk:b].")
    state = RunState()
    cleaned = _clean_sentences(paragraph, scope, state)
    assert cleaned == paragraph and state.sentence_cleanup["uncited_removed"] == 0
    lone = "Goldman Sachs disclosed persistent third-party risks in FY2022, FY2023 and FY2024. A closing remark. Done [chunk:b]."
    assert "Goldman Sachs disclosed persistent" not in _clean_sentences(lone, scope, RunState())   # next sentence uncited
    cyber = ("The majority of companies disclosed similar risks in both FY2023 and FY2024 with minimal changes. "
             "Apple described vendors [chunk:a].\nA subset of companies introduced new governance sections in FY2024. "
             "Costco added Item 1C [chunk:b].")
    assert _clean_sentences(cyber, scope, RunState()) == cyber


def test_amounts_agreements_and_counts_are_still_removed_next_to_years():
    scope = _corpus_scope()
    for text in ("AMD kept a GlobalFoundries WSA in fiscal 2022. Visa saw easing [chunk:a].",
                 "All 50 companies disclosed it in FY2024. Visa saw easing [chunk:a].",
                 "Cisco lost $2.2 billion in fiscal 2023. Visa saw easing [chunk:a]."):
        assert _clean_sentences(text, scope, RunState()) == "Visa saw easing [chunk:a]."


# --- Step 3: small insertions, negated claims, group counts ---------------------------------------------------

_THREATS_2023 = ("Alpha faces cyber threats from third party vendors including ransomware, malware, denial of service "
                 "attacks, social engineering and other attacks that could disrupt its operations and harm its business.")
_THREATS_2024 = ("Alpha faces cyber threats from third party vendors including ransomware, malware, denial of service "
                 "attacks, social engineering, spear phishing attacks and other attacks that could disrupt its operations "
                 "and harm its business.")


def _change_run(claim, later_text, earlier_text):
    new = _chunk(ALPHA, later_text, "c24")
    old = _chunk(ALPHA_2023, earlier_text, "c23")
    script = [_plan(query="vendors"), _analysis([_finding(claim, "c24")]), "Alpha describes vendor threats. [chunk:c24]"]
    return _run("How did Alpha Industries describe vendor risk in 2023 and 2024?", [ALPHA_2023, ALPHA], [new, old], script,
                [("vendors", [_hit(new), _hit(old)])])


@pytest.mark.parametrize("claim", [
    "Alpha added 'spear phishing attacks' to its list of vendor cyber threats in FY2024.",
    "Alpha expanded its vendor cyber threat list in FY2024 to include spear phishing.",
])
def test_a_small_addition_to_a_long_passage_is_modified_not_duplicate(claim):
    from evidenceroute.research.rlm.novelty import jaccard
    assert jaccard(_THREATS_2024, _THREATS_2023) >= 0.9  # whole-passage similarity alone would say duplicate
    result, _ = _change_run(claim, _THREATS_2024, _THREATS_2023)
    check, = result.report["novelty_checks"]
    assert check["kind"] == "change" and check["outcome"] == "modified" and check["added"]
    finding = result.report["local_answers"][0]["findings"][0]
    assert not finding["uncertainty"]


def test_a_change_claim_about_repeated_text_is_still_withheld():
    result, _ = _change_run("Alpha added new vendor cyber threat language in FY2024.", _THREATS_2023, _THREATS_2023)
    check, = result.report["novelty_checks"]
    assert check["outcome"] == "duplicate"
    assert result.report["local_answers"][0]["findings"][0]["uncertainty"]


def test_a_claim_that_nothing_new_was_added_is_confirmed_by_repeated_text():
    claim = "Alpha did not introduce new vendor risk factors in FY2024 that were absent in FY2023."
    result, _ = _change_run(claim, _THREATS_2023, _THREATS_2023)
    check, = result.report["novelty_checks"]
    assert check["kind"] == "loose" and check["outcome"] == "duplicate"
    assert not result.report["local_answers"][0]["findings"][0]["uncertainty"]


@pytest.mark.parametrize("claim,kind", [
    ("Caterpillar Inc. did not introduce new AI-related risk factors in FY2024 that were absent in FY2023.", "loose"),
    ("No new risk factors were added in FY2024.", "loose"),
    ("The company's disclosure of mitigation strategies remained limited across all three fiscal years.", None),
    ("Pfizer's mitigation strategies remained consistent across all three fiscal years.", None),
    ("Alpha's risk factor language remained largely unchanged.", "loose"),
    ("Alpha introduced new language not present in FY2023 and made no material changes elsewhere.", "change"),
])
def test_negated_and_substantive_claims_are_classified(claim, kind):
    from evidenceroute.research.rlm.novelty import claim_kind
    assert claim_kind(claim) == kind


def test_quoted_phrases_and_added_words():
    from evidenceroute.research.rlm.novelty import added_words, phrase_in, quoted_phrases
    assert quoted_phrases("Visa added 'AI technologies by bad actors' and \"deepfakes\"; Meta's filing") == [
        "AI technologies by bad actors", "deepfakes"]
    assert phrase_in("spear phishing attacks", _THREATS_2024) and not phrase_in("spear phishing attacks", _THREATS_2023)
    assert {"spear", "phishing"} <= added_words(_THREATS_2024, _THREATS_2023)
    assert added_words(_THREATS_2023.replace("operations", "operations in 2024"),
                       _THREATS_2023.replace("operations", "operations in 2023")) == set()


def test_group_counts_follow_the_companies_the_paragraph_cites():
    from types import SimpleNamespace
    from evidenceroute.research.rlm.workflow import RunState, _check_group_counts
    tickers = ["CSCO", "HD", "MSFT", "V", "WMT", "AAPL"]
    allowed = {f"c{i}": SimpleNamespace(ticker=ticker) for i, ticker in enumerate(tickers)}
    scope = SimpleNamespace(filings=[SimpleNamespace(ticker=ticker) for ticker in [*tickers, *"ABCDEFGHIJKLMNOPQRS"]])
    state = RunState()
    five = " ".join(f"{t} said X [chunk:c{i}]." for i, t in enumerate(tickers[:5]))
    answer = "\n\n".join([
        f"**Confirmed:** Four companies showed disclosure in both years. {five}",
        f"Five companies changed wording. {five}",
        "Two of the companies changed wording. AAPL [chunk:c5]. CSCO [chunk:c0].",
        "| Four companies | row [chunk:c0] [chunk:c1] |",
    ])
    fixed = _check_group_counts(answer, allowed, scope, state).split("\n\n")
    assert fixed[0].startswith("**Confirmed:** Five companies showed")
    assert fixed[1].startswith("Five companies changed")
    assert fixed[2].startswith("Two of the companies") and fixed[3].startswith("| Four companies")
    assert [fix["kind"] for fix in state.count_fixes] == ["group_corrected"]


def test_sentence_cleanup_survives_a_citation_only_sentence():
    from types import SimpleNamespace
    from evidenceroute.research.rlm.workflow import RunState, _clean_sentences
    scope = SimpleNamespace(filings=[SimpleNamespace(ticker="AAPL", company_name="Apple Inc.")])
    answer = ("Apple described vendor cyber risk in both years [chunk:c1]. ; [chunk:c2]. ... "
              "Microsoft listed separate supplier security reviews and incident notification duties [chunk:c3].")
    _clean_sentences(answer, scope, RunState())  # used to raise ZeroDivisionError


# --- Issue #37: company names without spaces, stated counts, no partial tag, paragraph-end citations ------------

import csv as _csv  # noqa: E402
from types import SimpleNamespace as _NS  # noqa: E402

from evidenceroute.research.rlm.scope import _aliases, _named_tickers  # noqa: E402
from evidenceroute.research.rlm.workflow import _check_group_counts  # noqa: E402

_COMPANIES_CSV = Path(__file__).resolve().parents[2] / "data" / "companies.csv"
_REGISTRY = {row["ticker"]: row["company_name"] for row in _csv.DictReader(_COMPANIES_CSV.open(encoding="utf-8"))}


def _registry_filings(year=2024):
    return [_filing(ticker, year, name) for ticker, name in _REGISTRY.items()]


@pytest.mark.parametrize("name", ["JPMorganChase", "JPMorgan Chase", "JPMORGANCHASE", "J.P. Morgan Chase"])
def test_jpmorgan_resolves_with_or_without_spaces(name):
    question = f"Which employed more people at the end of 2024, {name} or Bank of America, and by roughly how many?"
    scope = resolve_scope(question, None, _registry_filings(), set())
    assert scope.scope_source == "explicit_companies"
    assert sorted({filing.ticker for filing in scope.filings}) == ["BAC", "JPM"]


@pytest.mark.parametrize("ticker", sorted(_REGISTRY))
def test_every_registry_alias_resolves_to_its_own_company_spaced_or_compact(ticker):
    aliases = _aliases(_REGISTRY[ticker])
    assert aliases
    for alias in aliases:
        for spelled in (alias, alias.replace(" ", ""), alias.title(), alias.replace(" ", "").upper()):
            assert _named_tickers(f"What did {spelled} report in 2024?", _REGISTRY) == [ticker], spelled


def test_compact_aliases_are_unambiguous_across_the_registry():
    forms = {}
    for ticker, name in _REGISTRY.items():
        for alias in _aliases(name):
            forms.setdefault(alias.replace(" ", ""), set()).add(ticker)
    assert all(len(tickers) == 1 for tickers in forms.values())


@pytest.mark.parametrize("text,expected", [
    ("ExxonMobil and Conoco Phillips both reported", ["COP", "XOM"]),
    ("Wal-Mart and United Health", ["UNH", "WMT"]),
    ("homedepot and goldmansachs", ["GS", "HD"]),
    ("metadata governance practices", []),
    ("artificial intelligence spending", []),
    ("applesauce and costcutting", []),
    ("a chevrolet dealership", []),
    ("a home improvement depot", []),
    ("johnson controls and general electric", []),
    ("first national bank of the united states", []),
    ("deerefield catalog", []),
    ("HDTV and AMDOCS", []),
])
def test_name_matching_stays_on_token_boundaries(text, expected):
    assert _named_tickers(text, _REGISTRY) == expected


def _count_inputs():
    scope = _NS(filings=_registry_filings())
    allowed = {f"c-{ticker.lower()}": _NS(ticker=ticker) for ticker in _REGISTRY}
    return scope, allowed


_Q059 = ("{n} companies reported fewer than 30,000 employees in their fiscal 2024 annual reports: ConocoPhillips "
         "(11,800), Advanced Micro Devices (28,000), and NVIDIA Corporation (29,600) [chunk:c-cop] [chunk:c-amd] "
         "[chunk:c-nvda]. One company (Home Depot) disclosed only a fiscal 2023 employee count [chunk:c-hd].")


def test_a_correct_count_is_not_changed_by_a_later_sentence_about_another_company():
    scope, allowed = _count_inputs()
    state = RunState()
    answer = _Q059.format(n="Three")
    assert _check_group_counts(answer, allowed, scope, state) == answer
    assert state.count_fixes == []


def test_a_wrong_count_is_corrected_to_the_companies_its_sentence_lists():
    scope, allowed = _count_inputs()
    state = RunState()
    fixed = _check_group_counts(_Q059.format(n="Four"), allowed, scope, state)
    assert fixed == _Q059.format(n="Three")
    assert state.count_fixes == [{"before": "Four companies", "after": "Three companies", "kind": "group_corrected",
                                  "expected": 3}]


def test_a_count_is_left_alone_when_named_and_cited_companies_disagree():
    scope, allowed = _count_inputs()
    state = RunState()
    answer = "Four companies employed more people than Apple: Amazon and Walmart [chunk:c-amzn] [chunk:c-wmt]."
    assert _check_group_counts(answer, allowed, scope, state) == answer and state.count_fixes == []


def test_a_fully_partial_answer_is_published_unchanged():
    answer = "Alpha rose [chunk:a]. Beta fell [chunk:b].\n| A | x [chunk:a] |"
    units = claim_check.published_units(answer)
    for unit in units:
        unit.verdict = "partial"
    assert claim_check.apply_verdicts(answer, units) == answer


# Paragraph-end citations: shapes from the q062 and q063 dev answers, then cases that must still be removed.
def _paragraph_inputs():
    scope = resolve_scope("every company", None, _registry_filings(), set())
    chunks = {
        "c1": _chunk(_filing("COP", 2024, _REGISTRY["COP"]), "x", "c1"),
        "c2": _chunk(_filing("COP", 2024, _REGISTRY["COP"]), "y", "c2"),
        "x1": _chunk(_filing("XOM", 2024, _REGISTRY["XOM"]), "z", "x1"),
        "n1": _chunk(_filing("NVDA", 2024, _REGISTRY["NVDA"]), "w", "n1"),
    }
    return scope, chunks


_MARATHON = "**ConocoPhillips** completed the acquisition of Marathon Oil Corporation in November 2024."


@pytest.mark.parametrize("paragraph", [
    _MARATHON + " The transaction was valued at $16.5 billion at close. "
                "The fair value allocation was not final [chunk:c1] [chunk:c2].",
    "**NVDA** disclosed approximately 3,700 employees in Israel as of January 28, 2024. "
    "Many were called up for military duty [chunk:n1].",
])
def test_uncited_sentences_are_kept_when_a_same_company_citation_ends_the_paragraph(paragraph):
    scope, chunks = _paragraph_inputs()
    state = RunState()
    assert _clean_sentences(paragraph, scope, state, chunks) == paragraph
    assert state.sentence_cleanup["uncited_removed"] == 0
    assert state.sentence_cleanup["kept_by_paragraph_citation"] == paragraph.count(". ")


@pytest.mark.parametrize("paragraph,removed", [
    (_MARATHON + " Fair values were provisional [chunk:c1] [chunk:x1].", _MARATHON),            # mixed companies
    ("**ExxonMobil** completed the acquisition of Pioneer on May 3, 2024. "
     "The allocation was not final [chunk:c1].", "**ExxonMobil** completed"),                   # names another company
    ("The deal was valued at $16.5 billion. ConocoPhillips had not finalized it [chunk:c1] [chunk:c2].",
     "The deal was valued"),                                                        # company named only after it
    ("**ConocoPhillips** completed it. Three companies closed deals worth $16.5 billion. It is final [chunk:c1].",
     "Three companies closed"),                                                     # a group statement
    ("The remaining 21 companies all exceeded 30,000. Visa reported 31,600 employees [chunk:c1].",
     "The remaining 21 companies"),                                                 # q059 summary sentence
    (_MARATHON + " The allocation was not final [chunk:zz].", _MARATHON),                          # unknown chunk
    (_MARATHON + " The allocation was not final [chunk:c1] [chunk:zz].", _MARATHON),               # partly unknown
    ("The allocation was not final [chunk:c1]. ConocoPhillips paid $16.5 billion in 2024.",
     "ConocoPhillips paid $16.5 billion"),                                                         # no later citation
    ("The allocation was not final [chunk:c1]. The deal closed in November 2024 for $16.5 billion. "
     "Pioneer was acquired by ExxonMobil [chunk:x1].", "The deal closed"),          # between two companies' citations
    ("ConocoPhillips had not finalized it [chunk:c1]. The deal closed in November 2024 for $16.5 billion. "
     "Its value was provisional [chunk:c2].", None),                                # kept: one company throughout
])
def test_paragraph_citations_do_not_cover_other_companies_unknown_chunks_or_trailing_text(paragraph, removed):
    scope, chunks = _paragraph_inputs()
    state = RunState()
    cleaned = _clean_sentences(paragraph, scope, state, chunks)
    if removed is None:
        assert cleaned == paragraph
    else:
        assert removed not in cleaned and state.sentence_cleanup["uncited_removed"] >= 1
        assert not any(removed in sentence for sentence in state.paragraph_covered)


def test_without_known_chunks_the_sentence_level_rule_is_unchanged():
    scope, _ = _paragraph_inputs()
    paragraph = _MARATHON + " The allocation was not final [chunk:c1]."
    assert _MARATHON not in _clean_sentences(paragraph, scope, RunState())


def test_only_paragraph_covered_sentences_are_checked_against_the_citations_that_follow_them():
    line = "Alpha rose 10 percent. Alpha cited demand [chunk:a]. Beta fell 5 percent. Beta cited costs [chunk:b]."
    uncovered = claim_check.published_units(line)
    assert [unit.chunk_ids for unit in uncovered] == [("a", "b"), ("a",), ("a", "b"), ("b",)]   # as before
    covered = claim_check.published_units(line, covered={"Alpha rose 10 percent.", "Beta fell 5 percent."})
    assert [unit.chunk_ids for unit in covered] == [("a",), ("a",), ("b",), ("b",)]
    trailing = claim_check.published_units("Alpha rose [chunk:a]. Beta fell 5 percent.", covered={"Beta fell 5 percent."})
    assert trailing[1].chunk_ids == ("a",)                       # nothing follows: the line's citations, as before


def test_a_topic_sentence_is_still_judged_against_every_citation_in_its_paragraph():
    scope, chunks = _paragraph_inputs()
    chunks["a1"] = _chunk(_filing("AAPL", 2024, _REGISTRY["AAPL"]), "u", "a1")
    paragraph = ("Four companies changed wording. Apple revised its supplier section [chunk:a1]. "
                 "NVIDIA revised its export section [chunk:n1].")
    state = RunState()
    cleaned = _clean_sentences(paragraph, scope, state, chunks)
    assert cleaned == paragraph and state.paragraph_covered == set()
    topic = claim_check.published_units(cleaned, covered=state.paragraph_covered)[0]
    assert topic.chunk_ids == ("a1", "n1")


def test_the_cleaner_records_the_sentences_a_paragraph_citation_covers():
    scope, chunks = _paragraph_inputs()
    state = RunState()
    paragraph = _MARATHON + " The allocation was not final [chunk:c1] [chunk:c2]."
    _clean_sentences(paragraph, scope, state, chunks)
    assert state.paragraph_covered == {_MARATHON}
    first = claim_check.published_units(paragraph, covered=state.paragraph_covered)[0]
    assert first.chunk_ids == ("c1", "c2")


def test_a_paragraph_lead_survives_publication_and_is_claim_checked():
    final = ("**Alpha** reported pricing of 10 in 2024. Its filing described the change [chunk:c-alp].\n"
             "- Beta reported pricing of 12. [chunk:c-bet]")
    result, _ = _verified_run(final, _verdicts((1, "supported"), (2, "supported"), (3, "supported")))
    assert "**Alpha** reported pricing of 10 in 2024." in result.response.answer
    assert result.report["sentence_cleanup"]["kept_by_paragraph_citation"] == 1
    record = result.report["verification"]
    assert record["units"] == 3 and record["supported"] == 3 and record["numbers_unmatched"] == 0


def test_a_lead_before_a_mixed_company_citation_is_still_removed_in_a_full_run():
    final = "**Alpha** reported pricing of 10 in 2024. Both described pricing [chunk:c-alp] [chunk:c-bet]."
    result, _ = _verified_run(final, _verdicts((1, "supported")))
    assert "reported pricing of 10" not in result.response.answer
    assert result.report["sentence_cleanup"]["uncited_removed"] == 1
