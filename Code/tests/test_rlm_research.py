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
from evidenceroute.research.rlm.workflow import _consolidated_findings, run_research
from evidenceroute.schemas import Chunk, Filing, RetrievalResult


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
    assert result.response.verification_status == "partial"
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


def test_all_canonical_filings_are_analyzed_before_optional_work():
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
    assert [line.split("]")[0] for line in lines] == ["[plan", "[investigate p1 Alpha Industries Inc. FY2024", "[answer answer"]
    assert all("s call" in line and "s elapsed" in line and "tokens" in line for line in lines)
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


def test_ranking_instruction_is_in_both_final_prompts():
    filing = _filing("ALP", 2024, "Alpha Industries Inc.")
    system, _user = synthesize_prompt("Which is largest?", [], final=True, output_tokens=2000,
                                      coverage_facts="", aliases={})
    retry, _ = final_retry_prompt("user", 2000)
    for prompt in (system, retry):
        assert "sorted by value" in prompt and "agree with the table" in prompt and "value was not found" in prompt
        assert "End every table row with its evidence marker" in prompt
    assert filing  # keep the helper imported for readers of the prompt tests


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


def test_ranking_table_survives_publication_only_when_each_row_is_cited():
    # The q058-r2 reply listed an uncited table; publication removed every row and left blank lines.
    filings, chunks, pairs = _companies()
    script = lambda reply: [  # noqa: E731
        _plan(), *[_analysis([_finding(f"{c.ticker} headcount.", c.chunk_id)]) for c in chunks], reply,
    ]
    header = "| Company | Employees | Date |\n|---|---|---|\n"
    lead = "Gamma has the largest workforce. [chunk:c-gam]\n\n"
    rows = [("Gamma", "14", "c-gam"), ("Beta", "12", "c-bet"), ("Alpha", "10", "c-alp")]
    uncited = lead + header + "".join(f"| {name} | {value} | FY2024 |\n" for name, value, _ in rows)
    cited = lead + header + "".join(f"| {name} | {value} | FY2024 | [chunk:{cid}] |\n" for name, value, cid in rows)
    question = "Which company has the largest workforce among the fiscal 2024 filers?"
    dropped, _ = _run(question, filings, chunks, script(uncited), pairs)
    assert "| Gamma |" not in dropped.response.answer
    assert "\n\n\n" not in dropped.response.answer
    kept, _ = _run(question, filings, chunks, script(cited), pairs)
    table = [line for line in kept.response.answer.splitlines() if line.startswith("| ")]
    assert [line.split("|")[1].strip() for line in table] == ["Company", "Gamma", "Beta", "Alpha"]
    assert all(line.rstrip().endswith("|") for line in table)
    assert {chunk.chunk_id for chunk in kept.response.citations} == {"c-gam", "c-bet", "c-alp"}
