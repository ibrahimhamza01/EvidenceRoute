"""Offline tests for the minimal RLM research path. No paid model calls."""

import json
from datetime import date

import pytest

from evidenceroute.ingestion.downloader import load_canonical_manifest
from evidenceroute.research.rlm.corpus import CorpusView
from evidenceroute.research.rlm.limits import ResourceLimits
from evidenceroute.research.rlm.partition import partition_filings
from evidenceroute.research.rlm.provider import ProviderTransportError, ScriptedTransport
from evidenceroute.research.rlm.scope import resolve_scope
from evidenceroute.research.rlm.workflow import run_research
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
        _analysis([_finding("Gamma priced goods.", "c-gam")]),
        "Should not be called.",
    ]
    result, transport = _run(
        "What pricing did every company describe in 2024?",
        filings,
        chunks,
        script,
        pairs,
        limits=_limits(max_provider_attempts=3),
    )
    users = _users(transport)
    assert len(users) == 3
    assert "ALP 2024" in users[1]
    assert "BET 2024" in users[2]
    assert "GAM 2024" not in "\n".join(users)
    assert "pondweed-followup" not in "\n".join(users)
    assert result.report["incomplete"]["stopped_reason"] == "provider_attempt_limit"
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
    assert sum("outside the authorized scope" in gap for gap in result.report["incomplete"]["unresolved"]) == 2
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


def test_distinct_follow_ups_run_breadth_first_with_ancestor_findings():
    topics = ("overview", "first", "second", "deeper")
    chunks = [_chunk(ALPHA, f"Alpha reported {topic} detail.", topic) for topic in topics]
    follow = lambda topic: {"objective": f"Find {topic} detail", "queries": [topic]}
    result, transport = _run(
        "What did Alpha Industries report?",
        [ALPHA],
        chunks,
        [
            _plan(query="overview"),
            _analysis([_finding("Prior finding from the root.", "E1")], [follow("first"), follow("second")]),
            _analysis([_finding("New finding from the parent.", "E1")], [follow("deeper")]),
            _analysis([_finding("Finding from the sibling.", "E1")]),
            _analysis([_finding("Final detail was found.", "E1")]),
            "Final detail was found. [chunk:deeper]",
        ],
        [(topic, [_hit(chunk)]) for topic, chunk in zip(topics, chunks)],
        limits=_limits(max_depth=3),
    )
    assert [task["depth"] for task in result.report["tasks"]] == [1, 2, 2, 3]
    deeper = _users(transport)[-2]
    assert "Prior finding from the root." in deeper and "New finding from the parent." in deeper
    assert "Finding from the sibling." not in deeper
    assert result.response.citations[0].chunk_id == "deeper"


def test_hierarchical_aggregation_does_not_resend_raw_passages():
    marker = "UNIQUE_MARKER_END"
    chunks = []
    for index in range(1, 5):
        text = f"Support for finding {index}. " + ("A" * 400) + " " + marker
        filing = ALPHA if index < 3 else BETA
        chunks.append(_chunk(filing, text, f"c{index}"))
    summary = "CONSOLIDATED_ONE records 1 in the first period, with " + ("supporting context " * 44).strip()
    script = [
        _plan(query="support"),
        _analysis([
            _finding("ORIGINAL_1 " + "additional background " * 100, "E1", "E2"),
            _finding("ORIGINAL_2: the other requested figure was 31.", "E2"),
        ]),
        _analysis([_finding("ORIGINAL_3", "E1"), _finding("ORIGINAL_4", "E2")]),
        {"findings": [
            _finding(summary, "chunk:E1", "[chunk:E1]", "E2"),
            _finding("CONSOLIDATED_TWO", "[chunk:E3]", "E99"),
        ]},
        "## Synthesis\n\nConsolidated result. [E1, E3]\n\n"
        '{"answer":"The uncited answer should not be selected.","findings":[]}',
    ]
    result, transport = _run(
        "What did Alpha Industries and Beta Mills report?",
        [ALPHA, BETA],
        chunks,
        script,
        [("support", [_hit(chunk) for chunk in chunks])],
        limits=_limits(aggregate_threshold=2),
    )
    users = _users(transport)
    assert any(marker in text and "Stage:" not in text for text in users)
    assert all(marker not in text for text in users if "Stage:" in text)
    batches = [text for text in users if "Stage: intermediate" in text]
    assert len(batches) == 1
    assert "[chunk:E1] [chunk:E2]" in batches[0] and "ORIGINAL_3" in batches[0]
    assert len(summary.split()) > 80 and summary in users[-1]
    assert "ORIGINAL_1" not in users[-1]
    assert "the other requested figure was 31" in users[-1] and "ORIGINAL_3" in users[-1]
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
    assert "Alpha pricing discussion" not in initial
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
         "Alpha reported a pricing program. [chunk:E1]"],
        [("pricing", [_hit(chunk)])],
        limits=_limits(max_provider_attempts=4, aggregate_threshold=2),
    )
    stages = [event["stage"] for event in result.trace if event["event"] == "provider"]
    assert stages == ["plan", "investigate", "answer", "answer"]
    assert "Peripheral detail" in _users(transport)[-1]
    assert len(result.report["findings"]) == 4
    assert result.response.answer.startswith("Alpha reported a pricing program. [chunk:c-alp]")
    assert result.report["incomplete"]["stopped_reason"] is None


def test_unsupported_statements_are_removed_and_reported():
    chunk = _chunk(ALPHA, "Alpha grew.", "c-alp")
    result, _transport = _run(
        "What did Alpha Industries report about pricing?",
        [ALPHA],
        [chunk],
        [
            _plan(),
            _analysis([_finding("Alpha grew and vanished.", "c-alp", "missing-id")]),
            "Ghost claim only. [chunk:not-real]\nAlpha grew. [chunk:c-alp]",
        ],
        [("pricing", [_hit(chunk)])],
    )
    assert "Ghost claim" not in result.response.answer
    assert "not-real" not in result.response.answer
    assert "Alpha grew." in result.response.answer
    assert result.response.verification_status == "partial"
    assert result.report["incomplete"]["removed_components"]
    assert "not in the delivered passages" in result.report["findings"][0]["uncertainty"]


def test_publisher_recovers_cited_figures_after_removing_uncited_table_rows():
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
    assert "Alpha's price rose from 10 to 20. [chunk:c-alp]" in result.response.answer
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
