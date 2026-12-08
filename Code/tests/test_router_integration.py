"""Router to strategy integration (Issue #24). Offline: stub strategies, no paid calls."""

import os

import pytest

from evidenceroute.routing.integration import (
    DEFAULT_MAPPING, RouterConfig, StrategyOutput, route_and_run,
)
from evidenceroute.schemas import Chunk, ResearchResponse, RouterResult

CHUNK = Chunk(
    chunk_id="c1", document_id="d1", company_name="NVIDIA CORPORATION", ticker="NVDA", fiscal_year=2024,
    section_id="item_1a", section_name="Risk Factors", chunk_index=0, text="Export controls apply.",
    char_start=0, char_end=22, source_url="https://www.sec.gov/Archives/edgar/data/1045810/x.htm",
)
RESPONSE_STRATEGY = {"rag": "rag", "agentic": "agentic_rag", "rlm": "rlm"}
# An on-topic question, so the input guardrails (Issue #42) let it through.
Q = "What risks did NVIDIA disclose in fiscal 2024?"


class FixedRouter:
    def __init__(self, scope, confidence=0.9):
        self.result = RouterResult(scope=scope, confidence=confidence)
        self.calls = 0

    def predict(self, question):
        self.calls += 1
        return self.result


def stub(name, calls):
    def run(question):
        calls.append(name)
        response = ResearchResponse(question=question, answer=f"{name} answer [chunk:c1]",
                                    strategy=RESPONSE_STRATEGY[name], citations=[CHUNK])
        return StrategyOutput(response=response, llm_calls=1, input_tokens=100, output_tokens=20)
    return run


def failing(name, calls):
    def run(question):
        calls.append(name)
        raise TimeoutError("provider timed out")
    return run


@pytest.fixture
def calls():
    return []


@pytest.fixture
def strategies(calls):
    return {name: stub(name, calls) for name in ("rag", "agentic", "rlm")}


@pytest.mark.parametrize("scope", ["simple", "multi_source", "corpus_wide"])
def test_each_scope_reaches_its_default_strategy(scope, strategies, calls):
    result = route_and_run(Q, strategies, router=FixedRouter(scope, 0.8))
    expected = DEFAULT_MAPPING[scope]
    assert calls == [expected]
    assert result.routing.mode == "predicted"
    assert result.routing.predicted_scope == scope
    assert result.routing.confidence == 0.8
    assert result.routing.chosen_strategy == expected
    assert result.routing.fallback_reason is None
    assert result.response.strategy == RESPONSE_STRATEGY[expected]
    assert result.status == "success"


def test_custom_mapping(strategies, calls):
    config = RouterConfig(mapping={"simple": "rag", "multi_source": "agentic", "corpus_wide": "agentic"})
    result = route_and_run(Q, strategies, router=FixedRouter("corpus_wide"), config=config)
    assert calls == ["agentic"] and result.routing.chosen_strategy == "agentic"


@pytest.mark.parametrize("force", ["rag", "agentic", "rlm"])
def test_forced_strategy_skips_the_router(force, strategies, calls):
    router = FixedRouter("simple")
    result = route_and_run(Q, strategies, router=router, force=force)
    assert router.calls == 0 and calls == [force]
    assert result.routing.mode == "oracle"
    assert result.routing.predicted_scope is None and result.routing.confidence is None


def test_low_confidence_falls_back_and_records_why(strategies, calls):
    config = RouterConfig(confidence_threshold=0.5, fallback_strategy="agentic")
    result = route_and_run(Q, strategies, router=FixedRouter("simple", 0.4), config=config)
    assert calls == ["agentic"]
    assert result.routing.predicted_scope == "simple"
    assert result.routing.chosen_strategy == "agentic"
    assert result.routing.fallback_reason.startswith("low_confidence")
    assert "rag -> agentic" in result.routing.fallback_reason


def test_confidence_at_threshold_does_not_fall_back(strategies, calls):
    config = RouterConfig(confidence_threshold=0.5)
    route_and_run(Q, strategies, router=FixedRouter("simple", 0.5), config=config)
    assert calls == ["rag"]


def test_strategy_failure_is_an_explicit_error_by_default(strategies, calls):
    strategies["rlm"] = failing("rlm", calls)
    result = route_and_run(Q, strategies, router=FixedRouter("corpus_wide"))
    assert calls == ["rlm"]
    assert result.status == "error"
    assert "TimeoutError" in result.error
    assert result.routing.chosen_strategy == "rlm" and result.routing.fallback_reason is None
    assert result.response.citations == [] and result.response.answer.startswith("Unable to answer")


def test_strategy_failure_with_fallback_is_recorded(strategies, calls):
    strategies["rlm"] = failing("rlm", calls)
    config = RouterConfig(fallback_on_error=True, fallback_strategy="agentic")
    result = route_and_run(Q, strategies, router=FixedRouter("corpus_wide"), config=config)
    assert calls == ["rlm", "agentic"]
    assert result.status == "success" and result.routing.chosen_strategy == "agentic"
    assert "strategy_error" in result.routing.fallback_reason and "rlm -> agentic" in result.routing.fallback_reason


def test_unavailable_strategy_is_an_explicit_error(strategies, calls):
    del strategies["rlm"]
    result = route_and_run(Q, strategies, router=FixedRouter("corpus_wide"))
    assert result.status == "error" and "unavailable" in result.error and calls == []


def test_fallback_failing_too_is_still_an_error(calls):
    strategies = {"rlm": failing("rlm", calls), "agentic": failing("agentic", calls)}
    config = RouterConfig(fallback_on_error=True)
    result = route_and_run(Q, strategies, router=FixedRouter("corpus_wide"), config=config)
    assert calls == ["rlm", "agentic"] and result.status == "error"
    assert "rlm -> agentic" in result.routing.fallback_reason


def test_citations_and_source_urls_pass_through_unchanged(strategies):
    result = route_and_run(Q, strategies, router=FixedRouter("simple"))
    assert result.response.citations == [CHUNK]
    assert result.response.citations[0].source_url.startswith("https://www.sec.gov/")


def test_metadata_records_timing_and_tokens(strategies):
    meta = route_and_run(Q, strategies, router=FixedRouter("multi_source", 0.42)).metadata()
    assert meta["predicted_scope"] == "multi_source" and meta["confidence"] == 0.42
    assert meta["chosen_strategy"] == "agentic" and meta["llm_calls"] == 1
    assert meta["input_tokens"] == 100 and meta["output_tokens"] == 20
    assert 0 <= meta["router_seconds"] <= meta["total_seconds"]
    assert 0 <= meta["strategy_seconds"] <= meta["total_seconds"]


@pytest.mark.parametrize("kwargs", [
    {"mapping": {"simple": "rag", "multi_source": "agentic"}},
    {"mapping": {"simple": "rag", "multi_source": "agentic", "corpus_wide": "search"}},
    {"fallback_strategy": "search"},
    {"confidence_threshold": 1.5},
])
def test_invalid_config_is_rejected(kwargs):
    with pytest.raises(ValueError):
        RouterConfig(**kwargs)


def test_invalid_calls_are_rejected(strategies):
    with pytest.raises(ValueError):
        route_and_run("  ", strategies, router=FixedRouter("simple"))
    with pytest.raises(ValueError):
        route_and_run(Q, strategies)                      # no router and nothing forced
    with pytest.raises(ValueError):
        route_and_run(Q, strategies, force="search")


def test_default_router_reproduces_the_18_logreg_heldout_result():
    """load_router('logreg') retrains on dev and should misroute exactly 3 of 21 heldout questions."""
    import csv

    from evidenceroute.routing.strategies import DEFAULT_QUESTIONS, load_router

    router = load_router("logreg")
    with open(DEFAULT_QUESTIONS, encoding="utf-8", newline="") as f:
        heldout = [r for r in csv.DictReader(f) if r["eval_split"] == "heldout"]
    errors = sum(router.predict(r["question"]).scope != r["scope"] for r in heldout)
    assert len(heldout) == 21 and errors == 3


def test_rlm_report_is_rebuilt_into_a_research_response(monkeypatch):
    from evidenceroute.routing import strategies as s

    monkeypatch.setattr(s, "_corpus", lambda chunks: [CHUNK])
    report = {"answer": "RLM answer [chunk:c1]", "citation_ids": ["c1", "c1"], "provider_attempts": 7,
              "input_tokens": 5000, "output_tokens": 900, "approximate_cost_usd": 0.6,
              "verification_status": "not_checked", "incomplete": {"stopped_reason": None}}
    out = s.rlm_output_from_report(report, Q)
    assert out.response.strategy == "rlm" and out.response.citations == [CHUNK]
    assert out.status == "success" and out.llm_calls == 7 and out.cost_usd == 0.6

    report["citation_ids"] = ["missing"]
    with pytest.raises(RuntimeError, match="not in the corpus"):
        s.rlm_output_from_report(report, Q)


@pytest.mark.skipif(os.environ.get("EVIDENCEROUTE_LIVE") != "1",
                    reason="live smoke test: set EVIDENCEROUTE_LIVE=1 (paid Claude Sonnet 4.5 call)")
def test_live_routed_standard_rag_smoke():
    from evidenceroute.routing.strategies import StrategySettings, build_strategies, load_router

    result = route_and_run("What export control risks did NVIDIA disclose in FY2024?",
                           build_strategies(StrategySettings(provider="claude")), router=load_router("logreg"),
                           force="rag")
    assert result.status != "error" and result.response.citations


def test_cli_mapping_parser():
    import importlib.util
    from pathlib import Path

    spec = importlib.util.spec_from_file_location("ask", Path(__file__).resolve().parents[1] / "scripts/ask.py")
    ask = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(ask)
    assert ask.parse_mapping(None) == DEFAULT_MAPPING
    assert ask.parse_mapping(["corpus_wide=agentic"])["corpus_wide"] == "agentic"
    import argparse

    with pytest.raises(argparse.ArgumentTypeError):
        ask.parse_mapping(["corpus_wide=search"])


def test_end_to_end_mock_run_on_the_canonical_corpus(capsys):
    """Router + real Standard RAG and Agentic RAG with mock LLMs over full-v1 (skips without the corpus)."""
    import json

    from evidenceroute.routing.strategies import DEFAULT_CHUNKS

    if not DEFAULT_CHUNKS.exists():
        pytest.skip("canonical corpus unavailable")
    import importlib.util
    from pathlib import Path

    spec = importlib.util.spec_from_file_location("ask", Path(__file__).resolve().parents[1] / "scripts/ask.py")
    ask = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(ask)
    cases = [("What was Apple's net sales in fiscal 2023?", "simple", "rag"),
             ("How did Intel's R&D spending change from fiscal 2022 to fiscal 2024?", "multi_source", "agentic")]
    for question, scope, strategy in cases:
        assert ask.main(["--question", question, "--json"]) == 0
        out = json.loads(capsys.readouterr().out)
        meta, response = out["metadata"], out["response"]
        assert meta["predicted_scope"] == scope and meta["chosen_strategy"] == strategy
        assert response["citations"] and all(c["source_url"].startswith("https://www.sec.gov/")
                                              for c in response["citations"])
    # Corpus-wide routes to RLM, which has no mock mode: explicit error, exit code 1.
    assert ask.main(["--question", "Which companies list Hon Hai among their contract manufacturers?",
                     "--json"]) == 1
    meta = json.loads(capsys.readouterr().out)["metadata"]
    assert meta["chosen_strategy"] == "rlm" and meta["status"] == "error" and meta["fallback_reason"] is None
