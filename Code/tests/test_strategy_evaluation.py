"""Offline tests for the Issue #25 strategy evaluation pipeline (no API calls)."""

from __future__ import annotations

import json
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

from evidenceroute.evaluation.benchmark import read_csv
from evidenceroute.evaluation.companies import companies_mentioned
from evidenceroute.evaluation.judge import (
    AnswerJudgment, CitationJudgment, MockJudge, build_answer_prompt, cohen_kappa, human_agreement,
    parse_json_object, read_judgments, run_judge,
)
from evidenceroute.evaluation.strategy_adapters import (
    RAG_ABSTENTION_MESSAGE, RAG_BUDGET_MESSAGE, detect_abstention, from_agentic_state, from_rlm_report, from_rlm_result,
    from_standard_rag,
)
from evidenceroute.evaluation.strategy_records import (
    CitedChunk, CostInfo, RoutingInfo, StrategyRecord, read_records, write_records,
)
from evidenceroute.evaluation.strategy_scoring import (
    AnswerSet, Benchmark, coverage_check, load_benchmark, score_record,
)

ROOT = Path(__file__).resolve().parents[2]
QUESTIONS = ROOT / "data/benchmark/questions.csv"
GOLD = ROOT / "data/benchmark/gold_evidence.csv"
sys.path.insert(0, str(ROOT / "Code/scripts"))


def _q(qid, scope="simple", answerable="true", split="dev", expected="About 29,600 employees."):
    return {"question_id": qid, "question": f"Question {qid}?", "scope": scope, "answerable": answerable,
            "eval_split": split, "expected_answer": expected, "gold_evidence_status": "complete"}


@pytest.fixture
def bench():
    return Benchmark(
        questions={
            "s1": _q("s1"),
            "u1": _q("u1", answerable="false", expected="Not disclosed. Expected behavior: abstain."),
            "c1": _q("c1", scope="corpus_wide", expected="AMD and Intel."),
        },
        gold={"s1": {"g1": {"a"}, "g2": {"b", "b2"}}, "c1": {"g1": {"x"}, "g2": {"y"}}},
        answer_sets={"c1": AnswerSet(frozenset({"AMD", "INTC"}), frozenset({"NVDA"}), "draft")},
    )


def _rec(qid="s1", system="rag", strategy=None, **kw):
    strategy = strategy or system
    base = dict(run_id="r1", question_id=qid, system=system, strategy=strategy, retrieval_config="hybrid",
                provider="mock", status="success", answer="About 29,600 employees.", abstained=False)
    base.update(kw)
    return StrategyRecord(**base)


# --- records ---------------------------------------------------------------------------------

def test_record_roundtrip_and_duplicate_check(tmp_path):
    rec = _rec(cited=[CitedChunk(chunk_id="a")], cost=CostInfo(input_tokens=10, output_tokens=5))
    assert rec.cost.total_tokens == 15
    path = tmp_path / "r.jsonl"
    write_records(path, [rec])
    assert read_records(path) == [rec]
    with path.open("a") as f:
        f.write(rec.model_dump_json() + "\n")
    with pytest.raises(ValueError, match="Duplicate"):
        read_records(path)


def test_record_validates_system_and_routing():
    with pytest.raises(ValueError):
        _rec(system="rag", strategy="rlm")
    with pytest.raises(ValueError):
        _rec(system="routed_oracle", strategy="rag")  # routing metadata missing
    with pytest.raises(ValueError):
        _rec(system="routed_oracle", strategy="rag",
             routing=RoutingInfo(mode="predicted", chosen_strategy="rag"))
    ok = _rec(system="routed_predicted", strategy="agentic",
              routing=RoutingInfo(mode="predicted", predicted_scope="multi_source", confidence=0.7,
                                  chosen_strategy="agentic"))
    assert ok.system == "routed_predicted"


def test_record_rejects_unknown_fields():
    with pytest.raises(ValueError):
        StrategyRecord(**{**_rec().model_dump(), "scope": "simple"})


# --- adapters --------------------------------------------------------------------------------

def _chunk(cid):
    return SimpleNamespace(chunk_id=cid, document_id="d", ticker="NVDA", fiscal_year=2024, source_url="u")


def test_standard_rag_adapter():
    response = SimpleNamespace(answer="X [a]", citations=[_chunk("a")])
    retrieved = [SimpleNamespace(chunk=_chunk("b"), score=2.0), SimpleNamespace(chunk=_chunk("a"), score=1.0)]
    metrics = SimpleNamespace(status="success", total_seconds=1.5, llm_calls=1, input_tokens=100,
                              output_tokens=20, total_tokens=120, model_name="claude-sonnet-4-6")
    rec = from_standard_rag(response, retrieved=retrieved, metrics=metrics, question_id="s1", run_id="r",
                            retrieval_config="hybrid", provider="claude")
    assert rec.retrieved_chunk_ids == ["b", "a"] and rec.retrieval_ranked
    assert rec.cited_chunk_ids == ["a"] and rec.model == "claude-sonnet-4-6"
    assert rec.cost.total_tokens == 120 and rec.cost.usage_complete and not rec.abstained


def test_agentic_adapter_reads_state_dict():
    state = {"status": "abstained", "evidence": [SimpleNamespace(chunk=_chunk("a"), score=1.0)],
             "response": {"answer": RAG_ABSTENTION_MESSAGE, "citations": []},
             "budget": {"llm_calls": 3, "input_tokens": 50, "output_tokens": 10, "total_tokens": 60,
                        "usage_complete": True, "elapsed_seconds": 9.0}}
    rec = from_agentic_state(state, question_id="s1", run_id="r", retrieval_config="hybrid", provider="mock")
    assert rec.abstained and not rec.retrieval_ranked and rec.cost.latency_seconds == 9.0


def test_agentic_adapter_with_routing_sets_routed_system():
    state = {"status": "success", "response": {"answer": "A [a]", "citations": [{"chunk_id": "a"}]},
             "budget": {}}
    routing = RoutingInfo(mode="oracle", chosen_strategy="agentic")
    rec = from_agentic_state(state, question_id="s1", run_id="r", retrieval_config="h", provider="m",
                             routing=routing)
    assert rec.system == "routed_oracle" and rec.cited_chunk_ids == ["a"]


def _rlm_report(**overrides):
    report = {
        "question_id": "c1", "model_name": "claude-sonnet-4.5", "retrieval_mode": "hybrid+rerank",
        "scope": {"assigned_documents": [{"document_id": "NVDA_2024"}]},
        "answer": "NVIDIA and AMD both disclose it [chunk:a].",
        "citation_ids": ["a", "a"], "inspected_evidence_ids": ["a", "b", "a"],
        "provider_attempts": 12, "input_tokens": 8000, "output_tokens": 1000, "total_tokens": 9000,
        "unknown_usage_attempts": 0, "latency_seconds": 80.0,
        "incomplete": {"stopped_reason": None}, "errors": [],
    }
    report.update(overrides)
    return report


def test_rlm_adapter_reads_saved_report():
    rec = from_rlm_report(_rlm_report(), run_id="r", provider="bedrock")
    assert rec.question_id == "c1" and rec.status == "success" and not rec.abstained
    assert rec.retrieval_config == "hybrid+rerank" and rec.model == "claude-sonnet-4.5"
    assert rec.retrieved_chunk_ids == ["a", "b"] and rec.cited_chunk_ids == ["a"]
    assert rec.cost.input_tokens == 8000 and rec.cost.total_tokens == 9000 and rec.cost.usage_complete
    assert rec.error is None


def test_rlm_adapter_out_of_scope_and_stopped_runs():
    out = from_rlm_report(_rlm_report(scope={"assigned_documents": []}, citation_ids=[],
                                      answer="Insufficient evidence: no filings in the corpus match the "
                                             "company and year scope of this question."),
                          run_id="r", provider="bedrock")
    assert out.status == "insufficient_evidence" and out.abstained
    stopped = from_rlm_report(_rlm_report(incomplete={"stopped_reason": "token_limit"}, unknown_usage_attempts=1,
                                          errors=["provider timeout"]),
                              run_id="r", provider="bedrock", retrieval_config="hybrid-rerank@20")
    assert stopped.status == "incomplete_token_limit" and stopped.error == "provider timeout"
    assert stopped.retrieval_config == "hybrid-rerank@20" and not stopped.cost.usage_complete


def test_rlm_adapter_prefers_response_citation_metadata():
    chunk = SimpleNamespace(chunk_id="a", document_id="NVDA_2024", ticker="NVDA", fiscal_year=2024,
                            source_url="https://sec.gov/x")
    result = SimpleNamespace(report=_rlm_report(), response=SimpleNamespace(answer="Final.", citations=[chunk]))
    rec = from_rlm_result(result, run_id="r", provider="bedrock")
    assert rec.answer == "Final." and rec.cited[0].ticker == "NVDA"


def test_detect_abstention():
    assert detect_abstention(RAG_ABSTENTION_MESSAGE)
    assert detect_abstention("NVIDIA does not disclose this; the filings do not report automotive operating income.")
    assert not detect_abstention(RAG_BUDGET_MESSAGE, "budget_exhausted")
    assert not detect_abstention("About 29,600 employees in 36 countries [a].")


# --- scoring ---------------------------------------------------------------------------------

def test_evidence_metrics_ranked_vs_unranked(bench):
    ranked = score_record(_rec(retrieved_chunk_ids=["z", "a", "b"], retrieval_ranked=True,
                               cited=[CitedChunk(chunk_id="a")]), bench)
    assert ranked["cited_recall"] == 0.5 and ranked["cited_full_coverage"] == 0.0
    assert ranked["retrieved_recall_at_5"] == 1.0 and ranked["mrr_at_10"] == 0.5
    assert ranked["citation_gold_rate"] == 1.0
    unranked = score_record(_rec(system="agentic", retrieved_chunk_ids=["a", "b2"],
                                 cited=[CitedChunk(chunk_id="a"), CitedChunk(chunk_id="b2")]), bench)
    assert unranked["mrr_at_10"] is None and unranked["retrieved_recall_at_10"] is None
    assert unranked["cited_full_coverage"] == 1.0 and unranked["retrieved_full_coverage_all"] == 1.0


def test_unanswerable_has_no_evidence_metrics_and_scores_abstention(bench):
    row = score_record(_rec(qid="u1", answer=RAG_ABSTENTION_MESSAGE, abstained=True), bench)
    assert row["cited_recall"] is None and row["correct_abstention"] == 1.0 and row["false_abstention"] is None
    answered = score_record(_rec(qid="s1", answer=RAG_ABSTENTION_MESSAGE, abstained=True), bench)
    assert answered["false_abstention"] == 1.0 and answered["cited_recall"] == 0.0


def test_judge_overrides_rule_abstention_and_sets_correctness(bench):
    rec = _rec(qid="u1", answer="Revenue was not broken out.", abstained=False)
    judgment = AnswerJudgment(run_id="r1", system="rag", question_id="u1", judge_model="m", prompt_version="v1",
                              prompt_sha256="x", correctness="correct", abstained=True)
    row = score_record(rec, bench, answer_judgment=judgment)
    assert row["abstained"] and row["abstain_source"] == "judge" and row["correctness_score"] == 1.0


def test_completeness_judge_and_rule_fallback(bench):
    rec = _rec(qid="c1", system="rlm", answer="AMD and NVIDIA both do.")
    rule = score_record(rec, bench)
    assert rule["completeness"] == 0.5 and rule["distractors_claimed"] == 1
    assert rule["completeness_source"] == "rule_mentions"
    judgment = AnswerJudgment(run_id="r1", system="rlm", question_id="c1", judge_model="m", prompt_version="v1",
                              prompt_sha256="x", correctness="partially_correct", abstained=False,
                              companies_claimed=["AMD", "INTC"])
    assert score_record(rec, bench, answer_judgment=judgment)["completeness"] == 1.0


def test_citation_validity_and_support(bench):
    rec = _rec(cited=[CitedChunk(chunk_id="a"), CitedChunk(chunk_id="ghost")])
    cj = {("r1", "rag", "s1", "a"): CitationJudgment(run_id="r1", system="rag", question_id="s1", chunk_id="a",
                                                      judge_model="m", prompt_version="v1", prompt_sha256="x",
                                                      supported=True)}
    row = score_record(rec, bench, corpus_ids={"a", "b"}, citation_judgments=cj)
    assert row["citation_validity"] == 0.5 and row["citation_support"] == 1.0 and row["n_citations_judged"] == 1


def test_validity_violation_for_corpus_wide_filters(bench):
    bad = score_record(_rec(qid="c1", system="rlm", runner_filters={"tickers": ["AMD", "INTC"]}), bench)
    ok = score_record(_rec(qid="s1", runner_filters={"tickers": ["NVDA"]}), bench)
    assert bad["validity_violation"] and not ok["validity_violation"]


def test_coverage_check_flags_mismatched_questions_and_configs(bench):
    records = [_rec(qid="s1"), _rec(qid="u1"), _rec(qid="s1", system="rlm", retrieval_config="other")]
    cov = coverage_check(records, bench)
    assert not cov["same_questions"] and not cov["single_retrieval_config"]


def test_companies_mentioned_avoids_word_tickers():
    assert companies_mentioned("We cut costs; Visa and Home Depot grew.") == {"V", "HD"}
    assert "COST" not in companies_mentioned("COST of revenue rose")
    assert companies_mentioned("JPMorganChase and Bank of America") == {"JPM", "BAC"}


# --- judge -----------------------------------------------------------------------------------

def test_parse_json_object_tolerates_fences():
    assert parse_json_object('```json\n{"supported": true}\n```') == {"supported": True}
    with pytest.raises(ValueError):
        parse_json_object("no json here")


def test_answer_prompt_contains_rubric_and_reference(bench):
    prompt = build_answer_prompt(bench.questions["s1"], "x")
    assert "partially_correct" in prompt and "About 29,600 employees." in prompt


def test_run_judge_is_resumable(tmp_path, bench):
    records = [_rec(cited=[CitedChunk(chunk_id="a")], answer="About 29,600 employees. [a]")]
    cache = tmp_path / "j.jsonl"
    chunk = SimpleNamespace(chunk_id="a", ticker="NVDA", fiscal_year=2024, section_id="item_1",
                            section_name="Business", text="29,600 employees")
    first = run_judge(MockJudge(), records, bench.questions, cache, chunk_lookup={"a": chunk}.get)
    second = run_judge(MockJudge(), records, bench.questions, cache, chunk_lookup={"a": chunk}.get)
    assert first == {"answer": 1, "citation": 1} and second == {}
    answers, citations = read_judgments(cache)
    assert answers[("r1", "rag", "s1")].correctness == "correct"
    assert citations[("r1", "rag", "s1", "a")].supported


def test_cohen_kappa_and_human_agreement():
    assert cohen_kappa(["a", "b", "a", "b"], ["a", "b", "a", "b"]) == 1.0
    assert cohen_kappa(["a", "a"], ["a", "a"]) is None
    j = {("r", "rag", "q"): AnswerJudgment(run_id="r", system="rag", question_id="q", judge_model="m",
                                            prompt_version="v1", prompt_sha256="x", correctness="correct",
                                            abstained=False)}
    out = human_agreement(j, [{"run_id": "r", "system": "rag", "question_id": "q", "correctness": "correct"},
                              {"run_id": "r", "system": "rlm", "question_id": "q", "correctness": "incorrect"}])
    assert out["n"] == 1 and out["exact_agreement"] == 1.0 and out["missing_judgments"] == ["r/rlm/q"]


# --- end to end on the real benchmark with mock outputs --------------------------------------

@pytest.mark.skipif(not QUESTIONS.is_file(), reason="benchmark files unavailable")
def test_mock_pipeline_end_to_end(tmp_path):
    from make_mock_strategy_outputs import make_records
    from score_strategies import main as score_main

    bench = load_benchmark(QUESTIONS, GOLD)
    assert len(bench.questions) == 65 and len(bench.gold) == 59
    assert len(bench.answer_sets) == sum(
        q["scope"] == "corpus_wide" and q["answerable"] == "true" for q in bench.questions.values())

    records = make_records(read_csv(QUESTIONS), read_csv(GOLD))
    path = tmp_path / "records.jsonl"
    write_records(path, records)
    cache = tmp_path / "judgments.jsonl"
    run_judge(MockJudge(), records, bench.questions, cache)

    out = tmp_path / "out"
    assert score_main(["--records", str(path), "--judgments", str(cache), "--output-dir", str(out)]) == 0
    report = json.loads((out / "summary.json").read_text())
    assert report["coverage"]["same_questions"] and report["coverage"]["single_retrieval_config"]
    assert {s["split"] for s in report["overall"]} == {"dev", "heldout"}
    assert len(report["overall"]) == 10  # 5 systems x 2 splits
    assert report["validity_violations"] == []
    heldout_rag = next(s for s in report["overall"] if s["split"] == "heldout" and s["system"] == "rag")
    assert heldout_rag["n"] == 21 and heldout_rag["n_answerable"] == 18
    assert heldout_rag["correct_abstention"] is not None and heldout_rag["mrr_at_10"] is not None
    assert {g["split"] for g in report["routing_gap"]} == {"dev", "heldout"}
    dev_rlm_cw = next(s for s in report["by_scope"]
                      if s["split"] == "dev" and s["system"] == "rlm" and s["scope"] == "corpus_wide")
    assert dev_rlm_cw["completeness"] > 0.3  # mock RLM copies most reference answers
    assert [s["scope"] for s in report["by_scope"][:3]] == ["simple", "multi_source", "corpus_wide"]

    # Rescoring the same cache gives identical output (no API calls, deterministic).
    first = (out / "summary.json").read_text()
    score_main(["--records", str(path), "--judgments", str(cache), "--output-dir", str(out)])
    assert (out / "summary.json").read_text() == first


def test_corpus_wide_answer_sets_match_benchmark():
    bench = load_benchmark(QUESTIONS, GOLD)
    for qid, answer_set in bench.answer_sets.items():
        q = bench.questions[qid]
        assert q["scope"] == "corpus_wide" and q["answerable"] == "true"
        assert answer_set.qualifying and not (answer_set.qualifying & answer_set.distractors)


def test_run_driver_labels_and_question_selection():
    import importlib.util
    from pathlib import Path

    path = Path(__file__).resolve().parents[1] / "scripts" / "run_strategy_eval.py"
    spec = importlib.util.spec_from_file_location("run_strategy_eval", path)
    driver = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(driver)

    assert driver.retrieval_label("hybrid-rerank", 20) == "hybrid-rerank@20"
    assert driver.retrieval_label("bm25", 20) == "bm25"
    rows = [{"question_id": "a", "eval_split": "dev"}, {"question_id": "b", "eval_split": "heldout"},
            {"question_id": "c", "eval_split": "dev"}]
    assert [r["question_id"] for r in driver.select_questions(rows, "dev", None, None)] == ["a", "c"]
    assert [r["question_id"] for r in driver.select_questions(rows, "dev", None, 1)] == ["a"]
    assert [r["question_id"] for r in driver.select_questions(rows, "all", ["b"], None)] == ["b"]
    with pytest.raises(SystemExit):
        driver.select_questions(rows, "all", ["zz"], None)


def test_abstention_rule_ignores_partial_absence_in_substantive_answers():
    corpus_wide = ("Three companies added the risk in FY2024: NVIDIA [chunk:a] and AMD [chunk:b]. "
                   "For Intel, the filings do not disclose a comparable risk.")
    assert not detect_abstention(corpus_wide, has_citations=True)
    hedged = "NVIDIA reported 29,600 employees.\n\nThe split by country cannot be determined from the excerpt."
    assert not detect_abstention(hedged)  # refusal phrase outside the opening paragraph
    assert detect_abstention("Insufficient evidence: no filings in the corpus match this scope.", has_citations=True)
    assert detect_abstention("The supplied filings do not contain Tesla's 2019 revenue, so I cannot answer this.",
                             has_citations=False)


def test_run_driver_moves_error_records_aside(tmp_path):
    import importlib.util
    from pathlib import Path

    path = Path(__file__).resolve().parents[1] / "scripts" / "run_strategy_eval.py"
    spec = importlib.util.spec_from_file_location("run_strategy_eval_errors", path)
    driver = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(driver)

    out = tmp_path / "rag.records.jsonl"
    write_records(out, [_rec(qid="s1"), _rec(qid="s2").model_copy(update={"error": "generation_error"})])
    assert driver.split_errored(out) == {"s1"}
    assert [r.question_id for r in read_records(out)] == ["s1"]
    assert [r.question_id for r in read_records(tmp_path / "rag.errors.jsonl")] == ["s2"]
    assert driver.split_errored(out) == {"s1"}  # idempotent


def test_unanswerable_handled_credits_judged_correct_non_abstentions(bench):
    rec = _rec(qid="u1", answer="NVIDIA does not report Automotive operating income [chunk:a].", abstained=False)
    judged = AnswerJudgment(run_id="r1", system="rag", question_id="u1", judge_model="m", prompt_version="v1",
                            prompt_sha256="x", correctness="correct", abstained=False)
    row = score_record(rec, bench, answer_judgment=judged)
    assert row["correct_abstention"] == 0.0 and row["unanswerable_handled"] == 1.0
    assert score_record(rec, bench)["unanswerable_handled"] == 0.0  # rule fallback: not abstained
    assert score_record(_rec(qid="s1"), bench)["unanswerable_handled"] is None


def test_run_judge_rejudges_answers_from_an_older_prompt_but_keeps_citations(tmp_path, bench):
    import json as _json
    from evidenceroute.evaluation.judge import ANSWER_PROMPT_VERSION

    records = [_rec(cited=[CitedChunk(chunk_id="a")], answer="About 29,600 employees. [a]")]
    cache = tmp_path / "j.jsonl"
    chunk = SimpleNamespace(chunk_id="a", ticker="NVDA", fiscal_year=2024, section_id="item_1",
                            section_name="Business", text="29,600 employees")
    run_judge(MockJudge(), records, bench.questions, cache, chunk_lookup={"a": chunk}.get)
    lines = cache.read_text().splitlines()
    old = [_json.loads(x) for x in lines]
    for item in old:
        if item.get("kind") != "citation":
            item["prompt_version"] = "v1"
    cache.write_text("".join(_json.dumps(x) + "\n" for x in old))
    again = run_judge(MockJudge(), records, bench.questions, cache, chunk_lookup={"a": chunk}.get)
    assert again == {"answer": 1}
    answers, _ = read_judgments(cache)
    assert answers[("r1", "rag", "s1")].prompt_version == ANSWER_PROMPT_VERSION
    assert run_judge(MockJudge(), records, bench.questions, cache, chunk_lookup={"a": chunk}.get) == {}


def test_rlm_adapter_marks_runs_without_model_output_as_failed():
    rec = from_rlm_report(_rlm_report(errors=["aws_authentication"], input_tokens=0, output_tokens=0,
                                      total_tokens=0, citation_ids=[],
                                      answer="The research did not produce cited findings for this question."),
                          run_id="r", provider="bedrock")
    assert rec.status == "failed" and rec.error == "aws_authentication"


def test_run_driver_reuses_only_usable_rlm_reports():
    import importlib.util
    from pathlib import Path

    path = Path(__file__).resolve().parents[1] / "scripts" / "run_strategy_eval.py"
    spec = importlib.util.spec_from_file_location("run_strategy_eval_rlm", path)
    driver = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(driver)

    assert driver.rlm_report_usable(_rlm_report())
    assert not driver.rlm_report_usable(_rlm_report(errors=["aws_authentication"], total_tokens=0))
    assert not driver.rlm_report_usable(_rlm_report(total_tokens=0))
