"""Offline tests for the claim verification package (issue #30). No network, no model downloads."""

import importlib.util
import json
from pathlib import Path

import pytest

from evidenceroute.research.agentic.offline import OfflineAgentLLM
from evidenceroute.research.llm_client import LLMResult
from evidenceroute.research.standard_rag import ABSTENTION_MESSAGE
from evidenceroute.retrieval.corpus import ChunkCorpus
from evidenceroute.schemas import Chunk, RetrievalResult
from evidenceroute.verification import (
    CitationCheck,
    Claim,
    JudgeOutput,
    Verdict,
    extract_claims,
    response_status,
    to_response_status,
    verify_answer,
)
from evidenceroute.verification import dataset
from evidenceroute.research.budget import BudgetExceededError
from evidenceroute.research.llm_client import LLMClientError
from evidenceroute.research.standard_rag import BUDGET_ERROR_MESSAGE, SERVICE_ERROR_MESSAGE
from evidenceroute.verification.capture import (
    AGREED_METHOD,
    CostCappedLLMClient,
    build_agreed_retriever,
    call_cost,
    capture_agentic_rag,
    capture_standard_rag,
    failure_reason,
    is_test_run,
)

ROOT = Path(__file__).resolve().parents[2]


def make_chunk(chunk_id, text, ticker="NVDA", fiscal_year=2024, **changes):
    fields = dict(
        chunk_id=chunk_id, document_id=f"doc-{ticker}-{fiscal_year}", company_name=f"{ticker} Inc.", ticker=ticker,
        fiscal_year=fiscal_year, section_id="item_1", section_name="Business", chunk_index=0, text=text,
        char_start=0, char_end=len(text), source_url=f"https://www.sec.gov/{ticker}/{fiscal_year}.htm",
    )
    fields.update(changes)
    return Chunk(**fields)


EMPLOYEES = make_chunk("a", "As of the end of fiscal year 2024, we had approximately 29,600 employees in 36 countries.")
GAMING = make_chunk("b", "Gaming segment revenue was $2.6 billion, down 58%, due to lower semi-custom sales.",
                    ticker="AMD")
OTHER = make_chunk("c", "We lease office space in Santa Clara, California.")
CORPUS = ChunkCorpus([EMPLOYEES, GAMING, OTHER])

ANSWER = """# Summary

NVIDIA had about 29,600 employees [chunk:a]. It operates in 36 countries [chunk:a]. The company keeps growing quickly.

Key points:
- Gaming revenue fell to $2.6 billion [chunk:b].
- Revenue: $60.9B.

**Host-verified values**

| Company | Value | Source |
|---|---|---|
| AMD | $2.6B |
| NVIDIA | 29,600 employees | [chunk:a] |

Insufficient evidence in the supplied SEC filings to answer this question.
"""


# --- Extraction ---------------------------------------------------------------------------------------------

def test_extracts_sentences_bullets_and_rows_and_skips_non_factual_text():
    claims = extract_claims(ANSWER)
    assert [(claim.kind, claim.text) for claim in claims] == [
        ("sentence", "NVIDIA had about 29,600 employees."),
        ("sentence", "It operates in 36 countries."),
        ("sentence", "The company keeps growing quickly."),
        ("bullet", "Gaming revenue fell to $2.6 billion."),
        ("bullet", "Revenue: $60.9B."),
        ("table_row", "AMD | $2.6B"),
        ("table_row", "NVIDIA | 29,600 employees"),
    ]
    assert claims[5].context == claims[6].context == "Company | Value | Source"
    assert [claim.claim_id for claim in claims] == [f"c{index:03d}" for index in range(1, 8)]


def test_short_numeric_claim_and_short_table_row_are_kept():
    claims = extract_claims("Revenue: $60.9B.\n\n| Company | Value |\n|---|---|\n| AMD | $2.6B |\n\nSee below:")
    assert [claim.text for claim in claims] == ["Revenue: $60.9B.", "AMD | $2.6B"]


def test_strict_citation_rule_marks_uncited_sentence_on_a_cited_line():
    claims = extract_claims("Revenue rose 5% in fiscal 2024. Margins improved [chunk:a] [chunk:b].")
    assert claims[0].citation_status == "uncited" and claims[0].chunk_ids == []
    assert claims[1].citation_status == "cited" and claims[1].chunk_ids == ["a", "b"]


def test_rlm_partial_note_does_not_merge_sentences():
    answer = "Walmart had 2.1 million associates [chunk:a]. (partially supported) Amazon had 1,556,000 [chunk:b]."
    claims = extract_claims(answer)
    assert [claim.chunk_ids for claim in claims] == [["a"], ["b"]]
    assert claims[1].text == "Amazon had 1,556,000."


def test_only_fixed_messages_give_no_claims():
    assert extract_claims(ABSTENTION_MESSAGE) == []
    assert extract_claims("## Heading\n\n---\n\n```\ncode 123\n```") == []


@pytest.mark.parametrize("sentence, kept", [
    ("Insufficient evidence for AMD, but NVIDIA reported revenue of $60.9 billion [chunk:abc].", True),
    ("Insufficient evidence for AMD, but NVIDIA reported revenue of $60.9 billion.", True),
    ("Insufficient evidence about Apple's suppliers was found [chunk:abc].", True),
    ("Coverage: 25 of 25 filings reviewed.", True),
    ("Insufficient evidence to compare AMD and NVIDIA in fiscal 2024.", False),
    ("Insufficient verified evidence: the cited excerpts did not support the synthesized claims.", False),
    ("Coverage: all requested filings were searched.", False),
    ("**Coverage.** 25 of 25 filings reviewed, 3 sections each.", False),
    (ABSTENTION_MESSAGE, False),
])
def test_prefix_notes_are_skipped_only_without_markers_or_figures(sentence, kept):
    claims = extract_claims(sentence)
    assert (len(claims) == 1) is kept
    if kept and "[chunk:abc]" in sentence:
        assert claims[0].chunk_ids == ["abc"] and claims[0].citation_status == "cited"


# --- Provenance and interface -------------------------------------------------------------------------------

def test_provenance_is_checked_against_the_corpus_and_kept_apart_from_support():
    answer = ("Employees were 29,600 [chunk:a]. Gaming fell [chunk:b]. Leases exist in Santa Clara [chunk:c]. "
              "A missing chunk says so [chunk:zzz].")
    cited = [EMPLOYEES, GAMING.model_copy(update={"ticker": "NVDA"}), OTHER.model_copy(update={"text": "changed"})]
    report = verify_answer("Q?", answer, cited, corpus=CORPUS, generation_evidence=[EMPLOYEES, GAMING])
    status = {check.chunk_id: check.status for check in report.citations}
    assert status == {"a": "valid", "b": "metadata_mismatch", "c": "text_mismatch", "zzz": "not_in_corpus"}
    assert [check.mismatched_fields for check in report.citations][1] == ["ticker"]
    assert {check.chunk_id: check.in_generation_context for check in report.citations} == {
        "a": True, "b": True, "c": False, "zzz": False}
    assert report.context_status == "checked" and report.context_missing_ids == ["c", "zzz"]
    assert [claim.citation_status for claim in report.claims] == ["cited", "invalid_citation", "invalid_citation",
                                                                  "invalid_citation"]
    assert [claim.context_status for claim in report.claims] == ["in_context", "in_context", "not_in_context",
                                                                 "not_in_context"]
    assert all(claim.support == "not_checked" for claim in report.claims)


def test_missing_context_and_corpus_are_not_checked():
    report = verify_answer("Q?", "Employees were 29,600 [chunk:a].", [EMPLOYEES], corpus=None)
    assert report.context_status == "not_checked" and report.provenance_status == "not_checked"
    assert report.citations[0].status == "not_checked" and report.citations[0].in_generation_context is None
    assert report.claims[0].context_status == "not_checked"


def test_without_judge_everything_is_not_checked_and_answer_is_unchanged():
    report = verify_answer("How many employees?", ANSWER, [EMPLOYEES, GAMING], corpus=CORPUS)
    assert report.answer == ANSWER
    assert report.counts["not_checked"] == len(report.claims) == 7
    assert report.coverage == 0.0 and report.unsupported_rate is None
    assert report.overall_status == "not_checked" == to_response_status(report)
    assert report.usage.model_calls == 0


def test_number_signal_is_recorded_but_is_not_a_verdict():
    report = verify_answer("Q?", "NVIDIA had 29,700 employees in 36 countries [chunk:a].", [EMPLOYEES], corpus=CORPUS)
    assert report.claims[0].unmatched_numbers == ["29,700"]
    assert report.claims[0].support == "not_checked"


def _claim(support, citation_status="cited"):
    return Claim(claim_id="c", text="t", raw_text="t", kind="sentence", line=0, start=0, end=1,
                 chunk_ids=[] if citation_status == "uncited" else ["a"], citation_status=citation_status,
                 support=support)


VALID = [CitationCheck(chunk_id="a", status="valid")]


@pytest.mark.parametrize("supports, citation_status, checks, expected", [
    ([], "cited", VALID, "not_checked"),
    (["not_checked", "not_checked"], "cited", VALID, "not_checked"),
    (["supported", "supported"], "cited", VALID, "supported"),
    (["supported", "not_checked"], "cited", VALID, "partial"),
    (["supported"], "cited", [CitationCheck(chunk_id="a", status="not_in_corpus")], "partial"),
    (["supported"], "cited", [CitationCheck(chunk_id="a", status="not_checked")], "partial"),
    (["supported"], "uncited", [], "partial"),
    (["supported", "partially_supported"], "cited", VALID, "partial"),
    (["unsupported", "insufficient_evidence", "not_checked"], "cited", VALID, "unsupported"),
])
def test_response_status_mapping_never_treats_unchecked_as_supported(supports, citation_status, checks, expected):
    claims = [_claim(support, citation_status) for support in supports]
    assert response_status(claims, checks) == expected


class FakeJudge:
    def __init__(self, verdicts=None, error=None):
        self.verdicts, self.error, self.seen = verdicts or {}, error, []

    def judge(self, question, claims, evidence):
        self.seen = [claim.claim_id for claim in claims]
        if self.error:
            raise self.error
        return JudgeOutput(verdicts=self.verdicts)


def test_judge_verdicts_failures_and_uncited_claims_without_context():
    answer = "NVIDIA had 29,600 employees [chunk:a]. Gaming fell [chunk:b]. It is the market leader."
    judge = FakeJudge({"c001": Verdict("supported"), "c002": Verdict("great")})
    report = verify_answer("Q?", answer, [EMPLOYEES, GAMING], corpus=CORPUS, judge=judge)
    assert judge.seen == ["c001", "c002"]
    assert [(claim.support, claim.reason) for claim in report.claims] == [
        ("supported", None), ("not_checked", "malformed_output"), ("insufficient_evidence", "no_generation_evidence")]
    assert report.overall_status == "partial"

    failed = verify_answer("Q?", answer, [EMPLOYEES, GAMING], corpus=CORPUS, generation_evidence=[EMPLOYEES],
                           judge=FakeJudge(error=TimeoutError()))
    assert {(claim.support, claim.reason) for claim in failed.claims} == {("not_checked", "provider_error")}
    assert failed.overall_status == "not_checked"


# --- Dataset tooling ----------------------------------------------------------------------------------------

BENCHMARK = {dataset.normalize_question("How many employees did NVIDIA report?"): ("q001", "heldout")}


def _record(**changes):
    fields = dict(answer_id="rag-x", question="How many employees did NVIDIA report?", strategy="rag",
                  model_name="claude", retrieval_settings={"method": AGREED_METHOD},
                  answer="NVIDIA had 29,600 employees [chunk:a]. It leads accelerated computing markets.",
                  cited_chunks=[dataset.chunk_reference(EMPLOYEES)],
                  generation_evidence=[dataset.EvidenceRef(chunk_id="a")], test_data=False, source="test")
    fields.update(changes)
    return dataset.AnswerRecord(**fields)


def test_candidate_rows_follow_benchmark_split_and_leave_labels_blank():
    rows = dataset.candidate_rows(_record(), record_path="r.json", corpus=CORPUS, benchmark=BENCHMARK, groups={})
    assert [row["claim_id"] for row in rows] == ["rag-x-c001", "rag-x-c002"]
    assert {(row["question_id"], row["question_group"], row["split"]) for row in rows} == {("q001", "q001", "heldout")}
    assert [row["citation_status"] for row in rows] == ["cited", "uncited"]
    assert [row["provenance_status"] for row in rows] == ["valid", "not_applicable"]
    assert rows[0]["context_status"] == "in_context" and rows[0]["answer_text_source"] == "final_answer"
    assert all(row[name] == "" for row in rows for name in dataset.HUMAN_FIELDS)


def test_groups_keep_variants_in_one_split():
    groups = {dataset.normalize_question("Variant A?"): ("g1", "dev"),
              dataset.normalize_question("How many employees did NVIDIA report?"): ("g1", ""),
              dataset.normalize_question("Ad hoc?"): ("g2", "")}
    assert dataset.assign_split("Variant A?", BENCHMARK, groups) == (None, "g1", "heldout")
    assert dataset.assign_split("Ad hoc?", BENCHMARK, groups)[1:] == ("g2", dataset.assign_split("Ad hoc?", {}, groups)[2])


def test_test_data_records_never_become_candidates():
    with pytest.raises(ValueError, match="test data"):
        dataset.candidate_rows(_record(test_data=True), record_path="r", corpus=CORPUS, benchmark={}, groups={})


def test_validator_reports_ids_splits_leakage_labels_and_counts():
    base = dict.fromkeys(dataset.CLAIM_COLUMNS, "")
    rows = [
        {**base, "claim_id": "x1", "question_group": "g1", "question": "Q", "claim_text": "t",
         "claim_origin": "generated", "split": "dev", "gold_label": "supported"},
        {**base, "claim_id": "x1", "question_group": "g1", "question": "Q", "claim_text": "t",
         "claim_origin": "generated", "split": "heldout"},
        {**base, "claim_id": "x2", "question_group": "g2", "question": "Q", "claim_text": "t",
         "claim_origin": "constructed_perturbation", "derived_from_claim_id": "x9", "split": "test",
         "gold_label": "maybe"},
        {**base, "claim_id": "x3", "question_id": "q001", "question_group": "q001", "question": "Q",
         "claim_text": "t", "claim_origin": "generated", "split": "dev", "cited_chunk_ids": "a;zzz"},
    ]
    errors, warnings, counts = dataset.validate_claims(rows, benchmark_splits={"q001": "heldout"}, corpus=CORPUS)
    text = "\n".join(errors)
    for expected in ("duplicate claim_id", "split must be one of", "gold_label must be", "question_group g1 appears",
                     "x9 not found", "q001 is heldout", "zzz is not in the corpus"):
        assert expected in text
    assert counts["by_split_label"]["dev/supported"] == 1 and counts["total"] == 4
    assert any("heldout has 0 supported" in warning for warning in warnings)


def test_shipped_templates_validate():
    rows = dataset.read_rows(ROOT / "data/verification/claims_template.csv")
    assert rows == [] and dataset.validate_claims(rows, benchmark_splits={})[0] == []
    with (ROOT / "data/verification/claims_template.csv").open() as stream:
        assert stream.readline().strip().split(",") == list(dataset.CLAIM_COLUMNS)
    with (ROOT / "data/verification/extraction_check_template.csv").open() as stream:
        assert stream.readline().strip().split(",") == list(dataset.EXTRACTION_COLUMNS)
    groups = dataset.read_rows(ROOT / "data/verification/question_groups.csv")
    assert all(row["question_group"] and row["question"] for row in groups)


def test_rlm_reports_current_and_older_format():
    current = {"question_id": "q058", "question": "Largest workforce?", "answer": "Walmart had 2.1 million [chunk:a].",
               "citation_ids": ["a"], "inspected_evidence_ids": ["a", "b"], "retrieval_mode": "hybrid+rerank",
               "model_name": "us.anthropic.claude-sonnet-4-5-20250929-v1:0", "input_tokens": 10}
    record = dataset.record_from_rlm_report(current, "q058/report.json")
    assert not record.test_data and record.question_id == "q058"
    assert [ref.chunk_id for ref in record.generation_evidence] == ["a", "b"]
    assert record.retrieval_settings == {"source_format": "rlm_report", "retrieval_mode": "hybrid+rerank"}

    older = {"mode": "live Bedrock", "retrieval": {"mode": "hybrid"}, "result": {"research": {"response": {
        "question": "Q?", "answer": "X [chunk:a].", "citations": [EMPLOYEES.model_dump()]}}}}
    record = dataset.record_from_rlm_report(older, "old.json")
    assert record.generation_evidence is None and not record.test_data
    assert record.cited_chunks[0]["text_sha256"] and record.cited_chunks[0]["ticker"] == "NVDA"
    replay = dataset.record_from_rlm_report({"replay_mode": "offline_fake_converse", **older["result"]["research"]}, "r")
    assert replay.test_data


@pytest.mark.parametrize("marker", [{"replay": {"source": "x"}}, {"replay_mode": "scripted"},
                                    {"mode": "live-response-replay"}, {"mode": "Replay Bedrock"}])
def test_replayed_reports_are_test_data_even_with_a_claude_model(marker):
    report = {"question": "Q?", "answer": "A [chunk:a].", "model_name": "us.anthropic.claude-sonnet-4-5-20250929-v1:0",
              **marker}
    assert dataset.record_from_rlm_report(report, "r").test_data
    live = {key: value for key, value in report.items() if key not in marker}
    assert not dataset.record_from_rlm_report(live, "r").test_data


def test_extraction_check_template_and_scores():
    record = _record()
    rows = dataset.extraction_rows(record)
    assert [row["span_text"] for row in rows] == ["NVIDIA had 29,600 employees [chunk:a].", "It leads accelerated computing markets."]
    assert all(row["is_factual_claim"] == "" for row in rows)
    records = {record.answer_id: record}
    errors, warnings, metrics = dataset.validate_extraction(rows, records)
    assert errors == [] and metrics["status"] == "not annotated" and warnings
    rows[0].update(is_factual_claim="yes", expected_chunk_ids="a")
    rows[1].update(is_factual_claim="no")
    _, _, metrics = dataset.validate_extraction(rows, records)
    assert (metrics["precision"], metrics["recall"], metrics["citation_association_accuracy"]) == (0.5, 1.0, 1.0)


# --- Capture ------------------------------------------------------------------------------------------------

class FakeRetriever:
    def search(self, query, top_k=10, filters=None):
        return [RetrievalResult(chunk=chunk, score=1.0) for chunk in (EMPLOYEES, GAMING)][:top_k]


class FixedLLM:
    def __init__(self, text):
        self.text = text

    def generate(self, prompt):
        return LLMResult(text=self.text, model_name="fixed", latency_seconds=0.0, input_tokens=3, output_tokens=2)


SETTINGS = {"method": AGREED_METHOD, "embedder": "test", "rerank": {"candidate_k": 20}}


def test_capture_standard_rag_records_evidence_raw_output_and_marks_test_data():
    record = capture_standard_rag("How many employees?", FakeRetriever(), OfflineAgentLLM("q"), SETTINGS)
    assert [ref.chunk_id for ref in record.generation_evidence] == ["a", "b"]
    assert all(ref.text_sha256 for ref in record.generation_evidence)
    assert record.raw_llm_output == record.answer.strip() and not record.answer_replaced
    assert record.test_data and record.retrieval_settings["top_k"] == 5
    assert record.usage["llm_calls"] == 1
    assert is_test_run(SETTINGS, live_llm=True) is False
    assert is_test_run({**SETTINGS, "embedder": "hashing-256"}, live_llm=True)


def test_replaced_answer_keeps_raw_claims_with_their_source():
    raw = "NVIDIA had 29,600 employees [chunk:a]. Gaming grew [chunk:bogus]."
    record = capture_standard_rag("How many employees did NVIDIA report?", FakeRetriever(), FixedLLM(raw), SETTINGS,
                                  live_llm=True)
    assert record.answer == ABSTENTION_MESSAGE and record.raw_llm_output == raw and record.answer_replaced
    assert not record.test_data
    rows = dataset.candidate_rows(record, record_path="r", corpus=CORPUS, benchmark=BENCHMARK, groups={})
    assert [(row["answer_text_source"], row["citation_status"]) for row in rows] == [
        ("raw_llm_output", "cited"), ("raw_llm_output", "invalid_citation")]
    assert rows[0]["claim_id"].endswith("-rc001")


def test_capture_agentic_rag_finds_the_synthesis_call():
    record = capture_agentic_rag("How many employees?", CORPUS, FakeRetriever(), OfflineAgentLLM("q"), SETTINGS)
    assert record.strategy == "agentic_rag" and record.test_data
    assert record.raw_llm_output.startswith("Offline integration test response.")
    assert {ref.chunk_id for ref in record.generation_evidence} == {"a", "b"}
    assert record.usage["llm_calls"] == 2


def _script():
    spec = importlib.util.spec_from_file_location("verification_data", ROOT / "Code/scripts/verification_data.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_script_validates_the_empty_template(capsys):
    module = _script()
    benchmark = str(ROOT / "data/benchmark/questions.csv")
    assert module.main(["validate", str(ROOT / "data/verification/claims_template.csv"), "--benchmark", benchmark]) == 0
    assert '"total": 0' in capsys.readouterr().out


class FailingLLM:
    def __init__(self):
        self.calls = 0

    def generate(self, prompt):
        self.calls += 1
        raise LLMClientError("Claude generation failed: NoCredentialsError")


def test_cost_cap_logs_every_call_and_refuses_calls_that_could_pass_the_cap(tmp_path):
    ledger = tmp_path / "costs.jsonl"
    client = CostCappedLLMClient(FixedLLM("ok"), ledger, 0.05, max_output_tokens=1000)
    client.generate("hello")
    assert client.spent() == pytest.approx(call_cost(3, 2))
    failing = FailingLLM()
    with pytest.raises(LLMClientError):
        CostCappedLLMClient(failing, ledger, 0.05, max_output_tokens=1000).generate("hello")
    assert client.spent() > 0.0165  # a failed call is charged at its worst case
    blocked = FailingLLM()
    with pytest.raises(BudgetExceededError, match="Cost cap"):
        CostCappedLLMClient(blocked, ledger, 0.05, max_output_tokens=3000).generate("hello")
    assert blocked.calls == 0 and len(ledger.read_text().splitlines()) == 2


def test_client_errors_and_cost_cap_stops_are_failures_not_answers(tmp_path):
    failed = capture_standard_rag("Q?", FakeRetriever(), FailingLLM(), SETTINGS, live_llm=True)
    assert failed.answer == SERVICE_ERROR_MESSAGE and "NoCredentialsError" in failure_reason(failed)
    capped = CostCappedLLMClient(FixedLLM("x"), tmp_path / "c.jsonl", 0.0, max_output_tokens=10)
    stopped = capture_standard_rag("Q?", FakeRetriever(), capped, SETTINGS, live_llm=True)
    assert stopped.answer == BUDGET_ERROR_MESSAGE and "Cost cap" in failure_reason(stopped)
    agentic = capture_agentic_rag("Q?", CORPUS, FakeRetriever(), FailingLLM(), SETTINGS, live_llm=True)
    assert "NoCredentialsError" in failure_reason(agentic)
    good = capture_standard_rag("Q?", FakeRetriever(), FixedLLM("Employees were 29,600 [chunk:a]."), SETTINGS)
    assert failure_reason(good) is None
    assert good.usage["estimated_cost_usd"] == pytest.approx(call_cost(3, 2))


def test_agreed_retriever_reuses_a_current_index_and_never_rebuilds(tmp_path):
    from evidenceroute.retrieval.dense import DenseRetriever, HashingEmbedder

    missing = tmp_path / "missing"
    with pytest.raises(FileNotFoundError):
        build_agreed_retriever(CORPUS, method="hybrid", embedder="hashing", index_path=missing)
    assert not missing.exists()
    for name in ("current", "stale"):
        dense = DenseRetriever(CORPUS, HashingEmbedder(), index_path=tmp_path / name)
        dense.build()
        dense.client.close()
    with pytest.raises(RuntimeError, match="not rebuilding"):
        build_agreed_retriever(ChunkCorpus([EMPLOYEES]), method="hybrid", embedder="hashing",
                               index_path=tmp_path / "stale")
    retriever, settings = build_agreed_retriever(CORPUS, method="hybrid", embedder="hashing",
                                                 index_path=tmp_path / "current")
    assert retriever.search("employees countries", top_k=1)[0].chunk.chunk_id == "a"
    assert settings["index_path"] == str(tmp_path / "current") and is_test_run(settings, live_llm=True)


def test_import_rlm_keeps_the_live_copy_of_a_duplicated_answer(tmp_path):
    report = {"question": "Q?", "answer": "A [chunk:a].", "model_name": "us.anthropic.claude-sonnet-4-5-20250929-v1:0"}
    replay, live = tmp_path / "replay.json", tmp_path / "live.json"
    replay.write_text(json.dumps({**report, "replay_mode": "offline"}))
    live.write_text(json.dumps(report))
    assert _script().main(["import-rlm", str(replay), str(live), "--out-dir", str(tmp_path / "out")]) == 0
    records = list(dataset.load_records([tmp_path / "out"]).values())
    assert len(records) == 1 and not records[0].test_data and records[0].source == str(live)


def test_live_capture_requires_bedrock_and_skips_questions_already_captured(tmp_path, monkeypatch, capsys):
    monkeypatch.delenv("CLAUDE_PROVIDER", raising=False)
    args = ["capture", "--strategy", "rag", "--question-ids", "q001", "--out-dir", str(tmp_path)]
    assert _script().main([*args, "--llm", "claude"]) == 2
    assert "CLAUDE_PROVIDER=bedrock" in capsys.readouterr().err
    dataset.save_record(_record(question_id="q001"), tmp_path)
    monkeypatch.setenv("CLAUDE_PROVIDER", "bedrock")
    assert _script().main([*args, "--llm", "claude"]) == 0
    assert "already exists" in capsys.readouterr().out


# --- Claim set builder, labeling sheet and label merge --------------------------------------------------------

def _builder():
    spec = importlib.util.spec_from_file_location("build_verification_claims",
                                                  ROOT / "Code/scripts/build_verification_claims.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_excerpt_window_contains_a_claim_late_in_a_long_line():
    line = "x" * 1000 + " The claim sits here." + "y" * 1000
    start = line.index("The claim")
    excerpt = dataset.excerpt_around(line, start, start + len("The claim sits here."))
    assert "The claim sits here." in excerpt and excerpt.startswith("…") and excerpt.endswith("…")
    assert len(excerpt) <= dataset.EXCERPT_CHARS + 2
    assert dataset.excerpt_around("short line", 0, 5) == "short line"


def test_builder_selection_filters_notes_lead_ins_and_dangling_references():
    skip = _builder().selection_skip
    row = lambda text, kind="sentence": {"claim_text": text, "claim_kind": kind}  # noqa: E731
    assert skip(row("The cited filings describe different mechanisms.")) == "process_note"
    assert skip(row("GOOGL FY2024 filing.")) == "process_note"
    assert skip(row("The segments in its 2023 annual report are:")) == "lead_in"
    assert skip(row("This was driven by lower semi-custom sales.")) == "needs_context"
    assert skip(row("Completed Acquisition of Marathon Oil Corporation")) == "no_sentence_end"
    assert skip(row("AMD | $2.6 billion | 2024", "table_row")) is None
    assert skip(row("NVIDIA had 29,600 employees in 36 countries.")) is None


def test_builder_near_duplicates():
    near = _builder().near_duplicate
    assert near("JPMorganChase employed more people, by approximately 104,000 employees.",
                "JPMorganChase employed more people, by roughly 104,000 employees.")
    assert not near("Cisco completed the acquisition of Splunk.", "Revenue decreased 6% in fiscal 2024.")


def test_builder_perturbations_keep_markers_and_skip_years_dates_and_form_names():
    import random

    builder, rng = _builder(), random.Random(0)
    raw = "As of June 30, 2024, the FY2024 10-K reported 228,000 employees [chunk:a]."
    new, detail = builder.perturb(raw, "sentence", "number_change", rng, [])
    assert new == "As of June 30, 2024, the FY2024 10-K reported 428,000 employees [chunk:a]." and detail == "228,000 -> 428,000"
    assert builder.perturb("Revenue rose in 2024 [chunk:a].", "sentence", "number_change", rng, []) is None
    new, _ = builder.perturb("Revenue rose in 2024 [chunk:a].", "sentence", "year_change", rng, [])
    assert new == "Revenue rose in 2023 [chunk:a]."
    new, _ = builder.perturb("Revenue rose in 2024 [chunk:a].", "sentence", "direction_flip", rng, [])
    assert new == "Revenue fell in 2024 [chunk:a]."
    new, _ = builder.perturb("Intel Corp says Intel uses TSMC [chunk:a].", "sentence", "company_swap", rng, [])
    assert new == "AMD says AMD uses TSMC [chunk:a]."
    assert builder.perturb("AMD and NVIDIA both use TSMC [chunk:a].", "sentence", "company_swap", rng, []) is None
    new, detail = builder.perturb("Revenue was $2.6 billion [chunk:a] [chunk:b].", "sentence", "citation_swap", rng,
                                  ["a", "b", "c"])
    assert new == "Revenue was $2.6 billion [chunk:c] ." and detail == "a;b -> c"
    new, _ = builder.perturb("Revenue was $2.6 billion [chunk:a].", "sentence", "added_corpus_wide_scope", rng, [])
    assert new == "Revenue was $2.6 billion" + builder.SCOPE + " [chunk:a]."
    assert builder.perturb("AMD | $2.6 billion |", "table_row", "added_unsupported_cause", rng, []) is None


def _claims_for_sheet(tmp_path):
    record = _record()
    record_path = tmp_path / "rag-x.json"
    record_path.write_text(record.model_dump_json(), encoding="utf-8")
    rows = dataset.candidate_rows(record, record_path=str(record_path), corpus=CORPUS, benchmark=BENCHMARK, groups={})
    rows.append({**rows[0], "claim_id": "rag-x-c001-x1", "claim_origin": "constructed_perturbation",
                 "derived_from_claim_id": "rag-x-c001", "claim_text": "NVIDIA had 49,600 employees."})
    path = tmp_path / "claims.csv"
    dataset.write_rows(path, rows, dataset.CLAIM_COLUMNS)
    return path, rows


def test_labeling_sheet_hides_ids_and_origin_and_shows_evidence(tmp_path, monkeypatch):
    module = _script()
    monkeypatch.setattr(module, "_corpus", lambda path: CORPUS)
    claims, rows = _claims_for_sheet(tmp_path)
    out = tmp_path / "sheet"
    assert module.main(["labeling-sheet", "--claims", str(claims), "--out-dir", str(out)]) == 0
    sheet = (out / "labeling-sheet.md").read_text(encoding="utf-8")
    labels = dataset.read_rows(out / "labels.csv")
    key = dataset.read_rows(out / "labeling-key.csv")
    assert len(labels) == len(key) == len(rows) == 3
    assert {row["claim_id"] for row in key} == {row["claim_id"] for row in rows}
    assert list(labels[0]) == list(dataset.LABEL_SHEET_COLUMNS)
    assert all(not row[name] for row in labels for name in ("gold_label", "gold_reason", "reviewer"))
    for hidden in ("rag-x", "constructed", "generated", "derived"):
        assert hidden not in sheet and hidden not in (out / "labels.csv").read_text(encoding="utf-8")
    assert EMPLOYEES.text in sheet and "Full generation evidence (1 chunks)" in sheet
    assert module.main(["labeling-sheet", "--claims", str(claims), "--out-dir", str(out)]) == 1  # no overwrite


def test_merge_labels_round_trip_conflicts_and_second_reviewer(tmp_path):
    module = _script()
    claims, rows = _claims_for_sheet(tmp_path)
    key_path, labels_path = tmp_path / "key.csv", tmp_path / "labels.csv"
    dataset.write_rows(key_path, [{"sheet_id": f"L{n}", "claim_id": row["claim_id"]} for n, row in enumerate(rows)],
                       ("sheet_id", "claim_id"))
    labels = [{**dict.fromkeys(dataset.LABEL_SHEET_COLUMNS, ""), "sheet_id": "L0", "gold_label": "supported",
               "reviewer": "r1"},
              {**dict.fromkeys(dataset.LABEL_SHEET_COLUMNS, ""), "sheet_id": "L2"}]  # unlabeled: left alone
    dataset.write_rows(labels_path, labels, dataset.LABEL_SHEET_COLUMNS)
    args = ["merge-labels", str(labels_path), "--key", str(key_path), "--claims", str(claims)]
    assert module.main(args) == 0
    merged = {row["claim_id"]: row for row in dataset.read_rows(claims)}
    assert merged["rag-x-c001"]["gold_label"] == "supported" and merged["rag-x-c001"]["reviewer"] == "r1"
    assert merged["rag-x-c001-x1"]["gold_label"] == ""

    dataset.write_rows(labels_path, [{**labels[0], "gold_label": "unsupported"}], dataset.LABEL_SHEET_COLUMNS)
    assert module.main(args) == 1  # a different existing label is not replaced without --force
    assert dataset.read_rows(claims)[0]["gold_label"] == "supported"
    assert module.main([*args, "--second"]) == 0
    first = dataset.read_rows(claims)[0]
    assert (first["gold_label"], first["second_label"], first["second_reviewer"]) == ("supported", "unsupported", "r1")

    dataset.write_rows(labels_path, [{**labels[0], "gold_label": "true"}], dataset.LABEL_SHEET_COLUMNS)
    assert module.main([*args, "--force"]) == 1  # invalid label: nothing written
    assert dataset.read_rows(claims)[0]["gold_label"] == "supported"


def test_labeling_sheet_can_leave_out_an_earlier_round(tmp_path, monkeypatch):
    module = _script()
    monkeypatch.setattr(module, "_corpus", lambda path: CORPUS)
    claims, rows = _claims_for_sheet(tmp_path)
    earlier = tmp_path / "earlier-key.csv"
    dataset.write_rows(earlier, [{"sheet_id": "L001", "claim_id": rows[0]["claim_id"]}], ("sheet_id", "claim_id"))
    out = tmp_path / "extra"
    assert module.main(["labeling-sheet", "--claims", str(claims), "--out-dir", str(out), "--exclude-key", str(earlier),
                        "--id-prefix", "E"]) == 0
    key = dataset.read_rows(out / "labeling-key.csv")
    assert [row["sheet_id"] for row in key] == ["E001", "E002"]
    assert {row["claim_id"] for row in key} == {row["claim_id"] for row in rows[1:]}


def _add_script():
    spec = importlib.util.spec_from_file_location("add_heldout_claims", ROOT / "Code/scripts/add_heldout_claims.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.mark.skipif(not (ROOT / "data/verification/claims.csv").is_file(), reason="claim dataset not present")
def test_extra_heldout_claims_follow_split_and_parent_rules_and_append_only(tmp_path, monkeypatch):
    import shutil

    module = _add_script()
    source = ROOT / "data/verification"
    claims = [row for row in dataset.read_rows(source / "claims.csv") if not row["claim_id"].endswith("e1")
              and "-e1m" not in row["claim_id"]]
    records = {record.answer_id: (path, record) for path, record in dataset.load_records([source / "answers"]).items()}
    benchmark = dataset.load_benchmark(ROOT / "data/benchmark/questions.csv")
    groups = dataset.load_groups(source / "question_groups.csv")
    rows, intents = module.build_rows(claims, records, None, benchmark, groups, "data/verification/answers")
    parents = {row["claim_id"]: row for row in claims}
    assert len(rows) == len(intents) == 14 and {row["split"] for row in rows} == {"heldout"}
    assert all(row[name] == "" for row in rows for name in dataset.HUMAN_FIELDS)
    assert not {row["claim_id"] for row in rows} & set(parents)
    for row in rows:
        if row["claim_origin"] == "constructed_perturbation":
            assert parents[row["derived_from_claim_id"]]["split"] == "heldout"
            assert row["claim_text"] == parents[row["derived_from_claim_id"]]["claim_text"]
            assert row["cited_chunk_ids"] != parents[row["derived_from_claim_id"]]["cited_chunk_ids"]

    # Appending twice is refused, and the existing rows stay byte-for-byte the same.
    work = tmp_path / "verification"
    work.mkdir()
    for name in ("claims.csv", "perturbations.csv", "question_groups.csv"):
        shutil.copy2(source / name, work / name)
    shutil.copytree(source / "answers", work / "answers")
    monkeypatch.setattr(module, "load_chunks", lambda path: None)
    monkeypatch.chdir(ROOT)
    before = (work / "claims.csv").read_bytes()
    if any(row["claim_id"].endswith("-e1") for row in dataset.read_rows(work / "claims.csv")):
        assert module.main(["--dir", str(work)]) == 1
        assert (work / "claims.csv").read_bytes() == before
    else:
        assert module.main(["--dir", str(work)]) == 0
        assert (work / "claims.csv").read_bytes().startswith(before)
        assert module.main(["--dir", str(work)]) == 1


# --- LLM judge (round 3) ------------------------------------------------------------------------------------

from evidenceroute.verification import evaluation, judge_claims  # noqa: E402
from evidenceroute.verification.judge import (  # noqa: E402
    JUDGE_SYSTEM,
    JudgeCache,
    JudgeConfig,
    LLMClaimJudge,
    MockJudgeLLM,
    parse_verdict,
    render_prompt,
)

MOCK = JudgeConfig(model_name="mock-judge")


def _verdict(label, reason=None):
    return json.dumps({"claim": "C1", "label": label, "reason": reason, "explanation": "because"})


class RaisingLLM:
    def __init__(self, error):
        self.error, self.calls = error, 0

    def generate(self, prompt):
        self.calls += 1
        raise self.error


def test_mock_judge_end_to_end_records_verdicts_and_usage():
    llm = MockJudgeLLM(lambda prompt: _verdict("unsupported", "contradicted") if "Gaming" in prompt
                       else _verdict("supported"))
    judge = LLMClaimJudge(llm, MOCK)
    answer = "NVIDIA had 29,600 employees [chunk:a]. Gaming rose [chunk:b]. NVIDIA leases office space in Santa Clara."
    report = verify_answer("Q?", answer, [EMPLOYEES, GAMING], corpus=CORPUS, generation_evidence=[EMPLOYEES, OTHER],
                           judge=judge)
    assert [(claim.support, claim.reason) for claim in report.claims] == [
        ("supported", None), ("unsupported", "contradicted"), ("supported", None)]
    assert report.usage.model_calls == 3 and report.usage.input_tokens > 0
    assert report.usage.estimated_cost_usd > 0
    assert report.verifier_version == "0.2.0" and report.answer == answer
    assert "Santa Clara" in llm.prompts[2] and "29,600" in llm.prompts[2]  # uncited: whole generation evidence
    assert "Santa Clara" not in llm.prompts[0]  # cited: own cited chunk only


@pytest.mark.parametrize("output, reason", [
    ("not json", "malformed_output"),
    (_verdict("great"), "malformed_output"),
    (_verdict("not_checked"), "malformed_output"),
    (_verdict("unsupported", "vibes"), "malformed_output"),
    (json.dumps({"reason": None}), "malformed_output"),
])
def test_malformed_outputs_are_not_checked(output, reason):
    report = verify_answer("Q?", "NVIDIA had 29,600 employees [chunk:a].", [EMPLOYEES], corpus=CORPUS,
                           judge=LLMClaimJudge(MockJudgeLLM(lambda prompt: output), MOCK))
    assert (report.claims[0].support, report.claims[0].reason) == ("not_checked", reason)
    assert report.overall_status == "not_checked"


def test_parse_verdict_accepts_fences_and_null_like_reasons():
    assert parse_verdict("```json\n" + _verdict("supported", "none") + "\n```").reason is None
    assert parse_verdict(_verdict("unsupported", "Contradicted")).reason == "contradicted"


@pytest.mark.parametrize("error", [LLMClientError("boom"), TimeoutError()])
def test_provider_errors_and_timeouts_are_not_checked(error):
    llm = RaisingLLM(error)
    report = verify_answer("Q?", "NVIDIA had 29,600 employees [chunk:a]. Gaming fell [chunk:b].",
                           [EMPLOYEES, GAMING], corpus=CORPUS, judge=LLMClaimJudge(llm, MOCK))
    assert {(claim.support, claim.reason) for claim in report.claims} == {("not_checked", "provider_error")}
    assert llm.calls == 2


def test_cost_cap_stops_and_later_claims_are_not_called(tmp_path):
    inner = MockJudgeLLM()
    capped = CostCappedLLMClient(inner, tmp_path / "ledger.jsonl", 0.0001, max_output_tokens=600)
    report = verify_answer("Q?", "NVIDIA had 29,600 employees [chunk:a]. Gaming fell [chunk:b].",
                           [EMPLOYEES, GAMING], corpus=CORPUS, judge=LLMClaimJudge(capped, MOCK))
    assert {(claim.support, claim.reason) for claim in report.claims} == {("not_checked", "budget_exhausted")}
    assert inner.prompts == []


def test_prompt_over_the_input_limit_is_budget_exhausted_without_a_call():
    llm = MockJudgeLLM()
    judge = LLMClaimJudge(llm, JudgeConfig(model_name="mock-judge", max_input_tokens=100))
    report = verify_answer("Q?", "NVIDIA had 29,600 employees [chunk:a].", [EMPLOYEES], corpus=CORPUS, judge=judge)
    assert (report.claims[0].support, report.claims[0].reason) == ("not_checked", "budget_exhausted")
    assert judge.log[0].status == "over_limit" and judge.log[0].estimated_input_tokens > 100
    assert llm.prompts == []


def test_cache_hit_makes_no_call_and_cache_only_miss_is_not_checked(tmp_path):
    cache = JudgeCache(tmp_path / "cache")
    first = MockJudgeLLM()
    answer = "NVIDIA had 29,600 employees [chunk:a]."
    verify_answer("Q?", answer, [EMPLOYEES], corpus=CORPUS, judge=LLMClaimJudge(first, MOCK, cache=cache))
    second = RaisingLLM(AssertionError("must not be called"))
    judge = LLMClaimJudge(second, MOCK, cache=cache)
    report = verify_answer("Q?", answer, [EMPLOYEES], corpus=CORPUS, judge=judge)
    assert report.claims[0].support == "supported" and second.calls == 0
    assert judge.log[0].cache_hit and judge.log[0].input_tokens and report.usage.model_calls == 0

    offline = LLMClaimJudge(None, MOCK, cache=cache, cache_only=True)
    other = verify_answer("Q?", "Gaming fell [chunk:b].", [GAMING], corpus=CORPUS, judge=offline)
    assert other.claims[0].support == "not_checked" and offline.log[0].status == "cache_miss"


def test_judge_uses_canonical_text_only():
    tampered = EMPLOYEES.model_copy(update={"text": "We had 99,999 employees."})
    stray = make_chunk("z", "Fabricated chunk text.")
    llm = MockJudgeLLM()
    report = verify_answer("Q?", "NVIDIA had 29,600 employees [chunk:a][chunk:z].", [tampered, stray],
                           corpus=CORPUS, judge=LLMClaimJudge(llm, MOCK))
    assert report.claims[0].citation_status == "invalid_citation"
    assert "29,600 employees in 36 countries" in llm.prompts[0]
    assert "99,999" not in llm.prompts[0] and "Fabricated" not in llm.prompts[0]

    missing = MockJudgeLLM()
    report = verify_answer("Q?", "NVIDIA had 29,600 employees [chunk:z].", [stray], corpus=CORPUS,
                           judge=LLMClaimJudge(missing, MOCK))
    assert report.claims[0].support == "insufficient_evidence" and missing.prompts == []

    no_corpus = MockJudgeLLM()
    report = verify_answer("Q?", "NVIDIA had 29,600 employees [chunk:a]. It is the leader.", [EMPLOYEES], corpus=None,
                           generation_evidence=[EMPLOYEES], judge=LLMClaimJudge(no_corpus, MOCK))
    assert {claim.support for claim in report.claims} == {"not_checked"} and no_corpus.prompts == []

    generation = MockJudgeLLM()
    report = verify_answer("Q?", "It is the market leader.", [], corpus=CORPUS,
                           generation_evidence=[tampered, stray], judge=LLMClaimJudge(generation, MOCK))
    assert "29,600 employees in 36 countries" in generation.prompts[0]
    assert "99,999" not in generation.prompts[0] and "Fabricated" not in generation.prompts[0]


def test_table_row_prompt_includes_its_header():
    claim = Claim(claim_id="k1", text="| NVIDIA | 29,600 |", raw_text="", kind="table_row", line=0, start=0, end=1,
                  context="| Company | Employees |", chunk_ids=["a"], citation_status="cited")
    prompt = render_prompt("Q?", claim, [EMPLOYEES])
    assert "Table header: | Company | Employees |" in prompt and "Claim C1:" in prompt


SENTINEL = "SENTINEL-GOLD-7f3a"


def _eval_rows(tmp_path):
    record = _record(generation_evidence=[dataset.EvidenceRef(chunk_id="a"), dataset.EvidenceRef(chunk_id="c")])
    record_path = tmp_path / "rag-x.json"
    record_path.write_text(record.model_dump_json(), encoding="utf-8")
    base = dict.fromkeys(dataset.CLAIM_COLUMNS, SENTINEL)
    base.update(question="How many employees did NVIDIA report?", claim_kind="sentence", answer_excerpt="",
                answer_record_path=str(record_path), split="heldout", claim_origin="generated")
    rows = [
        {**base, "claim_id": f"{SENTINEL}-c001", "claim_text": "NVIDIA had 29,600 employees.", "cited_chunk_ids": "a",
         "gold_label": "supported", "second_label": "supported"},
        {**base, "claim_id": f"{SENTINEL}-c001-x1-e1", "claim_text": "NVIDIA had 49,600 employees.",
         "cited_chunk_ids": "a", "gold_label": "unsupported", "second_label": "unsupported",
         "claim_origin": "constructed_perturbation"},
        {**base, "claim_id": f"{SENTINEL}-e1m1", "claim_text": "NVIDIA leases offices in Santa Clara.",
         "cited_chunk_ids": "", "gold_label": "supported", "second_label": "partially_supported",
         "claim_origin": "constructed_manual"},
    ]
    return rows


def test_judge_never_sees_gold_reviewer_fields_or_claim_ids(tmp_path):
    rows = _eval_rows(tmp_path)
    llm = MockJudgeLLM()
    predictions = evaluation.predict(rows, LLMClaimJudge(llm, MOCK), CORPUS)
    assert len(llm.prompts) == 3
    assert all(SENTINEL not in prompt for prompt in llm.prompts)
    assert "Santa Clara" in llm.prompts[2]  # uncited: generation evidence from the answer record
    assert all(not any(SENTINEL in str(value) for key, value in p.items() if key != "claim_id") for p in predictions)
    for module in (evaluation, __import__("evidenceroute.verification.judge", fromlist=["x"])):
        code = Path(module.__file__).read_text(encoding="utf-8").replace(module.__doc__, "")
        assert "perturbations" not in code


def test_prompt_examples_use_no_dataset_chunk_or_claim():
    rows = dataset.read_rows(ROOT / "data/verification/claims.csv")
    cited = {ident for row in rows for ident in row["cited_chunk_ids"].split(";") if ident}
    assert cited and not any(ident in JUDGE_SYSTEM for ident in cited)
    assert not any(row["claim_text"].strip() and row["claim_text"].strip() in JUDGE_SYSTEM for row in rows)


def test_metrics_on_a_hand_computed_case():
    gold = ["supported", "supported", "unsupported", "partially_supported", "insufficient_evidence"]
    pred = ["supported", "unsupported", "unsupported", "not_checked", "insufficient_evidence"]
    m = evaluation.classification_metrics(gold, pred)
    assert m["accuracy"] == pytest.approx(0.6) and m["coverage"] == pytest.approx(0.8)
    assert m["per_class"]["supported"] == pytest.approx({"precision": 1.0, "recall": 0.5, "f1": 2 / 3, "support": 2})
    assert m["per_class"]["unsupported"]["precision"] == pytest.approx(0.5)
    assert m["macro_f1"] == pytest.approx((2 / 3 + 2 / 3 + 0 + 1) / 4)
    assert m["judged_only"] == pytest.approx({"n": 4, "accuracy": 0.75, "macro_f1": m["judged_only"]["macro_f1"]})
    assert m["confusion"]["partially_supported"]["not_checked"] == 1
    assert m["unsupported_detection"]["precision"] == pytest.approx(0.5)
    assert m["unsupported_detection"]["recall"] == pytest.approx(1.0)
    assert evaluation.cohen_kappa(["a", "b", "a", "b"], ["a", "b", "a", "b"]) == pytest.approx(1.0)
    assert evaluation.cohen_kappa(["a", "a", "b", "b"], ["a", "b", "a", "b"]) == pytest.approx(0.0)
    assert evaluation.cohen_kappa(["a"], ["a"]) is None


def test_score_reports_views_breakdowns_agreement_and_over_limit(tmp_path):
    rows = _eval_rows(tmp_path)
    sizes = [p["estimated_input_tokens"] for p in evaluation.predict(rows, LLMClaimJudge(MockJudgeLLM(), MOCK), CORPUS)]
    assert sizes[2] > max(sizes[:2])  # the uncited claim carries the whole generation evidence
    judge = LLMClaimJudge(MockJudgeLLM(), JudgeConfig(model_name="mock-judge", max_input_tokens=max(sizes[:2])))
    predictions = evaluation.predict(rows, judge, CORPUS)
    report = evaluation.score(rows, predictions, split="heldout", config=judge.config)
    assert set(report["views"]) == {"all", "original_without_extra"}
    assert report["views"]["original_without_extra"]["n"] == 1
    view = report["views"]["all"]
    assert view["by_citation"]["uncited"]["n"] == 1 and view["by_origin"]["constructed"]["n"] == 2
    assert view["reviewer_agreement"]["n_double_labeled"] == 3
    assert view["below_target_labels"]["insufficient_evidence"] == 0
    over = report["usage"]["over_limit"]
    assert [item["claim_id"] for item in over] == [rows[2]["claim_id"]]
    assert predictions[2]["predicted"] == "not_checked"


def _eval_script():
    spec = importlib.util.spec_from_file_location("evaluate_verification",
                                                  ROOT / "Code/scripts/evaluate_verification.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_heldout_refuses_without_a_matching_freeze_and_mock_never_writes_results(tmp_path, monkeypatch, capsys):
    module = _eval_script()
    monkeypatch.setattr(module, "_corpus", lambda path: CORPUS)
    rows = _eval_rows(tmp_path)
    claims = tmp_path / "claims.csv"
    dataset.write_rows(claims, rows, dataset.CLAIM_COLUMNS)
    out = tmp_path / "out"
    args = ["--claims", str(claims), "--out-dir", str(out)]
    assert module.main(["run", "--split", "heldout", "--provider", "mock", *args]) == 2
    assert "freeze.json not found" in capsys.readouterr().err
    assert module.main(["run", "--split", "heldout", "--provider", "claude", "--cache-only",
                        "--cache-dir", str(tmp_path / "c"), *args]) == 2

    config = JudgeConfig()
    frozen = {**evaluation.fingerprint(config), "prompt_sha256": "changed"}
    frozen["fingerprint"] = "stale"
    out.mkdir()
    (out / "freeze.json").write_text(json.dumps(frozen), encoding="utf-8")
    assert module.check_freeze(out / "freeze.json", config).startswith("the verifier differs")
    (out / "freeze.json").write_text(json.dumps(evaluation.fingerprint(config)), encoding="utf-8")
    assert module.check_freeze(out / "freeze.json", config) is None
    assert module.check_freeze(out / "freeze.json", JudgeConfig(max_output_tokens=601)) is not None

    assert module.main(["run", "--split", "dev", "--provider", "mock", "--claims", str(claims)]) == 2
    assert "test data" in capsys.readouterr().err
    assert module.main(["freeze", "--out-dir", str(out)]) == 2  # no dev metrics


def test_mock_dev_run_writes_metrics_and_cannot_be_frozen(tmp_path, monkeypatch):
    module = _eval_script()
    monkeypatch.setattr(module, "_corpus", lambda path: CORPUS)
    rows = [{**row, "split": "dev"} for row in _eval_rows(tmp_path)]
    claims = tmp_path / "claims.csv"
    dataset.write_rows(claims, rows, dataset.CLAIM_COLUMNS)
    out = tmp_path / "out"
    assert module.main(["run", "--split", "dev", "--provider", "mock", "--quiet", "--claims", str(claims),
                        "--out-dir", str(out)]) == 0
    metrics = json.loads((out / "metrics_dev.json").read_text(encoding="utf-8"))
    assert metrics["test_data"] and metrics["views"]["all"]["n"] == 3 and metrics["complete"]
    assert {"predictions_dev.csv", "confusion_dev.csv"} <= {path.name for path in out.iterdir()}
    assert module.main(["freeze", "--out-dir", str(out)]) == 2
    assert module.main(["agreement", "--claims", str(claims), "--out-dir", str(out)]) == 0
    assert json.loads((out / "agreement.json").read_text(encoding="utf-8"))["dev"]["n_double_labeled"] == 3
