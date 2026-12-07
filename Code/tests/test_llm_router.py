"""Prompted LLM scope router (Issue #36). Offline: scripted and mock clients only, no AWS and no paid call."""

import csv
import importlib.util
import json
import math
import re
from pathlib import Path

import pytest

from evidenceroute.research.llm_client import LLMClientError, LLMResult
from evidenceroute.routing import llm_evaluation as ev
from evidenceroute.routing import llm_router as lr
from evidenceroute.routing.llm_router import (
    LLMRouter,
    LLMRouterConfig,
    LLMRouterError,
    MockScopeLLM,
    RouterCache,
    RunBudget,
    few_shot_examples,
    parse_scope,
    prompt_template,
)
from evidenceroute.schemas import RouterResult
from evidenceroute.verification.capture import call_cost

ROOT = Path(__file__).resolve().parents[2]
BENCHMARK = ROOT / "data/benchmark/questions.csv"
ROUTING = ROOT / "data/routing/questions.csv"
QUESTION = "How did Apple's net sales change from fiscal 2023 to fiscal 2024?"
EXPECTED_EXAMPLES = ["q010", "q022", "q046", "q045", "q055", "q062"]


def load_script():
    spec = importlib.util.spec_from_file_location("evaluate_llm_router", ROOT / "Code/scripts/evaluate_llm_router.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def rows(path):
    with open(path, encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream))


class ScriptedClient:
    """Returns the scripted replies in order; an exception instance is raised instead."""

    model_name = "scripted"

    def __init__(self, replies, input_tokens=100, output_tokens=5):
        self.replies = list(replies)
        self.prompts = []
        self.input_tokens, self.output_tokens = input_tokens, output_tokens

    def generate(self, prompt):
        self.prompts.append(prompt)
        reply = self.replies.pop(0)
        if isinstance(reply, BaseException):
            raise reply
        return LLMResult(text=reply, model_name=self.model_name, latency_seconds=9.0,
                         input_tokens=self.input_tokens, output_tokens=self.output_tokens)


class Clock:
    """Each attempt takes 0.5 s (the router reads the clock before and after a call)."""

    def __init__(self):
        self.t = 0.0

    def __call__(self):
        self.t += 0.25
        return self.t


def router(replies, *, mode="zero_shot", cap=5.0, cache=None, max_retries=2, budget=None, **config):
    client = ScriptedClient(replies)
    cfg = LLMRouterConfig(mode=mode, max_retries=max_retries, **config)
    return LLMRouter(client, cfg, budget=budget or RunBudget(cap), cache=cache, clock=Clock()), client


def wrapped(cause):
    """What ClaudeClient raises: LLMClientError with only the type name, the original chained as __cause__."""

    try:
        raise LLMClientError(f"Claude generation failed: {type(cause).__name__}") from cause
    except LLMClientError as exc:
        return exc


# ------------------------------------------------------------------------------------------ prompts

def test_zero_shot_prompt_has_rules_format_and_question_but_no_examples():
    prompt = LLMRouter(None, LLMRouterConfig(mode="zero_shot"), cache_only=True).prompt_for(f"  {QUESTION} \n")
    assert prompt.endswith(f"Question: {QUESTION}\n\nReturn the JSON object for this question.")
    for text in ("simple: one filing (one company's 10-K for one fiscal year)",
                 "A comparison with an earlier year that is reported inside that same filing is still simple",
                 "two different sections of the same filing",
                 "the set of relevant filers is left open",
                 "even when the question limits the search to a sector",
                 "Classify the wording of the question, not the size of the collection",
                 "Scope is separate from answerability",
                 '{"scope": "<label>"}'):
        assert text in prompt
    assert "Answer:" not in prompt and "Examples" not in prompt
    assert prompt.count("Question: ") == 1
    assert "confidence" not in prompt.lower()


def test_few_shot_prompt_contains_exactly_the_six_examples_then_the_question():
    examples = few_shot_examples(BENCHMARK)
    prompt = LLMRouter(None, LLMRouterConfig(mode="few_shot"), cache_only=True, examples=examples).prompt_for(QUESTION)
    assert prompt.startswith(lr.PROMPT_HEADER)
    assert prompt.count("Answer: ") == 6
    for example in examples:
        assert f"Question: {example.question}\nAnswer: {json.dumps({'scope': example.scope})}" in prompt
    assert prompt.index(lr.FEW_SHOT_OUTRO) > max(prompt.index(e.question) for e in examples)
    assert lr.target_question(prompt) == QUESTION
    assert LLMRouterConfig(mode="few_shot").prompt_version == "fs-v1"
    assert LLMRouterConfig(mode="zero_shot").prompt_version == "zs-v1"


def test_few_shot_selection_is_stratified_deterministic_and_dev_only():
    benchmark = rows(BENCHMARK)
    examples = lr.select_few_shot_examples(benchmark)
    assert [e.question_id for e in examples] == EXPECTED_EXAMPLES
    assert lr.select_few_shot_examples(benchmark) == examples
    by_id = {r["question_id"]: r for r in benchmark}
    assert [(e.scope, e.stratum) for e in examples] == [
        ("simple", "any"), ("simple", "any"), ("multi_source", "cross_filing"),
        ("multi_source", "same_filing_sections"), ("corpus_wide", "cue"), ("corpus_wide", "no_cue")]
    for example in examples:
        row = by_id[example.question_id]
        assert row["eval_split"] == "dev" and row["review_status"] == "approved" and row["scope"] == example.scope
    for scope in lr.LABELS:
        templates = [e.template_id for e in examples if e.scope == scope]
        assert len(templates) == 2 and len(set(templates)) == 2
    # Held-out rows never matter: blank them out and add tempting fake rows; the selection does not change.
    poisoned = [dict(r, question="LEAK", scope="simple") if r["eval_split"] != "dev" else r for r in benchmark]
    poisoned += [{"question_id": f"x{i}", "question": "LEAK which companies", "scope": s, "eval_split": "heldout",
                  "review_status": "approved", "template_id": f"tx{i}", "document_ids": "a;b"}
                 for i, s in enumerate(lr.LABELS)]
    assert lr.select_few_shot_examples(poisoned) == examples


def test_stratum_rules():
    assert lr.stratum_of({"scope": "multi_source", "document_ids": "a;b", "question": "x"}) == "cross_filing"
    assert lr.stratum_of({"scope": "multi_source", "document_ids": "a", "question": "x"}) == "same_filing_sections"
    assert lr.stratum_of({"scope": "multi_source", "document_ids": "", "question": "x"}) is None
    assert lr.stratum_of({"scope": "corpus_wide", "question": "Which filers report X?"}) == "cue"
    assert lr.stratum_of({"scope": "corpus_wide", "question": "Who reports X?"}) == "no_cue"


# --------------------------------------------------------------------------------------- validation

def test_valid_response_gives_router_result_with_no_confidence():
    r, client = router(['{"scope": "multi_source"}'])
    result = r.predict(QUESTION)
    assert result == RouterResult(scope="multi_source", confidence=None)
    assert result.confidence is None
    assert len(client.prompts) == 1


def test_fenced_json_object_is_accepted():
    assert parse_scope('```json\n{"scope": "corpus_wide"}\n```') == ("corpus_wide", None)
    assert parse_scope('  {"scope": "simple"}\n') == ("simple", None)


@pytest.mark.parametrize("text,reason", [
    ('{"scope": "Simple"}', "unknown_label"),
    ('{"scope": "global"}', "unknown_label"),
    ('{"scope": " simple"}', "unknown_label"),
    ('{"scope": "simple", "confidence": 0.9}', "extra_keys"),
    ('{"label": "simple"}', "missing_scope"),
    ("{}", "missing_scope"),
    ('{"scope": 1}', "scope_not_string"),
    ('{"scope": null}', "scope_not_string"),
    ('{"scope": "simple", "scope": "corpus_wide"}', "duplicate_key"),
    ('["simple"]', "not_object"),
    ("The scope is simple.", "not_json"),
    ('{"scope": "simple"} because it names one filing', "not_json"),
    ("", "empty_output"),
])
def test_invalid_responses_are_never_repaired(text, reason):
    assert parse_scope(text) == (None, reason)
    r, _ = router([text], max_retries=0)
    prediction = r.classify(QUESTION)
    assert (prediction.status, prediction.scope, prediction.error) == ("invalid_output", None, reason)
    r, _ = router([text], max_retries=0)
    with pytest.raises(LLMRouterError) as info:
        r.predict(QUESTION)
    assert info.value.prediction.status == "invalid_output"


class ReadTimeoutError(Exception):
    pass


class ClientError(Exception):
    def __init__(self, code):
        super().__init__("An error occurred: AKIAFAKESECRET token=abc")
        self.response = {"Error": {"Code": code, "Message": "secret details"}}


def test_provider_errors_are_classified_without_messages():
    r, _ = router([wrapped(ReadTimeoutError("read timeout at https://bedrock?X-Amz-Signature=abc"))], max_retries=0)
    prediction = r.classify(QUESTION)
    assert (prediction.status, prediction.error, prediction.scope) == ("provider_failure", "ReadTimeoutError", None)

    r, _ = router([wrapped(ClientError("ThrottlingException"))], max_retries=0)
    prediction = r.classify(QUESTION)
    assert prediction.error == "ClientError:ThrottlingException"
    assert "AKIA" not in json.dumps(prediction.as_dict()) and "secret" not in json.dumps(prediction.as_dict())

    truncated = wrapped(LLMClientError("Claude response reached the output token limit."))
    r, _ = router([truncated], max_retries=0)
    prediction = r.classify(QUESTION)
    assert (prediction.status, prediction.error) == ("invalid_output", "output_token_limit")

    r, _ = router([RuntimeError("boom")], max_retries=0)
    assert r.classify(QUESTION).status == "provider_failure"
    r, _ = router([wrapped(ReadTimeoutError())], max_retries=0)
    with pytest.raises(LLMRouterError):
        r.predict(QUESTION)


@pytest.mark.parametrize("question", ["", "   ", "\n\t", None])
def test_empty_question_is_rejected_before_any_call(question, tmp_path):
    r, client = router(['{"scope": "simple"}'], cache=RouterCache(tmp_path))
    with pytest.raises(ValueError):
        r.classify(question)
    with pytest.raises(ValueError):
        r.predict(question)
    assert client.prompts == [] and not any(tmp_path.iterdir())


def test_live_router_requires_a_finite_cost_cap():
    with pytest.raises(ValueError):
        LLMRouter(ScriptedClient([]), LLMRouterConfig())
    for cap in (0, -1, math.inf, math.nan, True):
        with pytest.raises(ValueError):
            RunBudget(cap)


def test_mock_execution():
    client = MockScopeLLM()
    r = LLMRouter(client, LLMRouterConfig(mode="few_shot", model_name=lr.MOCK_MODEL), budget=RunBudget(1.0))
    predictions = r.classify_many(["Which companies mention CoWoS?", "Compare Visa and Mastercard headcount.",
                                   "What was Apple's revenue in fiscal 2024?"])
    assert [p.scope for p in predictions] == ["corpus_wide", "multi_source", "simple"]
    assert len(client.prompts) == 3 and all(p.model_name == lr.MOCK_MODEL for p in predictions)
    assert r.predict_many(["What was Apple's revenue in fiscal 2024?"]) == [RouterResult(scope="simple")]


# --------------------------------------------------------------------- metadata, retries and budget

def test_token_latency_and_cost_metadata():
    r, _ = router(['{"scope": "simple"}'])
    p = r.classify(QUESTION)
    assert (p.calls, p.retries, p.input_tokens, p.output_tokens, p.usage_complete) == (1, 0, 100, 5, True)
    assert p.latency_seconds == pytest.approx(0.25)  # wall time from the router clock, not the client's value
    assert p.cost_usd == pytest.approx(call_cost(100, 5)) and p.cost_basis == "usage"
    assert p.cache_status == "disabled" and p.original_latency_seconds is None
    assert p.prompt_sha256 == lr.sha256_text(r.prompt_for(QUESTION))


def test_bounded_retries_count_every_attempt():
    replies = ['{"scope": "nope"}', wrapped(ReadTimeoutError()), '{"scope": "corpus_wide"}']
    r, client = router(replies, max_retries=2)
    p = r.classify(QUESTION)
    assert p.status == "ok" and p.scope == "corpus_wide"
    assert (p.calls, p.retries, len(client.prompts)) == (3, 2, 3)
    assert [a.status for a in p.attempts] == ["invalid_output", "provider_failure", "ok"]
    assert p.first_attempt_status == "invalid_output"
    assert p.input_tokens == 200 and p.output_tokens == 10 and not p.usage_complete
    worst = r.worst_case_usd(r.prompt_for(QUESTION))
    assert p.cost_usd == pytest.approx(2 * call_cost(100, 5) + worst) and p.cost_basis == "mixed"
    assert p.latency_seconds == pytest.approx(0.75)
    assert len(set(client.prompts)) == 1  # every retry sends the identical prompt

    r, client = router([wrapped(ReadTimeoutError())] * 5, max_retries=2)
    p = r.classify(QUESTION)
    assert (p.status, p.calls, p.retries, len(client.prompts)) == ("provider_failure", 3, 2, 3)

    r, client = router(['{"scope": 7}', '{"scope": "simple"}'], max_retries=2, retry_on=("provider_failure",))
    p = r.classify(QUESTION)
    assert (p.status, p.calls) == ("invalid_output", 1)


def test_budget_exhaustion_stops_all_calls_and_keeps_every_record():
    probe, _ = router([])
    worst = probe.worst_case_usd(probe.prompt_for(QUESTION))

    r, client = router(['{"scope": "simple"}'], cap=worst / 2)
    p = r.classify(QUESTION)
    assert (p.status, p.calls, p.scope, client.prompts) == ("budget_exhausted", 0, None, [])

    budget = RunBudget(worst + call_cost(100, 5) / 2)  # room for one call's worst case, not a second one
    zero, client = router(['{"scope": "simple"}'] * 5, budget=budget)
    results = zero.classify_many([QUESTION, QUESTION + " (2)", QUESTION + " (3)"])
    assert [x.status for x in results] == ["ok", "budget_exhausted", "budget_exhausted"]
    assert len(client.prompts) == 1 and budget.exhausted
    # The cap is shared by the run: another router with the same budget makes no call even for a short prompt.
    other, other_client = router(['{"scope": "simple"}'], budget=budget)
    assert other.classify("Short?").status == "budget_exhausted" and other_client.prompts == []
    with pytest.raises(LLMRouterError):
        other.predict("Short?")

    r, client = router(['{"scope": "bad"}', '{"scope": "simple"}'], cap=worst + call_cost(50, 0))
    p = r.classify(QUESTION)
    assert (p.status, p.calls, p.scope) == ("budget_exhausted", 1, None)
    assert "before a retry" in p.error and p.first_attempt_status == "invalid_output"


def test_cap_is_per_run_and_ledger_is_audit_only(tmp_path):
    ledger = tmp_path / "ledger.jsonl"
    ledger.write_text(json.dumps({"plan": "dev", "cost_usd": 1000.0}) + "\n", encoding="utf-8")
    client = ScriptedClient(['{"scope": "simple"}'])
    r = LLMRouter(client, LLMRouterConfig(), budget=RunBudget(5.0), ledger=ledger,
                  ledger_context={"plan": "test", "run_id": "t"})
    assert r.classify(QUESTION).status == "ok"
    entries = [json.loads(line) for line in ledger.read_text(encoding="utf-8").splitlines()]
    assert entries[-1]["plan"] == "test" and entries[-1]["status"] == "ok"
    assert not any("prompt" in key or "question" in key for key in entries[-1])


def test_cache_hit_miss_and_failures_not_cached(tmp_path):
    cache = RouterCache(tmp_path)
    r, _ = router(['{"scope": "multi_source"}'], cache=cache)
    first = r.classify(QUESTION)
    assert (first.status, first.cache_status, first.calls) == ("ok", "miss", 1)

    r, client = router([RuntimeError("must not be called")], cache=cache)
    hit = r.classify(QUESTION)
    assert (hit.status, hit.scope, hit.cache_status, hit.calls, client.prompts) == ("ok", "multi_source", "hit", 0, [])
    assert hit.latency_seconds is None and hit.original_latency_seconds == pytest.approx(0.25)
    assert hit.cost_basis == "cached_original" and hit.first_attempt_status == "ok"

    failing_cache = RouterCache(tmp_path / "failures")
    r, _ = router(['{"scope": "nope"}', wrapped(ReadTimeoutError())], cache=failing_cache, max_retries=1)
    assert r.classify(QUESTION).status == "provider_failure"
    assert not (tmp_path / "failures").exists()

    zero = LLMRouterConfig(mode="zero_shot")
    template = prompt_template("zero_shot")
    prompt = lr.render_prompt(template, QUESTION)
    key = RouterCache.key(zero, template, prompt)
    assert key != RouterCache.key(LLMRouterConfig(mode="zero_shot", model_name="other"), template, prompt)
    assert key != RouterCache.key(LLMRouterConfig(mode="zero_shot", max_output_tokens=65), template, prompt)
    few_template = prompt_template("few_shot", few_shot_examples(BENCHMARK))
    assert key != RouterCache.key(LLMRouterConfig(mode="few_shot"), few_template,
                                  lr.render_prompt(few_template, QUESTION))
    assert key != RouterCache.key(zero, template, lr.render_prompt(template, QUESTION + "?"))

    only = LLMRouter(None, zero, cache=RouterCache(tmp_path / "empty"), cache_only=True)
    assert only.classify(QUESTION).status == "cache_miss"


# ------------------------------------------------------------------------------------------ metrics

def record(qid, true, predicted, status="ok", first=None, calls=1, cache="miss"):
    return {"question_id": qid, "true_scope": true, "predicted_scope": predicted, "status": status,
            "first_attempt_status": first or (status if calls else None), "attempt_statuses": status if calls else "",
            "calls": calls, "input_tokens": 100 * calls, "output_tokens": 5 * calls, "usage_complete": True,
            "latency_seconds": 1.0 if calls and cache != "hit" else None,
            "original_latency_seconds": 2.0 if cache == "hit" else None,
            "estimated_cost_usd": 0.01 * calls, "cache_status": cache, "fewshot_example": False}


def test_metrics_count_failures_as_incorrect_and_keep_them_in_the_denominator():
    true = ["simple", "simple", "multi_source", "multi_source", "corpus_wide", "corpus_wide"]
    predicted = ["simple", "multi_source", "multi_source", None, "corpus_wide", None]
    m = ev.scope_metrics(true, predicted)
    assert (m["n"], m["correct"], m["incorrect"], m["accuracy"]) == (6, 3, 3, 0.5)
    assert m["per_class"]["simple"] == pytest.approx({"precision": 1.0, "recall": 0.5, "f1": 2 / 3, "support": 2})
    assert m["per_class"]["multi_source"] == pytest.approx({"precision": 0.5, "recall": 0.5, "f1": 0.5, "support": 2})
    assert m["per_class"]["corpus_wide"] == pytest.approx({"precision": 1.0, "recall": 0.5, "f1": 2 / 3, "support": 2})
    assert m["macro_f1"] == pytest.approx((2 / 3 + 0.5 + 2 / 3) / 3)
    assert m["confusion"]["multi_source"] == {"simple": 0, "multi_source": 1, "corpus_wide": 0, "no_prediction": 1}
    assert m["confusion"]["corpus_wide"]["no_prediction"] == 1

    recs = [record("a", "simple", "simple"), record("b", "simple", "multi_source"),
            record("c", "multi_source", "multi_source", first="invalid_output", calls=2),
            record("d", "multi_source", None, "invalid_output"),
            record("e", "corpus_wide", "corpus_wide", calls=0, cache="hit"),
            record("f", "corpus_wide", None, "budget_exhausted", calls=0)]
    report = ev.score_rows(recs)
    assert report["primary"]["accuracy"] == 0.5 and report["coverage"] == pytest.approx(4 / 6)
    assert report["status_counts"] == {"ok": 4, "invalid_output": 1, "provider_failure": 0, "budget_exhausted": 1}
    assert (report["primary"]["invalid_output"], report["primary"]["budget_exhausted"]) == (1, 1)
    assert report["valid_only"]["n"] == 4 and report["valid_only"]["accuracy"] == 0.75
    rates = report["failure_rates"]
    assert rates["attempted"] == 5 and rates["first_attempt"]["invalid_output"] == 2
    assert rates["final"]["invalid_output"] == 1 and rates["recovered_by_retry"] == 1
    usage = report["usage"]
    assert usage["live"]["classifications"] == 4 and usage["live"]["calls"] == 5
    assert usage["live"]["latency_mean_seconds"] == 1.0 and usage["cache_hit_original_call"]["latency_mean_seconds"] == 2.0
    assert usage["no_call"] == 1
    assert ev._p95([float(i) for i in range(1, 21)]) == 19.0


def test_zero_vs_few_disagreements():
    zero = [record("a", "simple", "simple"), record("b", "corpus_wide", "multi_source")]
    few = [record("a", "simple", "simple"), record("b", "corpus_wide", None, "invalid_output")]
    result = ev.zero_vs_few(zero, few)
    assert (result["agree"], result["disagree"]) == (1, 1)
    assert result["disagreements"][0] == {"question_id": "b", "true_scope": "corpus_wide",
                                          "zero_shot": "multi_source", "few_shot": "invalid_output"}


# ------------------------------------------------------------------------------------------ leakage

def _norm(text):
    return " ".join(re.findall(r"[a-z0-9&'.-]+", text.lower()))


def _grams(text, n=6):
    words = _norm(text).split()
    return {tuple(words[i:i + n]) for i in range(len(words) - n + 1)}


def _test_questions():
    heldout = ev.load_dataset("benchmark_heldout")
    routing = ev.load_dataset("routing_test")
    return heldout, routing


def _templates():
    return [prompt_template("zero_shot"), prompt_template("few_shot", few_shot_examples(BENCHMARK))]


def test_no_few_shot_example_comes_from_a_test_set():
    heldout, routing = _test_questions()
    assert (len(heldout), len(routing)) == (21, 112)
    examples = few_shot_examples(BENCHMARK)
    test_ids = {i["question_id"] for i in heldout + routing}
    test_questions = {_norm(i["question"]) for i in heldout + routing}
    heldout_templates = {r["template_id"] for r in rows(BENCHMARK) if r["eval_split"] == "heldout"}
    for example in examples:
        assert example.question_id not in test_ids
        assert _norm(example.question) not in test_questions
        assert example.template_id not in heldout_templates


def test_no_test_question_or_overlapping_wording_in_any_prompt():
    heldout, routing = _test_questions()
    for template in _templates():
        text = _norm(template)
        for item in heldout + routing:
            assert _norm(item["question"]) not in text, item["question_id"]
        overlap = {(item["question_id"], " ".join(g)) for item in heldout + routing
                   for g in _grams(item["question"]) & _grams(template)}
        assert overlap == set()  # do not weaken: report any overlap for review instead
        assert not re.search(r"\b(q\d{3}|r\d{4})\b", template)  # no question IDs in prompts


def _quoted_doc_examples(path):
    text = path.read_text(encoding="utf-8")
    text = text.split("## Prompted LLM router (Issue #36)")[0]  # the #36 section reproduces the prompts themselves
    quotes = re.findall(r'"([^"\n]+)"', text) + re.findall(r"“([^”\n]+)”", text)
    return [q for q in quotes if len(q.split()) >= 3]


def test_no_quoted_example_from_routing_or_evaluation_docs_in_any_prompt():
    docs = [ROOT / "Code/docs/routing.md", ROOT / "Code/docs/evaluation.md"]
    quotes = [q for path in docs for q in _quoted_doc_examples(path)]
    assert len(quotes) > 5  # the scan actually finds the documented examples
    for template in _templates():
        text = _norm(template)
        for quote in quotes:
            assert _norm(quote) not in text, quote


def test_predict_dataset_gives_the_router_question_strings_only():
    seen = []

    class Spy:
        config = LLMRouterConfig()

        def classify(self, *args, **kwargs):
            seen.append((args, kwargs))
            return lr.ScopePrediction(question=args[0], mode="zero_shot", model_name="m", prompt_version="zs-v1",
                                      prompt_sha256="x", status="ok", scope="simple")

    items = [{"question_id": "q1", "question": "Q one?", "true_scope": "corpus_wide"}]
    out = ev.predict_dataset(Spy(), items, "dev", "fp", set())
    assert seen == [(("Q one?",), {})]
    assert out[0]["true_scope"] == "corpus_wide" and out[0]["predicted_scope"] == "simple"


# ------------------------------------------------------------------- freeze, run and rescore (CLI)

def test_mock_cannot_touch_paid_cache_results_or_shared_ledger(tmp_path):
    script = load_script()
    assert script.main(["run", "--provider", "mock"]) == 2
    assert script.main(["freeze", "--provider", "mock"]) == 2
    assert script.main(["run", "--provider", "mock", "--out-dir", str(tmp_path),
                        "--cache-dir", str(script.DEFAULT_CACHE)]) == 2
    assert script.main(["run", "--provider", "mock", "--out-dir", str(tmp_path),
                        "--ledger", str(script.DEFAULT_LEDGER)]) == 2


def test_test_run_refuses_without_matching_freeze(tmp_path, monkeypatch, capsys):
    script = load_script()
    out = str(tmp_path)
    assert script.main(["run", "--provider", "mock", "--out-dir", out]) == 2
    assert "freeze.json not found" in capsys.readouterr().err
    assert script.main(["freeze", "--provider", "mock", "--out-dir", out]) == 0
    frozen = json.loads((tmp_path / "freeze.json").read_text(encoding="utf-8"))
    assert frozen["few_shot_example_ids"] == EXPECTED_EXAMPLES
    assert set(frozen["template_sha256"]) == {"zero_shot", "few_shot"}
    prompts = json.loads((tmp_path / "prompts.json").read_text(encoding="utf-8"))
    assert lr.sha256_text(prompts["modes"]["zero_shot"]["template"]) == frozen["template_sha256"]["zero_shot"]

    assert script.main(["run", "--provider", "mock", "--out-dir", out, "--max-retries", "1"]) == 2
    assert "settings" in capsys.readouterr().err
    monkeypatch.setattr(lr, "PROMPT_HEADER", lr.PROMPT_HEADER + " Be careful.")
    assert script.main(["run", "--provider", "mock", "--out-dir", out]) == 2
    assert "prompt_header_sha256" in capsys.readouterr().err
    assert not list(tmp_path.glob("predictions_*.csv"))


def test_estimate_prints_per_run_budget(tmp_path, capsys):
    script = load_script()
    (tmp_path / "ledger.jsonl").write_text(json.dumps({"plan": "dev", "cost_usd": 0.25}) + "\n", encoding="utf-8")
    assert script.main(["estimate", "--provider", "mock", "--out-dir", str(tmp_path), "--cost-cap-usd", "5"]) == 0
    out = capsys.readouterr().out
    assert "266 predictions" in out and "per-run cap $5.00" in out
    assert "after the worst case" in out and "dev $0.2500" in out and "does not limit a run" in out


def test_mock_run_writes_266_records_and_rescore_reproduces_metrics(tmp_path, capsys):
    script = load_script()
    out = str(tmp_path)
    assert script.main(["freeze", "--provider", "mock", "--out-dir", out]) == 0
    assert script.main(["run", "--provider", "mock", "--out-dir", out, "--quiet"]) == 0
    total = 0
    for dataset, mode in ev.PLANS["test"]:
        recs = ev.read_predictions(ev.predictions_path(tmp_path, dataset, mode))
        total += len(recs)
        assert {r["status"] for r in recs} <= set(lr.STATUSES)
        assert all((r["status"] == "ok") == bool(r["predicted_scope"]) for r in recs)
        assert ev.confusion_path(tmp_path, dataset, mode).is_file()
    assert total == 266
    metrics = json.loads((tmp_path / "metrics.json").read_text(encoding="utf-8"))
    assert metrics["test_data"] is True and metrics["planned_predictions"] == 266
    assert set(metrics["datasets"]) == {"benchmark_heldout", "routing_test"}  # reported separately, never pooled
    comparison = rows(tmp_path / "comparison_routing.csv")
    assert all(r["training_data"] for r in comparison)
    assert "MOCK" in comparison[-1]["classifier"]

    # Rescore reproduces the run's metrics exactly, without any model call.
    assert script.main(["rescore", "--out-dir", out]) == 0
    again = json.loads((tmp_path / "metrics.json").read_text(encoding="utf-8"))
    assert again["datasets"] == metrics["datasets"] and again["cross_model"] == metrics["cross_model"]
    assert script.main(["rescore", "--provider", "mock", "--out-dir", out, "--from", "cache"]) == 0

    # A rerun would replace live latency with cache hits, so it needs --overwrite.
    assert script.main(["run", "--provider", "mock", "--out-dir", out, "--quiet"]) == 2
    # Re-freezing after test predictions exist needs a reason.
    assert script.main(["freeze", "--provider", "mock", "--out-dir", out, "--max-retries", "1"]) == 2

    path = ev.predictions_path(tmp_path, "routing_test", "few_shot")
    lines = path.read_text(encoding="utf-8").splitlines()
    path.write_text("\n".join(lines[:-1]) + "\n", encoding="utf-8")
    assert script.main(["rescore", "--out-dir", out]) == 2
    assert "missing" in capsys.readouterr().err


# ------------------------------------------------------------------------- baselines and comparisons

def test_comparison_rows_label_training_data_and_report_every_seed():
    for dataset in ev.TEST_DATASETS:
        items = ev.load_dataset(dataset)
        baselines = ev.baseline_results(dataset, items)
        keys = [b["key"] for b in baselines]
        for prefix in ("distilbert_routing287", "distilbert_combined331"):
            assert [k for k in keys if k.startswith(prefix)] == [f"{prefix}_seed42", f"{prefix}_seed43",
                                                                 f"{prefix}_seed44", f"{prefix}_mean"]
        for kind in ("logreg", "naive_bayes"):
            assert {f"{kind}_dev44", f"{kind}_routing287", f"{kind}_combined331"} <= set(keys)
        assert all(b["training_data"] and b["n_eval"] == len(items) for b in baselines)
        claude = [ev.claude_comparison_row(m, len(items), None, test_data=False, model="") for m in lr.MODES]
        table = ev.comparison_rows(baselines, claude)
        assert all(row["training_data"] for row in table)
        assert {claude[0]["accuracy"], claude[1]["macro_f1"]} == {"pending live run"}
    committed = json.loads(ev.ROUTING_FULL.read_text(encoding="utf-8"))["models"]["logreg"]
    heldout = {b["key"]: b for b in ev.baseline_results("benchmark_heldout", ev.load_dataset("benchmark_heldout"))}
    assert heldout["logreg_dev44"]["accuracy"] == committed["accuracy"] == pytest.approx(18 / 21)
    assert heldout["logreg_dev44"]["per_question"] is not None
    incomplete = ev.comparison_rows([{"key": "x", "classifier": "X", "training_data": "t"}], [])
    assert incomplete[0]["macro_f1"] == "unavailable" and incomplete[0]["accuracy_std"] == "n/a"


def test_cross_model_uses_only_complete_committed_lists_or_load_router():
    items = ev.load_dataset("routing_test")
    block = json.loads(ev.ROUTING_TRANSFORMER.read_text(encoding="utf-8"))["distilbert"]["seeds"]["43"]["routing_test"]
    predicted, why = ev.per_question_from_misrouted(block, items)
    assert predicted is not None and why.startswith("rebuilt")
    assert sum(predicted[i["question_id"]] != i["true_scope"] for i in items) == len(block["misrouted"])

    assert ev.per_question_from_misrouted(dict(block, misrouted=block["misrouted"][:-1]), items)[0] is None
    assert ev.per_question_from_misrouted({k: v for k, v in block.items() if k != "misrouted"}, items)[0] is None
    heldout = ev.load_dataset("benchmark_heldout")
    assert ev.per_question_from_misrouted(block, heldout)[0] is None
    wrong = dict(block, confusion_matrix=[[0, 0, 0]] * 3)
    assert ev.per_question_from_misrouted(wrong, items)[0] is None

    entries = [{"key": "known", "per_question": {i["question_id"]: i["true_scope"] for i in heldout},
                "per_question_source": "rebuilt"},
               {"key": "missing", "per_question": None, "per_question_source": "unavailable: no list"}]
    recs = [record(i["question_id"], i["true_scope"], None, "provider_failure") for i in heldout]
    summary, per_question = ev.cross_model("benchmark_heldout", heldout, {"zero_shot": recs}, entries)
    assert summary["zero_shot"]["missing"] == "unavailable: no list"
    assert summary["zero_shot"]["known"]["claude_worse"] == 21 and summary["zero_shot"]["known"]["claude_fixes"] == 0
    assert per_question[0]["missing"] == "unavailable" and per_question[0]["claude_few_shot"] == "pending live run"


def test_docs_show_the_exact_prompts_and_examples():
    doc = (ROOT / "Code/docs/routing.md").read_text(encoding="utf-8")
    examples = few_shot_examples(BENCHMARK)
    assert prompt_template("zero_shot") in doc
    assert prompt_template("few_shot", examples)[len(lr.PROMPT_HEADER) + 2:] in doc
    assert lr.FEW_SHOT_PROCEDURE in doc
    section = doc.split("## Prompted LLM router (Issue #36)")[1]
    assert "20261207T012850" in section  # the live run that produced the reported results


def test_existing_routing_interfaces_are_unchanged():
    from evidenceroute.routing.integration import DEFAULT_MAPPING, RouterConfig

    assert DEFAULT_MAPPING == {"simple": "rag", "multi_source": "agentic", "corpus_wide": "rlm"}
    assert RouterConfig().confidence_threshold is None
