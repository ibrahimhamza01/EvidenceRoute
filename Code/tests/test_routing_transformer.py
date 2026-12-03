"""Tests for the transformer router (Issue #23) and its routing dataset.

Model tests build a tiny random DistilBERT and tokenizer in a temp folder, so they run
offline in seconds and never download weights. They skip only if torch or transformers
is not installed. Dataset tests need neither.
"""

import csv
import importlib.util
import math
import os
import re
import subprocess
import sys
from collections import Counter
from pathlib import Path

import pytest

from evidenceroute.schemas import RouterResult

ROOT = Path(__file__).resolve().parents[2]
ROUTING = ROOT / "data/routing/questions.csv"
BENCHMARK = ROOT / "data/benchmark/questions.csv"
LABELS = ["simple", "multi_source", "corpus_wide"]
QUESTIONS = ["What was Apple's revenue in fiscal 2023?",
             "Compare Intel and AMD on export risks.",
             "Which companies mention climate risks?"]


def rows(path):
    with path.open(encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def normalize(text):
    """Lowercase, drop punctuation, collapse spaces."""
    return " ".join(re.sub(r"[^\w\s]", " ", text.lower()).split())


# Routing dataset ------------------------------------------------------------------

def test_routing_dataset_counts_scopes_and_template_split():
    data = rows(ROUTING)
    assert Counter(r["scope"] for r in data) == {"simple": 126, "multi_source": 147, "corpus_wide": 126}
    assert {r["split"] for r in data} == {"train", "eval"}
    splits_per_template = {}
    for r in data:
        splits_per_template.setdefault(r["template_id"], set()).add(r["split"])
    assert all(len(s) == 1 for s in splits_per_template.values()), "a template appears in both splits"


def test_no_routing_question_matches_a_benchmark_question_after_normalization():
    benchmark = {normalize(r["question"]) for r in rows(BENCHMARK)}
    routing = [normalize(r["question"]) for r in rows(ROUTING)]
    assert not benchmark.intersection(routing)
    assert len(set(routing)) == len(routing), "duplicate routing questions after normalization"


def test_heldout_questions_are_absent_from_every_training_set():
    benchmark = rows(BENCHMARK)
    heldout = [r for r in benchmark if r["eval_split"] == "heldout"]
    dev = [r for r in benchmark if r["eval_split"] == "dev"]
    routing_train = [r for r in rows(ROUTING) if r["split"] == "train"]
    assert len(heldout) == 21
    for name, train in (("routing train (main run)", routing_train),
                        ("routing train + dev (follow-up)", routing_train + dev)):
        assert not {r["question_id"] for r in heldout} & {r["question_id"] for r in train}, name
        assert not ({normalize(r["question"]) for r in heldout}
                    & {normalize(r["question"]) for r in train}), name


# Tiny offline model -----------------------------------------------------------------

@pytest.fixture(scope="module")
def tiny_model_dir(tmp_path_factory):
    pytest.importorskip("torch")
    transformers = pytest.importorskip("transformers")
    path = tmp_path_factory.mktemp("tiny_distilbert")
    words = sorted({w for q in QUESTIONS for w in normalize(q).split()} | {"which", "and", "?", ".", "'"})
    vocab = ["[PAD]", "[UNK]", "[CLS]", "[SEP]", "[MASK]"] + words
    from tokenizers import Tokenizer, models, normalizers, pre_tokenizers, processors
    tok = Tokenizer(models.WordPiece({w: i for i, w in enumerate(vocab)}, unk_token="[UNK]"))
    tok.normalizer = normalizers.BertNormalizer(lowercase=True)
    tok.pre_tokenizer = pre_tokenizers.BertPreTokenizer()
    tok.post_processor = processors.TemplateProcessing(
        single="[CLS] $A [SEP]", special_tokens=[("[CLS]", 2), ("[SEP]", 3)])
    tokenizer = transformers.PreTrainedTokenizerFast(
        tokenizer_object=tok, unk_token="[UNK]", pad_token="[PAD]", cls_token="[CLS]",
        sep_token="[SEP]", mask_token="[MASK]")
    # Fail here, not later, if the vocabulary was not applied.
    assert "[UNK]" not in tokenizer.tokenize(QUESTIONS[1]), tokenizer.tokenize(QUESTIONS[1])
    tokenizer.save_pretrained(path)
    config = transformers.DistilBertConfig(vocab_size=len(vocab), dim=32, n_layers=1, n_heads=2,
                                           hidden_dim=64, max_position_embeddings=64, num_labels=3)
    transformers.set_seed(0)
    transformers.DistilBertForSequenceClassification(config).save_pretrained(path)
    return path


@pytest.fixture
def router(tiny_model_dir):
    from evidenceroute.routing.transformer import TransformerConfig, TransformerRouter
    config = TransformerConfig(epochs=2, batch_size=2, max_length=16)
    return TransformerRouter(config, device="cpu", model_path=tiny_model_dir)


def test_predictions_follow_the_router_result_contract(router):
    results = router.predict_many(QUESTIONS)
    assert len(results) == len(QUESTIONS)
    for r in results:
        assert isinstance(r, RouterResult)
        assert r.scope in LABELS and 0 <= r.confidence <= 1
    assert router.predict(QUESTIONS[0]) == results[0]


def test_fit_with_selection_set_keeps_a_logged_epoch(router):
    router.fit(QUESTIONS, LABELS, QUESTIONS, LABELS)
    assert [h["epoch"] for h in router.history] == [1, 2]
    assert router.best_epoch in (1, 2)


def test_fit_without_selection_set_trains_fixed_epochs(router):
    router.fit(QUESTIONS, LABELS)
    assert router.best_epoch == 2 and router.history == []


def test_save_and_load_round_trip(router, tmp_path):
    from evidenceroute.routing.transformer import TransformerRouter
    router.fit(QUESTIONS, LABELS, QUESTIONS, LABELS)
    router.save(tmp_path / "saved")
    loaded = TransformerRouter.load(tmp_path / "saved", device="cpu")
    assert loaded.best_epoch == router.best_epoch and loaded.history == router.history
    assert loaded.predict_many(QUESTIONS) == router.predict_many(QUESTIONS)


def test_routing_package_imports_without_loading_torch():
    code = ("import sys, evidenceroute.routing, evidenceroute.routing.transformer; "
            "print('torch' in sys.modules)")
    env = {**os.environ, "PYTHONPATH": str(ROOT / "Code/src")}
    out = subprocess.run([sys.executable, "-c", code], env=env, capture_output=True, text=True, check=True)
    assert out.stdout.strip() == "False"


def test_integrated_gradients_word_scores(router):
    pytest.importorskip("captum")
    spec = importlib.util.spec_from_file_location("explain_router", ROOT / "Code/scripts/explain_router.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    scores, delta = module.explain(router, QUESTIONS[1], target=1)
    words = [w for w, _ in scores]
    assert "[CLS]" not in words and "[SEP]" not in words and "intel" in words
    assert math.isclose(sum(abs(s) for _, s in scores), 1.0, rel_tol=1e-6)
    assert math.isfinite(delta)
