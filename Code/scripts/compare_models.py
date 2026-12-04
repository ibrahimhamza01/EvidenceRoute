"""Compare candidate embedding models and cross-encoder rerankers against gold evidence.

Two stages, both scored with the same questions, filters and metrics as
``evaluate_retrieval.py`` (Recall@K, MRR@10, full coverage@10):

* ``rerankers``: the first stage is fixed (BM25 + bge-small dense + RRF, top 50) and
  only the reranker changes, so differences come from the reranker alone.
* ``embedders``: each embedding model gets its own Qdrant index, then dense, hybrid and
  hybrid + the default reranker (bge-reranker-base) are scored, so differences come
  from the embedding model alone.

Every candidate is compared with the current default (bge-small / bge-reranker-base)
question by question, with a paired bootstrap 95% interval for the mean difference.
With about 60 questions, small differences are not reliable; read the interval.

A model that cannot be loaded (no network, gated repository, missing dependency) is
recorded with its error and skipped; the run continues.

Example (from the repository root, inside the project virtualenv):

    PYTHONPATH=Code/src python Code/scripts/compare_models.py \\
        --benchmark data/benchmark/questions.csv --gold data/benchmark/gold_evidence.csv

Notes:
* jina-reranker-v3 and llama-nemotron-rerank-1b-v2 run custom model code from their
  Hugging Face repositories (``trust_remote_code=True``).
* EmbeddingGemma is gated: accept Google's license on its model page and run
  ``hf auth login`` first, or it is skipped.
* All models are capped at 512 tokens (the current default), so the comparison is
  about the model, not the context window.
"""
from __future__ import annotations

import argparse
import gc
import hashlib
import json
import platform
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Callable, Sequence

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import evaluate_retrieval as ev  # noqa: E402  (shared question loading and scoring)

from evidenceroute.retrieval import (  # noqa: E402
    BM25Retriever,
    HybridRetriever,
    RerankConfig,
    RerankingRetriever,
    load_chunks,
)
from evidenceroute.retrieval.dense import BGE_QUERY_PREFIX, DenseRetriever  # noqa: E402
from evidenceroute.retrieval.rerank import SentenceTransformerCrossEncoder  # noqa: E402

MAX_LENGTH = 512
BASELINE_EMBEDDER = "bge-small"
BASELINE_RERANKER = "bge-reranker-base"
QWEN_TASK = ("Given a question about SEC Form 10-K annual reports, retrieve passages "
             "from the filings that answer the question")

EMBEDDERS: dict[str, dict] = {
    "bge-small": {"model": "BAAI/bge-small-en-v1.5", "query_prefix": BGE_QUERY_PREFIX,
                  "document_prefix": ""},
    "qwen3-embedding-0.6b": {"model": "Qwen/Qwen3-Embedding-0.6B",
                             "query_prefix": f"Instruct: {QWEN_TASK}\nQuery:",
                             "document_prefix": "",
                             "tokenizer_kwargs": {"padding_side": "left"}},
    "finmodernbert-embed-large": {"model": "BatuhanECB/FinModernBERT-embed-large-v1",
                                  "query_prefix": "query: ", "document_prefix": "passage: "},
    "embeddinggemma-300m": {"model": "google/embeddinggemma-300m",
                            "query_prefix": "task: search result | query: ",
                            "document_prefix": "title: none | text: "},
}

RERANKERS: dict[str, dict] = {
    "bge-reranker-base": {"kind": "cross_encoder", "model": "BAAI/bge-reranker-base"},
    "gte-reranker-modernbert-base": {"kind": "cross_encoder",
                                     "model": "Alibaba-NLP/gte-reranker-modernbert-base"},
    "jina-reranker-v3": {"kind": "jina", "model": "jinaai/jina-reranker-v3"},
    "nemotron-rerank-1b-v2": {"kind": "nemotron", "model": "nvidia/llama-nemotron-rerank-1b-v2"},
}


# --------------------------------------------------------------------------- models


def pick_device(requested: str | None) -> str:
    if requested:
        return requested
    import torch

    if torch.backends.mps.is_available():
        return "mps"
    return "cuda" if torch.cuda.is_available() else "cpu"


def free_memory() -> None:
    gc.collect()
    try:
        import torch

        if torch.backends.mps.is_available():
            torch.mps.empty_cache()
        elif torch.cuda.is_available():
            torch.cuda.empty_cache()
    except Exception:
        pass


class PromptedEmbedder:
    """SentenceTransformer embedder with explicit query/document prefixes and a 512 cap.

    ``model_id`` uses the same format as ``SentenceTransformerEmbedder`` so the
    bge-small baseline reuses the existing index.
    """

    def __init__(self, model_name: str, *, query_prefix: str = "", document_prefix: str = "",
                 device: str | None = None, batch_size: int = 32,
                 tokenizer_kwargs: dict | None = None):
        from sentence_transformers import SentenceTransformer

        self.model_name = model_name
        self.query_prefix = query_prefix
        self.document_prefix = document_prefix
        self.batch_size = batch_size
        kwargs = {"tokenizer_kwargs": tokenizer_kwargs} if tokenizer_kwargs else {}
        self._model = SentenceTransformer(model_name, device=device, **kwargs)
        self._model.max_seq_length = min(self._model.max_seq_length or MAX_LENGTH, MAX_LENGTH)
        get_dim = getattr(self._model, "get_embedding_dimension", None) or \
            self._model.get_sentence_embedding_dimension
        self._dimension = int(get_dim())

    @property
    def model_id(self) -> str:
        parts = [f"sentence-transformers:{self.model_name}"]
        if self.query_prefix or self.document_prefix:
            prefixes = f"{self.query_prefix}|{self.document_prefix}".encode("utf-8")
            parts.append(f"#prefix={hashlib.sha256(prefixes).hexdigest()[:12]}")
        return "".join(parts)

    @property
    def dimension(self) -> int:
        return self._dimension

    def _encode(self, texts: Sequence[str]) -> np.ndarray:
        return np.asarray(self._model.encode(list(texts), batch_size=self.batch_size,
                                             normalize_embeddings=True, convert_to_numpy=True,
                                             show_progress_bar=False), dtype=np.float32)

    def embed_documents(self, texts: Sequence[str]) -> np.ndarray:
        return self._encode([self.document_prefix + t for t in texts])

    def embed_query(self, text: str) -> np.ndarray:
        return self._encode([self.query_prefix + text])[0]


class JinaV3Scorer:
    """jina-reranker-v3 is listwise: it scores all candidates of a query in one pass."""

    def __init__(self, model_name: str, device: str):
        from transformers import AutoModel

        self.model_name = model_name
        self._model = AutoModel.from_pretrained(model_name, dtype="auto", trust_remote_code=True)
        self._model.to(device)
        self._model.eval()

    @property
    def model_id(self) -> str:
        return f"jina:{self.model_name}"

    def score(self, query: str, passages: Sequence[str]) -> np.ndarray:
        if not passages:
            return np.zeros(0, dtype=np.float32)
        ranked = self._model.rerank(query, list(passages))
        scores = np.full(len(passages), np.nan, dtype=np.float32)
        for item in ranked:
            scores[int(item["index"])] = float(item["relevance_score"])
        if np.isnan(scores).any():
            raise RuntimeError("jina-reranker-v3 did not return a score for every passage")
        return scores


class NemotronScorer:
    """llama-nemotron-rerank-1b-v2 with the prompt template from its model card."""

    def __init__(self, model_name: str, device: str, batch_size: int = 16):
        import torch
        from transformers import AutoModelForSequenceClassification, AutoTokenizer

        self.model_name = model_name
        self.device = device
        self.batch_size = batch_size
        self._torch = torch
        self._tok = AutoTokenizer.from_pretrained(model_name, trust_remote_code=True,
                                                  padding_side="left")
        if self._tok.pad_token is None:
            self._tok.pad_token = self._tok.eos_token
        self._model = AutoModelForSequenceClassification.from_pretrained(
            model_name, trust_remote_code=True, dtype=torch.float32)
        if getattr(self._model.config, "pad_token_id", None) is None:
            self._model.config.pad_token_id = self._tok.pad_token_id
        self._model.to(device)
        self._model.eval()

    @property
    def model_id(self) -> str:
        return f"nemotron:{self.model_name}#max_length={MAX_LENGTH}"

    def score(self, query: str, passages: Sequence[str]) -> np.ndarray:
        if not passages:
            return np.zeros(0, dtype=np.float32)
        texts = [f"question:{query} \n \n passage:{p}" for p in passages]
        out = []
        with self._torch.inference_mode():
            for start in range(0, len(texts), self.batch_size):
                batch = self._tok(texts[start:start + self.batch_size], padding=True,
                                  truncation=True, max_length=MAX_LENGTH, return_tensors="pt")
                batch = {k: v.to(self.device) for k, v in batch.items()}
                logits = self._model(**batch).logits.view(-1).float().cpu().numpy()
                out.append(logits)
        return np.concatenate(out).astype(np.float32)


def load_reranker(name: str, device: str):
    spec = RERANKERS[name]
    if spec["kind"] == "cross_encoder":
        return SentenceTransformerCrossEncoder(spec["model"], device=device, max_length=MAX_LENGTH)
    if spec["kind"] == "jina":
        return JinaV3Scorer(spec["model"], device)
    return NemotronScorer(spec["model"], device)


def load_embedder(name: str, device: str) -> PromptedEmbedder:
    spec = EMBEDDERS[name]
    return PromptedEmbedder(spec["model"], query_prefix=spec["query_prefix"],
                            document_prefix=spec["document_prefix"], device=device,
                            tokenizer_kwargs=spec.get("tokenizer_kwargs"))


# --------------------------------------------------------------------------- scoring


def run_mode(retriever, questions: list[dict], ks: list[int], depth: int) -> dict:
    """Score one retriever under both filter conditions, with per-query latency."""
    out = {}
    for condition in ("none", "metadata"):
        rows, latencies = [], []
        for q in questions:
            filters = ev.metadata_filter(q) if condition == "metadata" else None
            started = time.perf_counter()
            ranked = [r.chunk.chunk_id for r in retriever.search(q["question"], depth, filters)]
            latencies.append(time.perf_counter() - started)
            rows.append({"question_id": q["question_id"], **ev.score(q["gold_groups"], ranked, ks)})
        by_scope = {s: ev.aggregate([r for r, q in zip(rows, questions) if q["scope"] == s])
                    for s in ev.SCOPES}
        out[condition] = {"overall": ev.aggregate(rows), "by_scope": by_scope,
                          "latency_ms": {"mean": round(1000 * float(np.mean(latencies)), 1),
                                         "p50": round(1000 * float(np.percentile(latencies, 50)), 1),
                                         "p95": round(1000 * float(np.percentile(latencies, 95)), 1)},
                          "questions": rows}
    return out


def paired_bootstrap(base: list[dict], other: list[dict], metric: str,
                     n_boot: int = 5000, seed: int = 0) -> dict:
    diffs = np.array([o[metric] - b[metric] for b, o in zip(base, other)], dtype=float)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(diffs), size=(n_boot, len(diffs)))
    means = diffs[idx].mean(axis=1)
    lo, hi = np.percentile(means, [2.5, 97.5])
    return {"metric": metric, "mean_delta": round(float(diffs.mean()), 4),
            "ci95": [round(float(lo), 4), round(float(hi), 4)],
            "wins": int((diffs > 1e-12).sum()), "ties": int((np.abs(diffs) <= 1e-12).sum()),
            "losses": int((diffs < -1e-12).sum())}


def compare_to(base_mode: dict, mode: dict) -> dict:
    out = {}
    for condition in ("none", "metadata"):
        b, o = base_mode[condition]["questions"], mode[condition]["questions"]
        out[condition] = [paired_bootstrap(b, o, f"mrr@{ev.MRR_K}"),
                          paired_bootstrap(b, o, f"recall@{ev.MRR_K}")]
    return out


def timed(fn: Callable):
    started = time.perf_counter()
    value = fn()
    return value, round(time.perf_counter() - started, 1)


# --------------------------------------------------------------------------- report


def markdown(report: dict) -> str:
    k = ev.MRR_K
    lines = [f"# Model comparison ({report['created_at_utc']})", "",
             f"Questions scored: {report['questions_scored']} {report['scope_counts']}. "
             f"Device: {report['device']}. Rerank candidates: {report['rerank_candidates']}. "
             f"Max length: {MAX_LENGTH} tokens.", ""]
    for stage, title in (("rerankers", "Rerankers (first stage fixed: hybrid with bge-small)"),
                         ("embedders", "Embedding models")):
        entries = report["stages"].get(stage, {})
        if not entries:
            continue
        lines += [f"## {title}", ""]
        for condition in ("none", "metadata"):
            lines += [f"### Filter: {condition}", "",
                      f"| candidate | mode | R@1 | R@5 | R@{k} | MRR@{k} | MRR delta vs default [95% CI] "
                      f"| R@{k} delta [95% CI] | mean ms/query | load s | index s |",
                      "|---|---|---|---|---|---|---|---|---|---|---|"]
            for name, entry in entries.items():
                if "error" in entry:
                    lines.append(f"| {name} | failed: {entry['error'][:120]} |||||||||")
                    continue
                for mode, res in entry["modes"].items():
                    o = res[condition]["overall"]
                    cmp = entry.get("vs_default", {}).get(mode, {}).get(condition)
                    if cmp:
                        mrr_d = f"{cmp[0]['mean_delta']:+.3f} [{cmp[0]['ci95'][0]:+.3f}, {cmp[0]['ci95'][1]:+.3f}]"
                        rec_d = f"{cmp[1]['mean_delta']:+.3f} [{cmp[1]['ci95'][0]:+.3f}, {cmp[1]['ci95'][1]:+.3f}]"
                    else:
                        mrr_d = rec_d = "default"
                    lines.append(
                        f"| {name} | {mode} | {o['recall@1']:.3f} | {o['recall@5']:.3f} | "
                        f"{o[f'recall@{k}']:.3f} | {o[f'mrr@{k}']:.3f} | {mrr_d} | {rec_d} | "
                        f"{res[condition]['latency_ms']['mean']:.0f} | {entry.get('load_seconds', '')} | "
                        f"{entry.get('index_seconds', '')} |")
            lines.append("")
        lines += [f"By scope, filter none (R@{k} / MRR@{k}):", ""]
        for name, entry in entries.items():
            for mode, res in entry.get("modes", {}).items():
                parts = [f"{s} {res['none']['by_scope'][s][f'recall@{k}']:.3f}/"
                         f"{res['none']['by_scope'][s][f'mrr@{k}']:.3f}"
                         for s in ev.SCOPES if res["none"]["by_scope"][s]["n"]]
                lines.append(f"- {name} {mode}: " + ", ".join(parts))
        lines.append("")
    return "\n".join(lines)


def strip_questions(stages: dict) -> dict:
    """Copy of the stages without per-question rows, for the compact summary."""
    out = {}
    for stage, entries in stages.items():
        out[stage] = {}
        for name, entry in entries.items():
            e = {k: v for k, v in entry.items() if k != "modes"}
            if "modes" in entry:
                e["modes"] = {m: {c: {k: v for k, v in r.items() if k != "questions"}
                                  for c, r in res.items()} for m, res in entry["modes"].items()}
            out[stage][name] = e
    return out


# --------------------------------------------------------------------------- main


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--benchmark", type=Path, required=True)
    parser.add_argument("--gold", type=Path, required=True)
    parser.add_argument("--split", choices=["all", "dev", "heldout"], default="all")
    parser.add_argument("--chunks", type=Path, default=ev.DEFAULT_CHUNKS)
    parser.add_argument("--index-dir", type=Path, default=ev.DEFAULT_INDEX_DIR)
    parser.add_argument("--stages", nargs="+", choices=["rerankers", "embedders"],
                        default=["rerankers", "embedders"])
    parser.add_argument("--rerankers", nargs="+", choices=list(RERANKERS), default=list(RERANKERS))
    parser.add_argument("--embedders", nargs="+", choices=list(EMBEDDERS), default=list(EMBEDDERS))
    parser.add_argument("--rerank-candidates", type=int, default=50)
    parser.add_argument("--device", default=None, help="mps, cuda or cpu (default: best available)")
    parser.add_argument("--limit", type=int, default=None, help="score only the first N questions")
    parser.add_argument("--output", type=Path, default=None, help="JSON path (a .md is written next to it)")
    parser.add_argument("--resume", action="store_true",
                        help="reuse finished models from the checkpoint of an interrupted run")
    parser.add_argument("--_offline-test", dest="offline_test", action="store_true",
                        help=argparse.SUPPRESS)
    args = parser.parse_args(argv)

    ks = sorted({1, 5, 10, 20})
    depth = max(ks)
    device = "cpu" if args.offline_test else pick_device(args.device)

    corpus = load_chunks(args.chunks)
    questions, skipped = ev.load_questions(args.benchmark, args.gold, args.split, corpus)
    if args.limit:
        questions = questions[:args.limit]
    print(f"[compare] {len(questions)} questions, {len(corpus)} chunks, device {device}", file=sys.stderr)

    bm25 = BM25Retriever(corpus)
    make_embedder = load_embedder
    make_reranker = load_reranker
    if args.offline_test:  # plumbing test without model downloads
        from evidenceroute.retrieval.dense import HashingEmbedder

        make_embedder = lambda name, device: HashingEmbedder(64 + 32 * list(EMBEDDERS).index(name))  # noqa: E731

        class _Fake:
            def __init__(self, name):
                self.name = name

            @property
            def model_id(self):
                return f"fake:{self.name}"

            def score(self, query, passages):
                q = set(query.lower().split())
                return np.array([len(q & set(p.lower().split())) + hash(self.name) % 3 * 1e-3
                                 for p in passages], dtype=np.float32)

        make_reranker = lambda name, device: _Fake(name)  # noqa: E731

    def build_dense(name: str):
        embedder, load_s = timed(lambda: make_embedder(name, device))
        slug = embedder.model_id.replace("/", "_").replace(":", "_")[:80]
        dense = DenseRetriever(corpus, embedder, index_path=args.index_dir / slug)
        rebuilt, index_s = timed(dense.ensure_index)
        return dense, load_s, index_s, rebuilt, embedder.model_id

    def rerank_retriever(first_stage, scorer, model_name):
        return RerankingRetriever(first_stage, scorer, RerankConfig(
            candidate_k=args.rerank_candidates, model_name=model_name))

    stages: dict[str, dict] = {}
    base_dense = None

    # Each finished model is saved right away, so an interrupted run can continue with
    # --resume. The checkpoint is only reused when the run settings match.
    checkpoint_path = args.index_dir.parent.parent / "benchmarks" / "model-compare-checkpoint.json"
    if args.output:
        checkpoint_path = args.output.with_name(args.output.stem + "-checkpoint.json")
    settings = {"benchmark": str(args.benchmark), "gold": str(args.gold), "split": args.split,
                "limit": args.limit, "rerank_candidates": args.rerank_candidates,
                "max_length": MAX_LENGTH, "offline_test": args.offline_test}
    checkpoint = {"settings": settings, "stages": {}}
    if args.resume and checkpoint_path.exists():
        saved = json.loads(checkpoint_path.read_text(encoding="utf-8"))
        if saved.get("settings") == settings:
            checkpoint = saved
            done = {s: sorted(n for n, e in v.items() if "modes" in e)
                    for s, v in checkpoint["stages"].items()}
            print(f"[compare] resuming; finished: {done}", file=sys.stderr)
        else:
            print("[compare] checkpoint settings differ; starting over", file=sys.stderr)

    def finished(stage: str, name: str) -> dict | None:
        entry = checkpoint["stages"].get(stage, {}).get(name)
        return entry if entry and "modes" in entry else None

    def save(stage: str, name: str, entry: dict) -> None:
        checkpoint["stages"].setdefault(stage, {})[name] = entry
        checkpoint_path.parent.mkdir(parents=True, exist_ok=True)
        tmp = checkpoint_path.with_suffix(".tmp")
        tmp.write_text(json.dumps(checkpoint, ensure_ascii=False) + "\n", encoding="utf-8")
        tmp.replace(checkpoint_path)

    if "rerankers" in args.stages:
        base_dense, *_ = build_dense(BASELINE_EMBEDDER)
        hybrid = HybridRetriever({"bm25": bm25, "dense": base_dense})
        entries = {}
        order = [BASELINE_RERANKER] + [r for r in args.rerankers if r != BASELINE_RERANKER]
        for name in order:
            if finished("rerankers", name):
                entries[name] = finished("rerankers", name)
                print(f"[compare] reranker {name}: reused from checkpoint", file=sys.stderr)
                continue
            print(f"[compare] reranker {name}", file=sys.stderr)
            scorer = None
            try:
                scorer, load_s = timed(lambda: make_reranker(name, device))
                mode = f"rerank@{args.rerank_candidates}"
                result = run_mode(rerank_retriever(hybrid, scorer, RERANKERS[name]["model"]),
                                  questions, ks, depth)
                entries[name] = {"model": RERANKERS[name]["model"], "model_id": scorer.model_id,
                                 "load_seconds": load_s, "modes": {mode: result}}
            except Exception as exc:  # keep going; record why it failed
                entries[name] = {"model": RERANKERS[name]["model"],
                                 "error": f"{type(exc).__name__}: {exc}"}
            finally:
                scorer = None
                free_memory()
            save("rerankers", name, entries[name])
        if BASELINE_RERANKER in entries and "modes" in entries[BASELINE_RERANKER]:
            base_modes = entries[BASELINE_RERANKER]["modes"]
            for name, entry in entries.items():
                if name != BASELINE_RERANKER and "modes" in entry:
                    entry["vs_default"] = {m: compare_to(base_modes[m], entry["modes"][m])
                                           for m in entry["modes"]}
        stages["rerankers"] = entries

    if "embedders" in args.stages:
        entries = {}
        default_scorer = None
        order = [BASELINE_EMBEDDER] + [e for e in args.embedders if e != BASELINE_EMBEDDER]
        try:
            if any(not finished("embedders", n) for n in order):
                default_scorer = make_reranker(BASELINE_RERANKER, device)
        except Exception as exc:
            print(f"[compare] default reranker unavailable, skipping rerank mode: {exc}",
                  file=sys.stderr)
        for name in order:
            if finished("embedders", name):
                entries[name] = finished("embedders", name)
                print(f"[compare] embedder {name}: reused from checkpoint", file=sys.stderr)
                continue
            print(f"[compare] embedder {name}", file=sys.stderr)
            dense = None
            try:
                if name == BASELINE_EMBEDDER and base_dense is not None:
                    dense, load_s, index_s, rebuilt, model_id = base_dense, None, None, False, \
                        base_dense.embedder.model_id
                else:
                    dense, load_s, index_s, rebuilt, model_id = build_dense(name)
                hybrid = HybridRetriever({"bm25": bm25, "dense": dense})
                modes = {"dense": run_mode(dense, questions, ks, depth),
                         "hybrid": run_mode(hybrid, questions, ks, depth)}
                if default_scorer is not None:
                    modes[f"hybrid+{BASELINE_RERANKER}@{args.rerank_candidates}"] = run_mode(
                        rerank_retriever(hybrid, default_scorer, RERANKERS[BASELINE_RERANKER]["model"]),
                        questions, ks, depth)
                entries[name] = {"model": EMBEDDERS[name]["model"], "model_id": model_id,
                                 "load_seconds": load_s, "index_seconds": index_s,
                                 "index_rebuilt": rebuilt, "modes": modes}
            except Exception as exc:
                entries[name] = {"model": EMBEDDERS[name]["model"],
                                 "error": f"{type(exc).__name__}: {exc}"}
            finally:
                if dense is not None and dense is not base_dense:
                    dense.close()
                free_memory()
            save("embedders", name, entries[name])
        if BASELINE_EMBEDDER in entries and "modes" in entries[BASELINE_EMBEDDER]:
            base_modes = entries[BASELINE_EMBEDDER]["modes"]
            for name, entry in entries.items():
                if name != BASELINE_EMBEDDER and "modes" in entry:
                    entry["vs_default"] = {m: compare_to(base_modes[m], entry["modes"][m])
                                           for m in entry["modes"] if m in base_modes}
        stages["embedders"] = entries

    if base_dense is not None:
        base_dense.close()

    now = datetime.now(timezone.utc)
    versions = {}
    for module in ("torch", "transformers", "sentence_transformers", "qdrant_client"):
        try:
            versions[module] = __import__(module).__version__
        except Exception:
            versions[module] = None
    report = {
        "created_at_utc": now.isoformat(), "benchmark": str(args.benchmark), "gold": str(args.gold),
        "split": args.split, "questions_scored": len(questions), "questions_skipped": skipped,
        "scope_counts": {s: sum(q["scope"] == s for q in questions) for s in ev.SCOPES},
        "device": device, "platform": platform.platform(), "versions": versions,
        "rerank_candidates": args.rerank_candidates, "max_length": MAX_LENGTH, "ks": ks,
        "offline_test": args.offline_test, "stages": stages,
    }
    output = args.output or ev.DEFAULT_OUTPUT_DIR / f"model-compare-{now.strftime('%Y%m%dT%H%M%SZ')}.json"
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    summary = {**report, "stages": strip_questions(stages)}
    output.with_name(output.stem + "-summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    md = markdown(report)
    output.with_suffix(".md").write_text(md + "\n", encoding="utf-8")
    print(md)
    print(f"\nSaved {output} (+ -summary.json, .md)", file=sys.stderr)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
