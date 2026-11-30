"""Shared lexical and hybrid retrieval for one RLM execution.

The hybrid path reuses ``build_hybrid_retriever``: the canonical chunk corpus,
``SentenceTransformerEmbedder``, Qdrant cosine search, BM25, and reciprocal rank
fusion. It does not train a second embedding model or open a second vector store.
Hashing embeddings are an offline fixture adapter. They do not measure semantic quality.
"""

from __future__ import annotations

import re
from collections import OrderedDict, defaultdict
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from time import perf_counter
from typing import Literal

import numpy as np
from pydantic import BaseModel, ConfigDict, Field

from evidenceroute.retrieval.filters import ChunkFilter
from evidenceroute.retrieval.rerank import (
    DEFAULT_CANDIDATE_K, DEFAULT_RERANKER, CrossEncoderScorer, score_passages,
)
from evidenceroute.schemas import Chunk


class RetrievalConfigurationError(RuntimeError):
    """Hybrid retrieval was requested but cannot run. Lexical search is not a substitute."""


class RetrievalOperationLimit(RuntimeError):
    """The execution's retrieval operation ceiling was reached."""


class RetrievalDeadline(RuntimeError):
    """The execution's retrieval deadline was reached."""


def check_retrieval_deadline(expired: Callable[[], bool] | None) -> None:
    if expired is not None and expired():
        raise RetrievalDeadline("The retrieval deadline was reached.")


class RetrievalConfiguration(BaseModel):
    """One shared retriever configuration for a research execution."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    mode: Literal["lexical", "hybrid"] = "lexical"
    embedding_model: str = "BAAI/bge-small-en-v1.5"
    index_path: str | None = None
    embedder: Literal["sentence-transformer", "hashing"] = "sentence-transformer"
    rerank: bool = False
    candidate_k: int = Field(default=DEFAULT_CANDIDATE_K, ge=1, le=200)
    reranker_model: str = Field(default=DEFAULT_RERANKER, min_length=1)
    reranker_revision: str | None = None
    reranker_device: str | None = None
    max_operations: int = Field(default=512, ge=1)
    device: str | None = None

    def resolved_index_path(self, processed_dir: Path) -> Path:
        if self.index_path:
            return Path(self.index_path)
        processed = Path(processed_dir)
        return processed.parent.parent / "indexes" / processed.name


@dataclass(frozen=True)
class RetrievalIdentity:
    """Identity and preparation times of the loaded retrieval stack."""

    mode: Literal["lexical", "hybrid"]
    embedding_model: str | None
    index_path: str | None
    index_identity: str | None
    index_reused: bool | None
    reranking_mode: Literal["none", "cross-encoder"]
    candidate_k: int
    initialization_seconds: float
    reranker_model_id: str | None = None
    reranker_initialization_seconds: float = 0.0


@dataclass(frozen=True)
class RetrievedHit:
    chunk: Chunk
    score: float
    ranks: tuple[tuple[str, int], ...] = ()
    rerank_score: float | None = None

    def rank_map(self) -> dict[str, int]:
        return dict(self.ranks)


class ScoringTelemetry(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid", allow_inf_nan=False)

    pairs_scored: int = Field(default=0, ge=0)
    cache_hits: int = Field(default=0, ge=0)
    batches: int = Field(default=0, ge=0)
    seconds: float = Field(default=0, ge=0)

    def since(self, before: ScoringTelemetry) -> ScoringTelemetry:
        return ScoringTelemetry(
            pairs_scored=self.pairs_scored - before.pairs_scored,
            cache_hits=self.cache_hits - before.cache_hits,
            batches=self.batches - before.batches,
            seconds=self.seconds - before.seconds,
        )


class CachedCrossEncoder:
    """Score unique query/text pairs once per model and execution."""

    def __init__(self, scorer: CrossEncoderScorer, *, batch_size: int = 8):
        self._scorer = scorer
        self._batch_size = batch_size
        self.model_id = scorer.model_id
        self._scores: dict[tuple[str, str, str], float] = {}
        self.telemetry = ScoringTelemetry()

    def score(self, query: str, passages: Sequence[str], *, expired: Callable[[], bool] | None = None) -> np.ndarray:
        keys = [(self.model_id, query, passage) for passage in passages]
        missing = list(dict.fromkeys(key for key in keys if key not in self._scores))
        self.telemetry = self.telemetry.model_copy(update={
            "cache_hits": self.telemetry.cache_hits + len(keys) - len(missing),
        })
        for offset in range(0, len(missing), self._batch_size):
            check_retrieval_deadline(expired)
            batch = missing[offset:offset + self._batch_size]
            started = perf_counter()
            scores = score_passages(self._scorer.score, query, [key[2] for key in batch])
            self._scores.update((key, float(score)) for key, score in zip(batch, scores))
            self.telemetry = self.telemetry.model_copy(update={
                "pairs_scored": self.telemetry.pairs_scored + len(batch),
                "batches": self.telemetry.batches + 1,
                "seconds": self.telemetry.seconds + perf_counter() - started,
            })
        check_retrieval_deadline(expired)
        return np.asarray([self._scores[key] for key in keys], dtype=np.float32)


@dataclass
class RetrievalLogEntry:
    query: str
    mode: str
    cached: bool
    latency_seconds: float
    filters: dict
    candidate_ids: tuple[str, ...]
    delivered_ids: tuple[str, ...] = ()
    ranks: dict[str, dict[str, int]] = field(default_factory=dict)
    first_stage_seconds: float = 0.0
    rerank_scores: dict[str, float] = field(default_factory=dict)
    reranking: ScoringTelemetry | None = None

    def as_dict(self) -> dict:
        return {
            "query": self.query,
            "mode": self.mode,
            "cached": self.cached,
            "latency_seconds": round(self.latency_seconds, 6),
            "filters": self.filters,
            "candidate_ids": list(self.candidate_ids),
            "delivered_ids": list(self.delivered_ids),
            "ranks": self.ranks,
            "first_stage_seconds": round(self.first_stage_seconds, 6),
            "rerank_scores": self.rerank_scores,
            "reranking": self.reranking.model_dump() if self.reranking is not None else None,
        }


class CachingEmbedder:
    """Reuse one query vector for every source filter in an execution."""

    def __init__(self, embedder):
        self._embedder = embedder
        self.query_calls = 0
        self.query_hits = 0
        self._queries: dict[str, object] = {}

    @property
    def model_id(self) -> str:
        return self._embedder.model_id

    @property
    def dimension(self) -> int:
        return self._embedder.dimension

    def embed_documents(self, texts):
        return self._embedder.embed_documents(texts)

    def embed_query(self, text: str):
        cached = self._queries.get(text)
        if cached is not None:
            self.query_hits += 1
            return cached
        self.query_calls += 1
        vector = self._embedder.embed_query(text)
        self._queries[text] = vector
        return vector


def configuration_from_environment() -> RetrievalConfiguration | None:
    """Read runner-supplied settings. An unset mode leaves the lexical default in place."""
    import os

    mode = os.environ.get("EVIDENCEROUTE_RETRIEVAL_MODE")
    rerank = os.environ.get("EVIDENCEROUTE_RERANK") or "0"
    if rerank not in {"0", "1"}:
        raise RetrievalConfigurationError("EVIDENCEROUTE_RERANK must be 0 or 1.")
    if rerank == "1" and mode != "hybrid":
        raise RetrievalConfigurationError("Cross-encoder reranking requires EVIDENCEROUTE_RETRIEVAL_MODE=hybrid.")
    if not mode:
        return None
    raw = {
        "mode": mode,
        "embedding_model": os.environ.get("EVIDENCEROUTE_EMBEDDING_MODEL") or "BAAI/bge-small-en-v1.5",
        "index_path": os.environ.get("EVIDENCEROUTE_INDEX_PATH") or None,
        "embedder": os.environ.get("EVIDENCEROUTE_EMBEDDER") or "sentence-transformer",
        "rerank": rerank == "1",
    }
    for field_name, env_name in (
        ("candidate_k", "EVIDENCEROUTE_CANDIDATE_K"),
        ("reranker_model", "EVIDENCEROUTE_RERANKER_MODEL"),
        ("reranker_revision", "EVIDENCEROUTE_RERANKER_REVISION"),
        ("reranker_device", "EVIDENCEROUTE_RERANKER_DEVICE"),
    ):
        if value := os.environ.get(env_name):
            raw[field_name] = value
    device = os.environ.get("EVIDENCEROUTE_EMBEDDING_DEVICE")
    if device:
        raw["device"] = device
    try:
        return RetrievalConfiguration.model_validate(raw)
    except ValueError as exc:
        raise RetrievalConfigurationError(
            "Hybrid retrieval configuration is invalid and was not replaced with lexical search: "
            f"{exc}"
        ) from exc


def filters_for_pairs(
    filters: ChunkFilter | None, allowed: frozenset[tuple[str, str]] | None,
) -> list[ChunkFilter] | None:
    """Restrict each document to its own authorized sections.

    ``None`` means the caller filter is already the search scope. A list searches
    one document at a time. Sections authorized for one filing are not applied to another.
    """
    if allowed is None:
        return None
    by_document: dict[str, set[str]] = defaultdict(set)
    for document_id, section_id in allowed:
        if filters is not None and filters.document_ids is not None and document_id not in filters.document_ids:
            continue
        if filters is not None and filters.section_ids is not None and section_id.lower() not in filters.section_ids:
            continue
        by_document[document_id].add(section_id.lower())
    return [
        ChunkFilter(
            tickers=None if filters is None else filters.tickers,
            fiscal_years=None if filters is None else filters.fiscal_years,
            document_ids=(document_id,),
            section_ids=tuple(sorted(sections)),
        )
        for document_id, sections in sorted(by_document.items())
    ]


def document_filters(filters: ChunkFilter | None, document_ids: tuple[str, ...]) -> list[ChunkFilter]:
    """One filter per filing, preserving the caller's other constraints."""
    if len(document_ids) <= 1:
        return [filters or ChunkFilter()]
    return [
        ChunkFilter(
            tickers=None if filters is None else filters.tickers,
            fiscal_years=None if filters is None else filters.fiscal_years,
            document_ids=(document_id,),
            section_ids=None if filters is None else filters.section_ids,
        )
        for document_id in document_ids
    ]


def retrieved_order(hit: RetrievedHit) -> tuple:
    if hit.rerank_score is not None:
        return (0, -hit.rerank_score, dict(hit.ranks)["fused"], hit.chunk.chunk_id)
    return (1, -hit.score, min((rank for _, rank in hit.ranks), default=10**9), hit.chunk.chunk_id)


def fair_order(hits: list[RetrievedHit]) -> list[RetrievedHit]:
    """Interleave filings so one company or fiscal year cannot fill the page.

    Filings are visited in descending order of their best hit. Accession order
    does not decide which filing appears first.
    """
    by_document: dict[str, list[RetrievedHit]] = defaultdict(list)
    for hit in hits:
        by_document[hit.chunk.document_id].append(hit)

    def _rank(hit: RetrievedHit) -> tuple:
        return retrieved_order(hit)

    for group in by_document.values():
        group.sort(key=_rank)
    documents = sorted(
        by_document,
        key=lambda document_id: (*_rank(by_document[document_id][0]), document_id),
    )
    ordered: list[RetrievedHit] = []
    seen: set[str] = set()
    depth = 0
    while True:
        progressed = False
        for document_id in documents:
            group = by_document[document_id]
            if depth >= len(group):
                continue
            hit = group[depth]
            progressed = True
            if hit.chunk.chunk_id not in seen:
                ordered.append(hit)
                seen.add(hit.chunk.chunk_id)
        if not progressed:
            return ordered
        depth += 1


def index_matches(chunks, embedder, index_path: Path) -> bool:
    """Open the persisted index only long enough to validate corpus and embedding identity."""
    from qdrant_client import QdrantClient

    from evidenceroute.retrieval.dense import DenseRetriever

    if not index_path.exists():
        return False
    client = QdrantClient(path=str(index_path))
    try:
        return DenseRetriever(chunks, embedder, client=client).is_current()
    except Exception:
        return False
    finally:
        client.close()


def build_shared_hybrid(chunks, config: RetrievalConfiguration, processed_dir: Path):
    """Build or reuse one hybrid retriever. Failures stay failures."""
    from evidenceroute.retrieval.dense import HashingEmbedder, SentenceTransformerEmbedder
    from evidenceroute.retrieval.factory import build_hybrid_retriever
    from evidenceroute.retrieval.hybrid import HybridConfig

    if config.embedder == "hashing":
        embedder = HashingEmbedder()
    else:
        embedder = SentenceTransformerEmbedder(
            config.embedding_model, device=config.device,
        )
    cached = CachingEmbedder(embedder)
    index_path = config.resolved_index_path(processed_dir)
    reused = index_matches(chunks, cached, index_path)
    retriever = build_hybrid_retriever(
        chunks, cached, index_path=index_path,
        hybrid_config=HybridConfig(candidate_k=config.candidate_k),
    )
    dense = retriever.retrievers["dense"]
    manifest = dense.manifest()
    identity = "|".join((
        manifest.embedding_model, manifest.corpus_fingerprint, str(manifest.chunk_count), manifest.distance,
    ))
    return retriever, RetrievalIdentity(
        mode="hybrid", embedding_model=manifest.embedding_model, index_path=str(index_path),
        index_identity=identity, index_reused=reused, reranking_mode="none",
        candidate_k=config.candidate_k, initialization_seconds=0.0,
    )


def requirement_query(requirement) -> str:
    """Natural-language statement of one information requirement."""
    lead = {
        "description": "Describe",
        "value": "What amount was reported for",
        "change": "How did this change:",
        "difference": "What is the difference in",
        "explanation": "Why did this change:",
        "relationship": "What relationship involves",
    }[requirement.kind]
    sentence = f"{lead} {requirement.subject}".strip()
    if requirement.related:
        sentence += f" and {requirement.related}"
    if requirement.periods:
        sentence += " during " + " and ".join(requirement.periods)
    return sentence


def retrieval_queries(plan, spec, extra_terms: tuple[str, ...] = ()) -> tuple[str, ...]:
    """Preserve each information need even when it shares every token with another query."""
    from evidenceroute.research.rlm.environment import MAX_QUERY_CHARS

    def normalize(query: str) -> str:
        return " ".join(query.split())[:MAX_QUERY_CHARS]

    queries = [*(requirement_query(item) for item in plan.intent.information_requirements), plan.intent.question]
    if spec is not None:
        queries.extend((spec.topic, "; ".join(spec.phrases)))
    elif extra_terms:
        queries.append("; ".join(extra_terms))
    return tuple(dict.fromkeys(normalize(query) for query in queries if query.strip()))


def passage_embedder(corpus):
    """The execution embedder, if hybrid retrieval has already been prepared.

    Sentence scoring uses this object. It does not open a second model or rebuild the index.
    """
    retriever = getattr(corpus, "_prepared_retriever", None)
    dense = getattr(retriever, "retrievers", {}).get("dense") if retriever is not None else None
    embedder = getattr(dense, "embedder", None)
    return embedder or getattr(corpus, "_passage_embedder", None)


def best_ranks(current: tuple[tuple[str, int], ...], new: tuple[tuple[str, int], ...]) -> tuple[tuple[str, int], ...]:
    """Keep the strongest rank recorded for each retriever across queries."""
    best = dict(current)
    for name, rank in new:
        if name not in best or rank < best[name]:
            best[name] = rank
    return tuple(sorted(best.items()))


def fusion_score(ranks: tuple[tuple[str, int], ...] | dict[str, int]) -> float:
    """Reciprocal-rank fusion with the same k as hybrid retrieval. Lower ranks score higher."""
    mapping = dict(ranks)
    return sum(1.0 / (60 + rank) for name, rank in mapping.items() if name in {"dense", "bm25", "fused"} and rank)


def candidate_order(hit) -> tuple:
    """Cross-encoder relevance first, then RRF rank within its search scope."""
    score = hit.rerank_score
    if score is not None:
        return (0, -score, dict(hit.ranks).get("fused", 10**9), hit.chunk_id)
    return (1, -fusion_score(hit.ranks), 0, hit.chunk_id)


def bound_section_candidates(lexical: list, semantic: list, *, limit: int, strong) -> list:
    """Reserve direct lexical evidence and rank the other candidates inside the section budget.

    ``lexical`` is already ordered best-first. ``semantic`` may arrive in query execution order.
    A semantic row cannot occupy every slot while a strong lexical match is waiting.
    """
    if limit < 1:
        return []
    all_hits = (*lexical, *semantic)
    ranked = sorted(all_hits, key=candidate_order)
    chosen = {}
    def identity(match):
        return match.dependency_id or match.requirement_index

    for ident in dict.fromkeys(identity(match) for hit in all_hits for match in hit.queries
                               if identity(match) is not None):
        best = min(
            (hit for hit in all_hits if any(identity(match) == ident for match in hit.queries)),
            key=lambda hit: (min((match.passage_rank is None, match.passage_rank or match.rank, match.method != "semantic")
                                 for match in hit.queries if identity(match) == ident),
                             candidate_order(hit)),
        )
        chosen.setdefault(best.chunk_id, best)
    if any(hit.rerank_score is not None for hit in all_hits) or chosen:
        direct = next((hit for hit in lexical if strong(hit)), None)
        if chosen:
            if direct:
                chosen.setdefault(direct.chunk_id, direct)
            for hit in ranked:
                chosen.setdefault(hit.chunk_id, hit)
            return list(chosen.values())[:limit]
        result = ranked[:limit]
        if direct is not None and direct not in result:
            result[-1] = direct
        return result
    lexical_ids = {hit.chunk_id for hit in lexical}
    semantic = [hit for hit in semantic if hit.chunk_id not in lexical_ids]
    semantic.sort(key=lambda hit: (-fusion_score(hit.ranks), hit.chunk_id))
    strong_hits = [hit for hit in lexical if strong(hit)]
    weak_hits = [hit for hit in lexical if hit not in strong_hits]
    reserve = min(len(strong_hits), limit)
    if any(hit.ranks for hit in semantic) and limit >= 2 and reserve == limit:
        reserve = limit - 1
    chosen = list(strong_hits[:reserve])
    room = limit - len(chosen)
    if room <= 0:
        return chosen
    rest = semantic + weak_hits
    rest.sort(key=lambda hit: (
        hit in semantic and bool(hit.ranks),
        fusion_score(hit.ranks),
        hit in weak_hits,
        -weak_hits.index(hit) if hit in weak_hits else 0,
    ), reverse=True)
    seen = {hit.chunk_id for hit in chosen}
    for hit in rest:
        if hit.chunk_id in seen:
            continue
        chosen.append(hit)
        seen.add(hit.chunk_id)
        if len(chosen) == limit:
            break
    return chosen


_SENTENCE_CACHE: OrderedDict[tuple[int, str], tuple[float, ...]] = OrderedDict()
_SENTENCE_CACHE_MAX = 256
_ANTECEDENT = re.compile(
    r"^(?:which|that|this|these|those|it|the (?:decrease|increase|change|decline|growth))\b",
    re.I,
)
_BARE_AMOUNT = re.compile(
    r"(?:\$|USD|US\$)\s*\d[\d,]*(?:\.\d+)?\s*[.!]?\s*$|\d[\d,]*(?:\.\d+)?\s*[.!]?\s*$"
)
_UNIT_WORD = re.compile(r"^(?:percent|percentage|million|billion|thousand|trillion)\b", re.I)


def _vector(value) -> list[float]:
    if hasattr(value, "tolist"):
        value = value.tolist()
    return [float(item) for item in value]


def _cosine(left, right) -> float:
    left, right = _vector(left), _vector(right)
    return float(sum(a * b for a, b in zip(left, right)))


def _cached_sentence_vectors(embedder, sentences: list[str]) -> list[tuple[float, ...]] | None:
    key_id = id(embedder)
    vectors: list[tuple[float, ...] | None] = []
    missing: list[str] = []
    missing_at: list[int] = []
    for index, sentence in enumerate(sentences):
        cached = _SENTENCE_CACHE.get((key_id, sentence))
        if cached is None:
            missing.append(sentence)
            missing_at.append(index)
            vectors.append(None)
        else:
            _SENTENCE_CACHE.move_to_end((key_id, sentence))
            vectors.append(cached)
    if missing:
        try:
            embedded = embedder.embed_documents(missing)
        except Exception:
            return None
        if hasattr(embedded, "tolist"):
            embedded = embedded.tolist()
        if len(embedded) != len(missing):
            return None
        for index, sentence, row in zip(missing_at, missing, embedded):
            stored = tuple(_vector(row))
            _SENTENCE_CACHE[(key_id, sentence)] = stored
            vectors[index] = stored
        while len(_SENTENCE_CACHE) > _SENTENCE_CACHE_MAX:
            _SENTENCE_CACHE.popitem(last=False)
    return [row for row in vectors if row is not None] if all(row is not None for row in vectors) else None


def _semantic_order(text: str, spans: dict, query: str, embedder) -> list[tuple[float, str]] | None:
    if embedder is None or not query.strip() or not hasattr(embedder, "embed_query"):
        return None
    sentences = []
    keys = []
    for span, (start, end) in spans.items():
        sentence = text[start:end].strip()
        if sentence:
            keys.append(span)
            sentences.append(sentence)
    if not sentences:
        return None
    try:
        query_vector = embedder.embed_query(query)
    except Exception:
        return None
    rows = _cached_sentence_vectors(embedder, sentences)
    if not rows:
        return None
    return sorted(((_cosine(query_vector, row), span) for row, span in zip(rows, keys)), reverse=True)


def _with_local_context(text: str, spans: dict, ordered: list[str], chosen: list[str]) -> list[str]:
    """Keep the exact selected span and a neighbor that carries its antecedent or unit."""
    extra = []
    for span in chosen:
        index = ordered.index(span)
        start, end = spans[span]
        sentence = text[start:end].lstrip()
        if index and start - spans[ordered[index - 1]][1] <= 8 and _ANTECEDENT.match(sentence):
            extra.append(ordered[index - 1])
        if index + 1 < len(ordered) and spans[ordered[index + 1]][0] - end <= 8:
            nxt = ordered[index + 1]
            following = text[slice(*spans[nxt])].lstrip()
            if _BARE_AMOUNT.search(sentence) and _UNIT_WORD.match(following):
                extra.append(nxt)
    return list(dict.fromkeys((*extra, *chosen)))


def evidence_window(corpus, chunk: Chunk, *, query: str,
                    expired: Callable[[], bool] | None = None,
                    seen: set[str] | None = None,
                    matches_requirement: Callable[[str], bool] | None = None) -> tuple[str, ...]:
    return bounded_evidence_window(
        chunk.text, query=query, embedder=passage_embedder(corpus),
        scorer=getattr(corpus, "passage_scorer", None), expired=expired, seen=seen,
        matches_requirement=matches_requirement,
    )


def _rank_windows(text: str, spans: dict, centers: list[str],
                  score: Callable[[str, Sequence[str]], np.ndarray], query: str,
                  matches_requirement: Callable[[str], bool] | None) -> tuple[str, ...]:
    ordered = list(spans)
    positions = {span: index for index, span in enumerate(ordered)}
    windows: list[tuple[str, ...]] = []
    for center in centers[:8]:
        index = positions[center]
        start, end = spans[center]
        window = [center]
        for neighbor in (index - 1, index + 1):
            if 0 <= neighbor < len(ordered):
                span = ordered[neighbor]
                left, right = spans[span]
                if max(left - end, start - right) <= 8 and max(end, right) - min(start, left) <= 700:
                    window.append(span)
                    start, end = min(start, left), max(end, right)
        windows.append(tuple(sorted(window, key=positions.__getitem__)))
    options = {window: text[spans[window[0]][0]:spans[window[-1]][1]] for window in windows}
    if matches_requirement is not None:
        direct = {window: excerpt for window, excerpt in options.items() if matches_requirement(excerpt)}
        options = direct or options
    if len(options) < 2:
        return next(iter(options), ())
    scores = score_passages(score, query, list(options.values()))
    return list(options)[int(np.argmax(scores))]


def bounded_evidence_window(
    text: str, *, query: str = "", preferred: tuple[str, ...] = (), embedder=None,
    scorer: CachedCrossEncoder | None = None, expired: Callable[[], bool] | None = None,
    seen: set[str] | None = None,
    matches_requirement: Callable[[str], bool] | None = None,
) -> tuple[str, ...]:
    """A short canonical window. Exact spans are returned unchanged.

    The cross-encoder ranks up to eight adjacent windows. Without it, use token overlap
    or sentence vectors from the execution embedder. Relevance is a retrieval signal.
    """
    from evidenceroute.research.rlm.spans import passage_spans
    from evidenceroute.retrieval.tokenization import tokenize

    spans = passage_spans(text)
    if not spans:
        return ()
    ordered = list(spans)
    if preferred:
        chosen = [span for span in preferred if span in spans]
        extra: list[str] = []
        for span in chosen:
            index = ordered.index(span)
            start, end = spans[span]
            if index and start - spans[ordered[index - 1]][1] <= 8:
                extra.append(ordered[index - 1])
            if index + 1 < len(ordered) and spans[ordered[index + 1]][0] - end <= 8:
                extra.append(ordered[index + 1])
        chosen = list(dict.fromkeys((*chosen, *extra)))
    else:
        terms = set(tokenize(query, remove_stopwords=False))
        lexical = []
        for span, (start, end) in spans.items():
            overlap = len(terms.intersection(tokenize(text[start:end], remove_stopwords=False))) if terms else 0
            lexical.append((overlap, -start, span))
        lexical.sort(reverse=True)
        if scorer is not None and query.strip():
            check_retrieval_deadline(expired)
            semantic = _semantic_order(text, spans, query, embedder)
            lexical_centers = [span for _, _, span in lexical if span not in (seen or ())]
            semantic_centers = [span for _, span in semantic or () if span not in (seen or ())]
            centers = (list(dict.fromkeys((*lexical_centers[:3], *semantic_centers[:5], *lexical_centers)))
                       if semantic_centers else lexical_centers[:4])
            if len(spans) > 1 and centers:
                window = _rank_windows(text, spans, centers,
                                       lambda q, passages: scorer.score(q, passages, expired=expired), query,
                                       matches_requirement)
                check_retrieval_deadline(expired)
                return window
        semantic = _semantic_order(text, spans, query, embedder) if not (lexical and lexical[0][0] > 0) else None
        positive = [span for score, span in semantic or () if score > 0 and score >= semantic[0][0] * 0.72]
        if positive:
            chosen = _with_local_context(text, spans, ordered, positive)
        elif lexical and lexical[0][0] > 0:
            chosen = _with_local_context(
                text, spans, ordered, [span for overlap, _, span in lexical if overlap > 0],
            )
        else:
            chosen = ordered
    selected: list[str] = []
    chars = 0
    for span in chosen:
        length = spans[span][1] - spans[span][0]
        if selected and chars + length > 700:
            break
        selected.append(span)
        chars += length
        if len(selected) >= 3:
            break
    return tuple(selected)
