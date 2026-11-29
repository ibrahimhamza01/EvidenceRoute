"""Shared lexical and hybrid retrieval for one RLM execution.

The hybrid path reuses ``build_hybrid_retriever``: the canonical chunk corpus,
``SentenceTransformerEmbedder``, Qdrant cosine search, BM25, and reciprocal rank
fusion. It does not train a second embedding model or open a second vector store.
Hashing embeddings are an offline fixture adapter. They do not measure semantic quality.
"""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass, field
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

from evidenceroute.retrieval.filters import ChunkFilter
from evidenceroute.schemas import Chunk


class RetrievalConfigurationError(RuntimeError):
    """Hybrid retrieval was requested but cannot run. Lexical search is not a substitute."""


class RetrievalOperationLimit(RuntimeError):
    """The execution's retrieval operation ceiling was reached."""


class RetrievalConfiguration(BaseModel):
    """One shared retriever configuration for a research execution."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    mode: Literal["lexical", "hybrid"] = "lexical"
    embedding_model: str = "BAAI/bge-small-en-v1.5"
    index_path: str | None = None
    embedder: Literal["sentence-transformer", "hashing"] = "sentence-transformer"
    rerank: bool = False
    candidate_k: int = Field(default=50, ge=1, le=200)
    max_operations: int = Field(default=512, ge=1)
    device: str | None = None

    def resolved_index_path(self, processed_dir: Path) -> Path:
        if self.index_path:
            return Path(self.index_path)
        processed = Path(processed_dir)
        return processed.parent.parent / "indexes" / processed.name


@dataclass(frozen=True)
class RetrievalIdentity:
    """What was actually prepared. Reranking stays ``none`` on this branch."""

    mode: Literal["lexical", "hybrid"]
    embedding_model: str | None
    index_path: str | None
    index_identity: str | None
    index_reused: bool | None
    reranking_mode: Literal["none"]
    candidate_k: int
    initialization_seconds: float


@dataclass(frozen=True)
class RetrievedHit:
    chunk: Chunk
    score: float
    ranks: tuple[tuple[str, int], ...] = ()

    def rank_map(self) -> dict[str, int]:
        return dict(self.ranks)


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
    if not mode:
        return None
    raw = {
        "mode": mode,
        "embedding_model": os.environ.get("EVIDENCEROUTE_EMBEDDING_MODEL") or "BAAI/bge-small-en-v1.5",
        "index_path": os.environ.get("EVIDENCEROUTE_INDEX_PATH") or None,
        "embedder": os.environ.get("EVIDENCEROUTE_EMBEDDER") or "sentence-transformer",
        "rerank": os.environ.get("EVIDENCEROUTE_RERANK") == "1",
    }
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


def fair_order(hits: list[RetrievedHit]) -> list[RetrievedHit]:
    """Interleave filings so one company or fiscal year cannot fill the page.

    Filings are visited in descending order of their best hit. Accession order
    does not decide which filing appears first.
    """
    by_document: dict[str, list[RetrievedHit]] = defaultdict(list)
    for hit in hits:
        by_document[hit.chunk.document_id].append(hit)

    def _rank(hit: RetrievedHit) -> tuple:
        return (-hit.score, min((rank for _, rank in hit.ranks), default=10**9), hit.chunk.chunk_id)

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
    """Bounded natural-language queries. Phrases stay phrases rather than keyword bags."""
    from evidenceroute.research.rlm.environment import MAX_QUERY_CHARS

    queries: list[str] = []
    question = " ".join(plan.intent.question.split())
    if question:
        queries.append(question[:MAX_QUERY_CHARS])
    if spec is not None:
        topic = " ".join(spec.topic.split())
        if topic and topic != question:
            queries.append(topic[:MAX_QUERY_CHARS])
        phrases = [phrase.strip() for phrase in spec.phrases if phrase.strip()]
        if phrases:
            queries.append("; ".join(phrases)[:MAX_QUERY_CHARS])
    elif extra_terms:
        queries.append("; ".join(term.strip() for term in extra_terms if term.strip())[:MAX_QUERY_CHARS])
    for requirement in plan.intent.information_requirements[:3]:
        queries.append(requirement_query(requirement)[:MAX_QUERY_CHARS])
    return tuple(dict.fromkeys(query for query in queries if query.strip()))


def bounded_evidence_window(text: str, *, query: str = "", preferred: tuple[str, ...] = ()) -> tuple[str, ...]:
    """A short canonical window for assessment when a hit has no exact phrase span.

    Token overlap only orders sentences. It does not establish that a sentence supports a claim.
    With no overlap, the window is the leading text of the same chunk.
    """
    from evidenceroute.research.rlm.spans import passage_spans
    from evidenceroute.retrieval.tokenization import tokenize

    spans = passage_spans(text)
    if not spans:
        return ()
    ordered = list(spans)
    chosen: list[str]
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
        scored = []
        for span, (start, end) in spans.items():
            overlap = len(terms.intersection(tokenize(text[start:end], remove_stopwords=False))) if terms else 0
            scored.append((overlap, -start, span))
        scored.sort(reverse=True)
        if scored and scored[0][0] > 0:
            chosen = [span for overlap, _, span in scored if overlap > 0]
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
