"""Bounded, read-only access to a local SEC corpus snapshot."""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Callable, Sequence
from dataclasses import dataclass, replace
from functools import cached_property
from hashlib import sha256
from pathlib import Path
from time import perf_counter
from typing import Generic, TypeVar

from evidenceroute.ingestion.downloader import DATA_DIR, load_canonical_manifest, load_manifest
from evidenceroute.retrieval import BM25Retriever, ChunkFilter, CorpusError, load_chunks
from evidenceroute.research.rlm.retrieval_runtime import (
    CachedCrossEncoder, ScoringTelemetry, RetrievalConfiguration, RetrievalConfigurationError, RetrievalIdentity, RetrievalLogEntry,
    RetrievalOperationLimit, RetrievedHit, configuration_from_environment, document_filters,
    check_retrieval_deadline, fair_order, filters_for_pairs, retrieved_order,
)
from evidenceroute.retrieval.rerank import (
    DEFAULT_RERANKER, DEFAULT_RERANKER_REVISION, SentenceTransformerCrossEncoder, rank_candidates,
)
from evidenceroute.schemas import Chunk, Filing, RetrievalResult, Section

MAX_METADATA_ROWS = 25
MAX_CHUNK_ROWS = 10
MAX_SECTION_CHARS = 4_000
MAX_QUERY_CHARS = 1_000

T = TypeVar("T")


@dataclass(frozen=True)
class Page(Generic[T]):
    items: tuple[T, ...]
    total: int
    next_offset: int | None


@dataclass(frozen=True)
class CompanyCoverage:
    ticker: str
    company_name: str
    fiscal_years: tuple[int, ...]


@dataclass(frozen=True)
class SectionMetadata:
    document_id: str
    section_id: str
    section_name: str
    ticker: str
    fiscal_year: int
    source_url: str
    char_count: int
    chunk_count: int


@dataclass(frozen=True)
class SectionWindow:
    metadata: SectionMetadata
    text: str
    offset: int
    next_offset: int | None


def _validate_page(offset: int, limit: int, maximum: int) -> None:
    if type(offset) is not int or offset < 0:
        raise ValueError("offset must be a non-negative integer")
    if type(limit) is not int or not 1 <= limit <= maximum:
        raise ValueError(f"limit must be an integer from 1 to {maximum}")


def _page(items: Sequence[T], offset: int, limit: int) -> Page[T]:
    end = offset + limit
    return Page(tuple(items[offset:end]), len(items), end if end < len(items) else None)


class CorpusEnvironment:
    """Expose a validated local snapshot through bounded inspection methods.

    Pass explicit paths for offline fixtures or other trusted local snapshots.
    Calls use document and section IDs as lookup keys.
    """

    def __init__(
        self,
        *,
        manifest_path: Path | str | None = None,
        processed_dir: Path | str = DATA_DIR / "processed" / "full-v1",
        retrieval: RetrievalConfiguration | None = None,
        retriever=None,
    ) -> None:
        import pyarrow.parquet as pq

        filings = (
            load_canonical_manifest() if manifest_path is None
            else load_manifest(Path(manifest_path))
        )
        self._filings = {
            filing.document_id: filing
            for filing in sorted(filings, key=lambda f: (f.ticker, f.fiscal_year, f.document_id))
        }
        self._sections: dict[str, dict[str, Section]] = {
            document_id: {} for document_id in self._filings
        }
        directory = Path(processed_dir)
        self._processed_dir = directory
        self.retrieval = retrieval if retrieval is not None else (
            configuration_from_environment() or RetrievalConfiguration()
        )
        self._injected_retriever = retriever
        self._prepared_retriever = None
        self._reranker: CachedCrossEncoder | None = None
        self._score_index: dict[tuple[str, str], float] = {}
        self.retrieval_identity: RetrievalIdentity | None = None
        self.retrieval_log: list[RetrievalLogEntry] = []
        self.retrieval_operations = 0
        self.retrieval_cache_hits = 0
        self._search_cache: dict[tuple, tuple[RetrievedHit, ...]] = {}
        self._rank_index: dict[tuple[str, str], tuple[tuple[str, int], ...]] = {}
        for row in pq.read_table(directory / "sections.parquet").to_pylist():
            section = Section.model_validate(row)
            filing = self._filings.get(section.document_id)
            if filing is None or section.source_url != filing.source_url:
                raise CorpusError(f"Section provenance conflicts with manifest: {section.document_id}")
            sections = self._sections[section.document_id]
            if section.section_id in sections:
                raise CorpusError(f"Duplicate section: {section.document_id}/{section.section_id}")
            sections[section.section_id] = section

        self._chunks = load_chunks(directory / "chunks.parquet")
        self._section_chunks: dict[tuple[str, str], list[Chunk]] = defaultdict(list)
        for chunk in self._chunks:
            self._validate_chunk(chunk)
            self._section_chunks[chunk.document_id, chunk.section_id].append(chunk)

        for document_id, sections in self._sections.items():
            if not sections:
                raise CorpusError(f"Missing sections for {document_id}")
            for section_id in sections:
                chunks = self._section_chunks.get((document_id, section_id))
                if not chunks:
                    raise CorpusError(f"Missing chunks for {document_id}/{section_id}")
                chunks.sort(key=lambda chunk: (chunk.chunk_index, chunk.chunk_id))

    def _validate_chunk(self, chunk: Chunk) -> None:
        filing = self._filings.get(chunk.document_id)
        section = self._sections.get(chunk.document_id, {}).get(chunk.section_id)
        if filing is None or section is None:
            raise CorpusError(f"Chunk has no corresponding filing and section: {chunk.chunk_id}")
        if (chunk.ticker, chunk.fiscal_year, chunk.company_name, chunk.source_url) != (
            filing.ticker, filing.fiscal_year, filing.company_name, filing.source_url
        ) or chunk.section_name != section.section_name:
            raise CorpusError(f"Chunk metadata conflicts with filing or section: {chunk.chunk_id}")
        if (
            chunk.char_end > len(section.text)
            or section.text[chunk.char_start:chunk.char_end] != chunk.text
        ):
            raise CorpusError(f"Chunk text conflicts with section offsets: {chunk.chunk_id}")

    @cached_property
    def snapshot_identity(self) -> str:
        """Fingerprint loaded canonical records independently of file paths and Parquet encoding."""
        digest = sha256(b"EvidenceRoute canonical corpus v1\0")
        records = (sorted(self._filings.values(), key=lambda item: item.document_id),
                   [section for key in sorted(self._sections) for _, section in sorted(self._sections[key].items())],
                   sorted(self._chunks, key=lambda item: item.chunk_id))
        for collection in records:
            digest.update(len(collection).to_bytes(8, "big"))
            for record in collection:
                data = record.model_dump_json().encode("utf-8")
                digest.update(len(data).to_bytes(8, "big"))
                digest.update(data)
        return f"sha256:{digest.hexdigest()}"

    @cached_property
    def _searcher(self) -> BM25Retriever:
        return BM25Retriever(self._chunks)

    @property
    def retrieval_mode(self) -> str:
        return self.retrieval.mode

    def prepare_retrieval(self) -> RetrievalIdentity:
        """Construct the shared retriever once. Hybrid failure is reported and not replaced."""
        if self.retrieval_identity is not None:
            return self.retrieval_identity
        if self.retrieval.rerank and self.retrieval.mode != "hybrid":
            raise RetrievalConfigurationError(
                "Cross-encoder reranking requires hybrid retrieval."
            )
        started = perf_counter()
        try:
            if self.retrieval.mode == "lexical":
                retriever = self._injected_retriever or self._searcher
                identity = RetrievalIdentity(
                    mode="lexical", embedding_model=None, index_path=None, index_identity=None,
                    index_reused=None, reranking_mode="none", candidate_k=self.retrieval.candidate_k,
                    initialization_seconds=0.0,
                )
            elif self._injected_retriever is not None:
                retriever = self._injected_retriever
                identity = RetrievalIdentity(
                    mode="hybrid", embedding_model=self.retrieval.embedding_model, index_path=None,
                    index_identity="injected", index_reused=None, reranking_mode="none",
                    candidate_k=self.retrieval.candidate_k, initialization_seconds=0.0,
                )
            else:
                from evidenceroute.research.rlm.retrieval_runtime import build_shared_hybrid

                retriever, identity = build_shared_hybrid(self._chunks, self.retrieval, self._processed_dir)
        except RetrievalConfigurationError:
            raise
        except Exception as exc:
            raise RetrievalConfigurationError(
                "Hybrid retrieval failed and was not replaced with lexical search: "
                f"{type(exc).__name__}: {exc}"
            ) from exc
        first_stage_seconds = perf_counter() - started
        if self.retrieval.rerank:
            if not hasattr(retriever, "search_with_details"):
                raise RetrievalConfigurationError("Cross-encoder reranking requires hybrid rank details.")
            reranker_started = perf_counter()
            revision = self.retrieval.reranker_revision
            if revision is None and self.retrieval.reranker_model == DEFAULT_RERANKER:
                revision = DEFAULT_RERANKER_REVISION
            try:
                scorer = SentenceTransformerCrossEncoder(
                    self.retrieval.reranker_model, revision=revision, device=self.retrieval.reranker_device,
                )
            except Exception:
                if self._injected_retriever is None:
                    retriever.retrievers["dense"].close()
                raise
            self._reranker = CachedCrossEncoder(scorer)
            identity = replace(
                identity, reranking_mode="cross-encoder", reranker_model_id=scorer.model_id,
                reranker_initialization_seconds=perf_counter() - reranker_started,
            )
        self._prepared_retriever = retriever
        self.retrieval_identity = replace(identity, initialization_seconds=first_stage_seconds)
        return self.retrieval_identity

    def retrieval_ranks_for(self, query: str, chunk_id: str) -> tuple[tuple[str, int], ...]:
        return self._rank_index.get((query, chunk_id), ())

    def retrieval_score_for(self, query: str, chunk_id: str) -> float | None:
        return self._score_index.get((query, chunk_id))

    @property
    def reranking_telemetry(self) -> ScoringTelemetry | None:
        return self._reranker.telemetry if self._reranker is not None else None

    @property
    def passage_scorer(self) -> CachedCrossEncoder | None:
        return self._reranker

    def _source_filters(
        self, filters: ChunkFilter | None, allowed: frozenset[tuple[str, str]] | None,
    ) -> list[ChunkFilter]:
        grouped = filters_for_pairs(filters, allowed)
        if grouped is not None:
            return grouped
        if self.retrieval.mode != "hybrid":
            return [filters or ChunkFilter()]
        document_ids = self._filtered_document_ids(filters)
        return document_filters(filters, document_ids)

    def _filtered_document_ids(self, filters: ChunkFilter | None) -> tuple[str, ...]:
        if filters is not None and filters.document_ids is not None:
            return filters.document_ids
        selected = []
        for filing in self._filings.values():
            if filters is not None and filters.tickers is not None and filing.ticker.upper() not in filters.tickers:
                continue
            if filters is not None and filters.fiscal_years is not None and filing.fiscal_year not in filters.fiscal_years:
                continue
            selected.append(filing.document_id)
        return tuple(selected)

    def list_companies(self, *, offset: int = 0, limit: int = 25) -> Page[CompanyCoverage]:
        """List tickers, latest recorded company names, and available fiscal years."""
        _validate_page(offset, limit, MAX_METADATA_ROWS)
        by_ticker: dict[str, list[Filing]] = defaultdict(list)
        for filing in self._filings.values():
            by_ticker[filing.ticker].append(filing)
        companies = [
            CompanyCoverage(ticker, filings[-1].company_name,
                            tuple(sorted({f.fiscal_year for f in filings})))
            for ticker, filings in by_ticker.items()
        ]
        return _page(companies, offset, limit)

    def list_filings(
        self, *, ticker: str | None = None, fiscal_year: int | None = None,
        offset: int = 0, limit: int = 10,
    ) -> Page[Filing]:
        """List filing metadata sorted by ticker, year and document ID."""
        _validate_page(offset, limit, MAX_METADATA_ROWS)
        ticker = ticker.strip().upper() if ticker is not None else None
        filings = [
            filing for filing in self._filings.values()
            if (ticker is None or filing.ticker.upper() == ticker)
            and (fiscal_year is None or filing.fiscal_year == fiscal_year)
        ]
        page = _page(filings, offset, limit)
        return Page(tuple(f.model_copy() for f in page.items), page.total, page.next_offset)

    def get_filing(self, document_id: str) -> Filing:
        """Look up a filing by its original ID. Unknown IDs raise KeyError."""
        return self._filings[document_id].model_copy()

    def get_chunk(self, chunk_id: str) -> Chunk:
        """Look up an original chunk by ID. Unknown IDs raise KeyError."""
        chunk = self._chunks.get(chunk_id)
        if chunk is None:
            raise KeyError(f"Unknown chunk ID: {chunk_id}")
        return chunk.model_copy()

    def next_chunk(self, chunk: Chunk) -> Chunk | None:
        """Return the following canonical chunk in the same filing section."""
        rows = self._section_chunks[chunk.document_id, chunk.section_id]
        index = next(i for i, row in enumerate(rows) if row.chunk_id == chunk.chunk_id)
        return rows[index + 1].model_copy() if index + 1 < len(rows) else None

    def _section_metadata(self, section: Section) -> SectionMetadata:
        filing = self._filings[section.document_id]
        return SectionMetadata(
            section.document_id, section.section_id, section.section_name, filing.ticker,
            filing.fiscal_year, section.source_url, len(section.text),
            len(self._section_chunks[section.document_id, section.section_id]),
        )

    def section_metadata(self, document_id: str, section_id: str) -> SectionMetadata:
        """Return canonical inventory information without opening a text page."""
        return self._section_metadata(self._sections[document_id][section_id])

    def list_sections(
        self, document_id: str, *, offset: int = 0, limit: int = 10,
    ) -> Page[SectionMetadata]:
        """List a filing's sections in processed-file order, without their text."""
        _validate_page(offset, limit, MAX_METADATA_ROWS)
        sections = self._sections[document_id].values()
        return _page([self._section_metadata(section) for section in sections], offset, limit)

    def get_section(
        self, document_id: str, section_id: str, *, offset: int = 0, limit: int = MAX_SECTION_CHARS,
    ) -> SectionWindow:
        """Read exact processed text at a character offset within one section."""
        _validate_page(offset, limit, MAX_SECTION_CHARS)
        section = self._sections[document_id][section_id]
        end = offset + limit
        return SectionWindow(
            self._section_metadata(section), section.text[offset:end], offset,
            end if end < len(section.text) else None,
        )

    def read_chunks(
        self, document_id: str, section_id: str | None = None, *,
        offset: int = 0, limit: int = MAX_CHUNK_ROWS,
        _allowed_sections: frozenset[tuple[str, str]] | None = None,
    ) -> Page[Chunk]:
        """Read whole chunks in processed section order, then by chunk index."""
        _validate_page(offset, limit, MAX_CHUNK_ROWS)
        sections = self._sections[document_id]
        section_ids = sections if section_id is None else (sections[section_id].section_id,)
        chunks = [
            chunk for sid in section_ids
            if _allowed_sections is None or (document_id, sid) in _allowed_sections
            for chunk in self._section_chunks[document_id, sid]
        ]
        page = _page(chunks, offset, limit)
        return Page(tuple(c.model_copy() for c in page.items), page.total, page.next_offset)

    def first_unread_chunk_offset(self, document_id: str, section_id: str, seen: set[str]) -> int | None:
        """Locate the first unseen chunk in section order without reading text."""
        return next((offset for offset, chunk in enumerate(self._section_chunks[document_id, section_id])
                     if chunk.chunk_id not in seen), None)

    def search_chunks(
        self, query: str, *, filters: ChunkFilter | None = None,
        offset: int = 0, limit: int = MAX_CHUNK_ROWS,
        _allowed_sections: frozenset[tuple[str, str]] | None = None,
        _expired: Callable[[], bool] | None = None,
        _first_stage_only: bool = False,
    ) -> Page[RetrievalResult]:
        """Page a ranked chunk list. Lexical mode scores BM25. Hybrid mode fuses BM25 and dense search."""
        _validate_page(offset, limit, MAX_CHUNK_ROWS)
        if not isinstance(query, str) or len(query) > MAX_QUERY_CHARS:
            raise ValueError(f"query must be a string of at most {MAX_QUERY_CHARS} characters")
        if not query.strip():
            return Page((), 0, None)
        ranked = self._ranked_hits(query, filters, _allowed_sections, _expired, _first_stage_only)
        page = _page(ranked, offset, limit)
        delivered = tuple(hit.chunk.chunk_id for hit in page.items)
        if self.retrieval_log:
            last = self.retrieval_log[-1]
            if last.query == query and last.candidate_ids == tuple(hit.chunk.chunk_id for hit in ranked):
                last.delivered_ids = delivered
        hits = tuple(RetrievalResult(chunk=hit.chunk.model_copy(), score=hit.score) for hit in page.items)
        return Page(hits, page.total, page.next_offset)

    def _ranked_hits(
        self, query: str, filters: ChunkFilter | None,
        allowed: frozenset[tuple[str, str]] | None,
        expired: Callable[[], bool] | None,
        first_stage_only: bool = False,
    ) -> tuple[RetrievedHit, ...]:
        expired = expired if self.retrieval.rerank else None
        check_retrieval_deadline(expired)
        identity = self.prepare_retrieval()
        groups = self._source_filters(filters, allowed)
        started = perf_counter()
        cached = True
        collected: list[RetrievedHit] = []
        for group in groups:
            check_retrieval_deadline(expired)
            hits, group_cached = self._cached_group(query, group, identity.mode)
            cached = cached and group_cached
            collected.extend(hits)
        multi_source = identity.mode == "hybrid" and len(groups) > 1
        ordered = fair_order(collected) if multi_source else sorted(collected, key=retrieved_order)
        first_stage_seconds = perf_counter() - started
        before = self.reranking_telemetry
        if self._reranker is not None and not first_stage_only:
            check_retrieval_deadline(expired)
            ordered = self._rerank(query, ordered, multi_source, expired)
            check_retrieval_deadline(expired)
        deduped: list[RetrievedHit] = []
        seen: set[str] = set()
        for hit in ordered:
            if hit.chunk.chunk_id in seen:
                continue
            seen.add(hit.chunk.chunk_id)
            ranks = dict(hit.ranks)
            if identity.mode == "lexical":
                ranks = {"bm25": len(deduped) + 1}
            else:
                ranks.setdefault("fused", len(deduped) + 1)
            ranked_hit = replace(hit, ranks=tuple(sorted(ranks.items())))
            deduped.append(ranked_hit)
            key = (query, ranked_hit.chunk.chunk_id)
            self._rank_index[key] = ranked_hit.ranks
            if hit.rerank_score is not None:
                self._score_index[key] = hit.rerank_score
            else:
                self._score_index.pop(key, None)
        pool = tuple(deduped)
        self.retrieval_log.append(RetrievalLogEntry(
            query=query, mode=identity.mode, cached=cached, latency_seconds=perf_counter() - started,
            filters={} if filters is None else filters.model_dump(mode="json", exclude_none=True),
            candidate_ids=tuple(hit.chunk.chunk_id for hit in pool),
            ranks={hit.chunk.chunk_id: hit.rank_map() for hit in pool},
            first_stage_seconds=first_stage_seconds,
            rerank_scores={hit.chunk.chunk_id: hit.rerank_score for hit in pool if hit.rerank_score is not None},
            reranking=self.reranking_telemetry.since(before) if before is not None else None,
        ))
        return pool

    def _rerank(self, query: str, ordered: list[RetrievedHit], multi_source: bool,
                expired: Callable[[], bool] | None) -> list[RetrievedHit]:
        # Allocate the bounded pool across filings before scoring. Keep the
        # remaining first-stage rows available to pagination.
        pool = ordered[:self.retrieval.candidate_k]
        pool.sort(key=lambda hit: (dict(hit.ranks)["fused"], hit.chunk.chunk_id))
        ranked = rank_candidates(
            query, [RetrievalResult(chunk=hit.chunk, score=hit.score) for hit in pool],
            lambda q, passages: self._reranker.score(q, passages, expired=expired),
        )
        originals = {hit.chunk.chunk_id: hit for hit in pool}
        scored = []
        for position, hit in enumerate(ranked, start=1):
            original = originals[hit.chunk.chunk_id]
            scored.append(replace(original, score=hit.score, rerank_score=hit.score,
                                  ranks=(*original.ranks, ("reranked", position))))
        combined = scored + ordered[self.retrieval.candidate_k:]
        return fair_order(combined) if multi_source else combined

    def _cached_group(self, query: str, filters: ChunkFilter, mode: str) -> tuple[tuple[RetrievedHit, ...], bool]:
        key = (mode, query, filters.model_dump_json())
        cached = self._search_cache.get(key)
        if cached is not None:
            self.retrieval_cache_hits += 1
            return cached, True
        if mode == "hybrid" and self.retrieval_operations >= self.retrieval.max_operations:
            raise RetrievalOperationLimit(
                "The retrieval operation ceiling was reached. Hybrid retrieval was not replaced with lexical search."
            )
        hits = self._search_group(query, filters, mode)
        self._search_cache[key] = hits
        self.retrieval_operations += 1
        return hits, False

    def _search_group(self, query: str, filters: ChunkFilter, mode: str) -> tuple[RetrievedHit, ...]:
        active = filters if not filters.is_empty() else None
        retriever = self._prepared_retriever
        if mode == "lexical" or not hasattr(retriever, "search_with_details"):
            searcher = retriever if hasattr(retriever, "scores") else self._searcher
            scores = searcher.scores(query, active)
            return tuple(
                RetrievedHit(self._chunks[index], score)
                for index, score in scores.items()
            )
        fused = retriever.search_with_details(query, self.retrieval.candidate_k, active)
        return tuple(
            RetrievedHit(hit.chunk, hit.score, tuple(sorted(
                {**hit.ranks, **({"fused": position} if self.retrieval.rerank else {})}.items()
            )))
            for position, hit in enumerate(fused, start=1)
        )
