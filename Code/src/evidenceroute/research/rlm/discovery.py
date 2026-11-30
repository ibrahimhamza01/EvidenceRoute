"""Bounded lexical candidate discovery over canonical filing sections."""

from __future__ import annotations

import re
from collections.abc import Callable
from dataclasses import dataclass, field, replace
from itertools import zip_longest
from time import monotonic
from typing import Annotated, Literal

from pydantic import ConfigDict, Field, field_validator
from pydantic_core import PydanticCustomError

from evidenceroute.research.rlm.coverage import SectionTarget
from evidenceroute.research.rlm.environment import MAX_CHUNK_ROWS, MAX_QUERY_CHARS, CorpusEnvironment, SectionMetadata
from evidenceroute.research.rlm.planning import ResearchIntent, ResearchPlan
from evidenceroute.research.rlm.spans import passage_spans
from evidenceroute.research.rlm.tools import Identifier, StrictInput
from evidenceroute.retrieval.bm25 import BM25Config, score_texts
from evidenceroute.retrieval.tokenization import tokenize


_Phrase = Annotated[str, Field(min_length=1, max_length=200)]
DiscoveryPhrases = Annotated[tuple[_Phrase, ...], Field(min_length=1, max_length=32)]


class DiscoverySpec(StrictInput):
    """A topic and caller-supplied lexical phrases, independent of scope and model provider."""

    model_config = ConfigDict(frozen=True)

    topic: str = Field(min_length=1, max_length=2_000)
    phrases: DiscoveryPhrases
    expand_context: bool = True
    max_candidates_per_section: int = Field(default=16, ge=1, le=50)

    @field_validator("phrases")
    @classmethod
    def validate_phrases(cls, phrases: DiscoveryPhrases) -> DiscoveryPhrases:
        if any(not _normalize(phrase) for phrase in phrases):
            raise PydanticCustomError("non_lexical_phrase", "Every discovery phrase must contain lexical tokens.")
        return phrases

    @classmethod
    def from_intent(cls, intent: ResearchIntent, phrases: tuple[str, ...] = (), **limits) -> DiscoverySpec:
        """Use refined phrases when provided, otherwise the leading clause of the intent topic."""
        topic_phrase = re.split(r"[.!?;](?:\s|$)", intent.topic, maxsplit=1)[0].strip()
        return cls(topic=intent.topic, phrases=phrases or (topic_phrase,), **limits)


def _normalize(text: str) -> str:
    return " ".join(tokenize(text, remove_stopwords=False))


# Standard filing-section names. Used only to align a question clause with the
# section being ranked. They do not add evidence or change scope.
_SECTION_ALIASES = {
    "item_1": ("business",),
    "item_1a": ("risk factors", "risk factor"),
    "item_1c": ("cybersecurity",),
    "item_7": ("md&a", "mda", "management's discussion", "management discussion"),
    "item_7a": ("market risk",),
    "item_8": ("financial statements",),
    "item_15": ("exhibits",),
}
_QUERY_BOILERPLATE = frozenset({
    "fiscal", "form", "filing", "annual", "report", "section", "item", "say", "10k",
})
# A component or balance the question did not name is a different measure.
_MEASURE_QUALIFIERS = frozenset({
    "product", "products", "service", "services", "segment", "segments", "deferred",
    "subscription", "software", "geographic", "component", "components", "balance", "balances",
})
# Question-term coverage leads. With length normalization off, repeated query
# terms still matter and equal scores fall through to the existing phrase rank.
_QUESTION_BM25 = BM25Config(b=0)


def _section_query_terms(question: str, section_id: str, section_name: str, companies: tuple[str, ...]) -> tuple[str, ...]:
    """Terms that ask for information from this section, without scope boilerplate."""
    aliases = _SECTION_ALIASES.get(section_id.lower(), ())
    title_terms = set(tokenize(section_name))
    title_terms.update(tokenize(" ".join(aliases)))
    clauses = re.split(r"\s*,?\s+and\s+(?=what\b|how\b|whether\b)|;\s*", question, flags=re.IGNORECASE)
    selected = []
    for clause in clauses:
        folded = clause.casefold()
        if any(alias in folded for alias in aliases) or (set(tokenize(clause)) & (title_terms - _QUERY_BOILERPLATE)):
            selected.append(_clause_focus(clause, aliases, title_terms))
    text = " ".join(selected) if selected else question
    blocked = set(_QUERY_BOILERPLATE)
    blocked.update(title_terms)
    blocked.update(tokenize(" ".join(companies)))
    return tuple(dict.fromkeys(
        token for token in tokenize(text)
        if token not in blocked and not (len(token) == 4 and token.isdigit())
    ))


def _clause_focus(clause: str, aliases: tuple[str, ...], title_terms: set[str]) -> str:
    folded = clause.casefold()
    start = len(clause)
    for alias in aliases:
        index = folded.find(alias)
        if index >= 0:
            start = min(start, index)
    for term in title_terms - _QUERY_BOILERPLATE:
        match = re.search(rf"\b{re.escape(term)}\b", folded)
        if match:
            start = min(start, match.start())
    return clause[start:] if start < len(clause) else clause


def _singularize(normalized: str) -> str:
    def singular(token: str) -> str:
        if len(token) > 4 and token.endswith("ies"):
            return token[:-3] + "y"
        return token[:-1] if len(token) > 3 and token.endswith("s") and not token.endswith(("ss", "us")) else token

    return " ".join(singular(token) for token in normalized.split())


class CandidatePageRequest(StrictInput):
    document_id: Identifier
    section_id: Identifier
    offset: int = Field(default=0, ge=0, description="Use next_offset from the shortlist or a candidate page.")
    limit: int = Field(default=5, ge=1, le=10)


@dataclass(frozen=True)
class CandidateQuery:
    query: str
    requirement_index: int | None
    rank: int
    span_ids: tuple[str, ...]
    rerank_score: float | None = None
    method: Literal["lexical", "semantic", "ranking"] = "semantic"
    dependency_id: str | None = None
    retrieval_ranks: tuple[tuple[str, int], ...] = ()
    passage_rank: int | None = None
    passage_score: float | None = None


@dataclass(frozen=True)
class Candidate:
    chunk_id: str
    terms: tuple[str, ...]
    matching_span_ids: tuple[str, ...]
    semantic: bool = False
    ranks: tuple[tuple[str, int], ...] = ()
    rerank_score: float | None = None
    queries: tuple[CandidateQuery, ...] = ()


@dataclass(frozen=True)
class ScannedSection:
    pair: SectionTarget
    ticker: str
    fiscal_year: int
    inventory_chunks: int
    scanned_chunks: int
    candidates: tuple[Candidate, ...]
    matched_chunks: int = 0
    searched_queries: tuple[str, ...] = ()

    @property
    def scan_status(self) -> str:
        if self.scanned_chunks == self.inventory_chunks:
            return "fully_scanned"
        return "partially_scanned" if self.scanned_chunks else "visited"

    @property
    def next_offset(self) -> int | None:
        return self.scanned_chunks if self.scanned_chunks < self.inventory_chunks else None


@dataclass(frozen=True)
class CorpusScan:
    terms: tuple[str, ...]
    years: tuple[int, ...]
    sections: tuple[ScannedSection, ...]
    pages_read: int
    characters_scanned: int
    elapsed_seconds: float
    stop_reason: str | None
    metadata_reads: int = 0
    unvisited_targets: tuple[SectionTarget, ...] = ()
    discovery: DiscoverySpec | None = None
    semantic_queries: int = 0
    semantic_stop_reason: str | None = None
    new_chunks_scanned: int | None = None

    @property
    def canonical_complete(self) -> bool:
        return not self.unvisited_targets and all(row.scan_status == "fully_scanned" for row in self.sections)

    def shortlist(
        self, pairs: tuple[SectionTarget, ...], *, per_section: int = 3,
        include_identity: bool = True,
    ) -> list[dict]:
        authorized = set(pairs)
        shortlist = []
        for row in self.sections:
            if row.pair not in authorized:
                continue
            candidates = row.candidates[:per_section]
            entry = {"section_id": row.pair.section_id, "document_id": row.pair.document_id,
                     "candidate_count": len(row.candidates), "chunks": [item.chunk_id for item in candidates],
                     "matching_span_ids": self._span_hints(candidates),
                     "next_offset": per_section if len(row.candidates) > per_section else None}
            if include_identity:
                entry = {"ticker": row.ticker, "fiscal_year": row.fiscal_year, **entry}
            semantic_ids = [item.chunk_id for item in candidates if item.semantic]
            if semantic_ids:
                entry["semantic_chunk_ids"] = semantic_ids
            shortlist.append(entry)
        return shortlist

    def candidate_page(self, pair: SectionTarget, offset: int, limit: int) -> dict:
        row = next((row for row in self.sections if row.pair == pair), None)
        if row is None:
            raise KeyError(pair)
        end = offset + limit
        hits = row.candidates[offset:end]
        return {
            "ticker": row.ticker, "fiscal_year": row.fiscal_year, "document_id": pair.document_id,
            "section_id": pair.section_id, "candidate_count": len(row.candidates), "offset": offset,
            "chunks": [item.chunk_id for item in hits], "matching_span_ids": self._span_hints(hits),
            "query_windows": {hit.chunk_id: [{"requirement_index": match.requirement_index, "span_ids": match.span_ids}
                                             for match in hit.queries] for hit in hits if hit.queries},
            "next_offset": end if end < len(row.candidates) else None,
        }

    @staticmethod
    def _span_hints(candidates: tuple[Candidate, ...]) -> dict:
        return {hit.chunk_id: hit.matching_span_ids[:4] for hit in candidates if hit.matching_span_ids}


def scan_research_plan(corpus: CorpusEnvironment, plan: ResearchPlan, terms: tuple[str, ...], *,
                       max_chunks: int = 30_000, deadline_seconds: float = 30.0,
                       max_pages: int | None = None, clock: Callable[[], float] = monotonic) -> CorpusScan:
    """Reproduce the literal-term comparative baseline using the same bounded scanner."""
    years = sorted(set(plan.intent.fiscal_years))
    if len(years) != 2 or plan.intent.objective != "year_over_year":
        raise ValueError("Comparative scanning requires a two-year comparison.")
    terms = tuple(sorted({term.strip().casefold() for term in terms if term.strip()}))
    if not terms or len(terms) > 32 or any(len(term) > 200 for term in terms):
        raise ValueError("Supply 1 to 32 nonempty terms of at most 200 characters.")
    return _scan(corpus, plan, terms, max_chunks, deadline_seconds, max_pages, clock, spec=None)


def discover_research_plan(corpus: CorpusEnvironment, plan: ResearchPlan, spec: DiscoverySpec, *,
                           max_chunks: int = 30_000, deadline_seconds: float = 30.0,
                           max_pages: int | None = None, max_semantic_queries: int | None = None,
                           previous: CorpusScan | None = None,
                           information=None,
                           clock: Callable[[], float] = monotonic) -> CorpusScan:
    """Find normalized phrase matches within the resolved plan, without widening evidence access."""
    terms = tuple(sorted({_normalize(phrase) for phrase in spec.phrases}))
    return _scan(corpus, plan, terms, max_chunks, deadline_seconds, max_pages, clock, spec=spec,
                 max_semantic_queries=max_semantic_queries, previous=previous, information=information)


@dataclass
class _SectionScan:
    pair: SectionTarget
    metadata: SectionMetadata
    scanned: int = 0
    candidates: list[Candidate] = field(default_factory=list)
    ranks: dict[str, tuple] = field(default_factory=dict)
    passages: list[tuple[str, tuple[str, ...]]] = field(default_factory=list)
    searched_queries: list[str] = field(default_factory=list)
    matched: int = 0
    question_rank: dict[str, tuple[int, float]] = field(default_factory=dict)


def _rank_question_passages(sections: list[_SectionScan], question: str, companies: tuple[str, ...]) -> None:
    """Rank lexical hits by how many requested terms a matching passage covers."""
    for section in sections:
        name = getattr(section.metadata, "section_name", "") or ""
        terms = _section_query_terms(question, section.pair.section_id, name, companies)
        if not terms or not section.passages:
            continue
        documents = [" ".join(tokens) for _, tokens in section.passages if tokens]
        owners = [chunk_id for chunk_id, tokens in section.passages if tokens]
        token_rows = [tokens for _, tokens in section.passages if tokens]
        if not documents:
            continue
        scores = score_texts(" ".join(terms), documents, _QUESTION_BM25)
        wanted = set(terms)
        asked = set(tokenize(question))
        amounts = {"million", "billion", "thousand", "percent"}
        best: dict[str, tuple[int, int, int, float]] = {}
        for chunk_id, tokens, score in zip(owners, token_rows, scores):
            token_set = set(tokens)
            covered = len(wanted.intersection(token_set))
            narrower = sum(1 for token in token_set if token in _MEASURE_QUALIFIERS and token not in asked
                           and token.rstrip("s") not in asked)
            has_amount = any(token.isdigit() or token in amounts for token in token_set)
            content = wanted - amounts
            attached = int(has_amount and content and len(token_set & content) >= min(2, len(content)))
            # A quantity on the requested entity and metric leads. Coverage and
            # the named measure break remaining ties.
            candidate = (attached, covered, -narrower, round(score, 6))
            if candidate > best.get(chunk_id, (-1, -1, -10**9, -1.0)):
                best[chunk_id] = candidate
        section.question_rank = best


def _fair_sections(sections: list[_SectionScan]) -> list[_SectionScan]:
    """Interleave companies and rotate the starting period across them."""
    groups = {}
    for section in sections:
        groups.setdefault(section.metadata.ticker, []).append(section)
    rotations = []
    for index, group in enumerate(groups.values()):
        pivot = index % len(group)
        rotations.append(group[pivot:] + group[:pivot])
    return [section for group in zip_longest(*rotations) for section in group if section is not None]


def _structured_window(text: str, slot, fiscal_year: int) -> tuple[str, ...]:
    """Keep the metric, amount or reason with the original sentence that gives it context."""
    if slot is None or slot.requirement.kind not in {"value", "change", "explanation"}:
        return ()
    spans = list(passage_spans(text).items())
    best = None
    for first, (_, (start, _)) in enumerate(spans):
        for last in range(first, min(first + 3, len(spans))):
            end = spans[last][1][1]
            if last > first and (end - start > 700 or spans[last][1][0] - spans[last - 1][1][1] > 8):
                break
            rank = slot.rank(text[start:end], fiscal_year)
            if not rank[0]:
                continue
            priority = (rank, start - end, -first)
            if best is None or priority > best[0]:
                best = priority, tuple(span for span, _ in spans[first:last + 1])
    return best[1] if best else ()


def _lexical_requirement_windows(section: _SectionScan, plan: ResearchPlan, information=None) -> None:
    """Keep the lexical candidate's requirement and passage ranking in the candidate record."""
    from evidenceroute.research.rlm.retrieval_runtime import requirement_query
    from evidenceroute.research.rlm.obligations import slot_id

    requirements = [(None, slot_id(slot), slot.requirement) for slot in information or ()
                    if slot.requirement.effective_scope == "source_local" and section.pair in slot.locations]
    if information is None:
        requirements = [(index, None, item) for index, item in enumerate(plan.intent.information_requirements, 1)
                        if item.section_id in (None, section.pair.section_id)]
    if not requirements:
        return
    by_chunk = {}
    for index, dependency, requirement in requirements:
        query = requirement_query(requirement)
        terms = set(_singularize(_normalize(requirement.subject)).split()) - _QUERY_BOILERPLATE
        if not terms:
            continue
        matches = []
        for hit in section.candidates:
            matched = set(_singularize(" ".join(hit.terms)).split())
            if terms <= matched and hit.matching_span_ids:
                matches.append(hit)
        matches.sort(key=lambda hit: (section.question_rank.get(hit.chunk_id, ()), section.ranks.get(hit.chunk_id, ())),
                     reverse=True)
        for rank, hit in enumerate(matches, 1):
            by_chunk.setdefault(hit.chunk_id, []).append(
                CandidateQuery(query, index, rank, hit.matching_span_ids, method="lexical", dependency_id=dependency)
            )
    section.candidates = [replace(hit, queries=tuple(dict.fromkeys(
        (*tuple(match for match in hit.queries if match.method != "lexical"), *by_chunk.get(hit.chunk_id, ()))
    ))) for hit in section.candidates]



def _scan(
    corpus: CorpusEnvironment, plan: ResearchPlan, terms: tuple[str, ...], max_chunks: int,
    deadline_seconds: float, max_pages: int | None, clock: Callable[[], float], *, spec: DiscoverySpec | None,
    max_semantic_queries: int | None = None, previous: CorpusScan | None = None, information=None,
) -> CorpusScan:
    if (type(max_chunks) is not int or max_chunks < 1 or not 0 < deadline_seconds < float("inf")
            or (max_pages is not None and (type(max_pages) is not int or max_pages < 0))):
        raise ValueError("Use a positive scan chunk limit, nonnegative page limit and finite deadline.")
    max_pages = max_chunks if max_pages is None else max_pages
    max_semantic_queries = max_pages // 3 if max_semantic_queries is None else max_semantic_queries
    if type(max_semantic_queries) is not int or max_semantic_queries < 0:
        raise ValueError("Use a nonnegative semantic query limit.")
    if previous is not None and (previous.discovery != spec or previous.terms != terms):
        raise ValueError("Discovery continuation must preserve its original policy.")
    started = clock()
    deadline = started + deadline_seconds
    hybrid = getattr(corpus, "retrieval_mode", "lexical") == "hybrid" and bool(max_semantic_queries)
    lexical_deadline = started + deadline_seconds * 0.30 if hybrid else deadline
    targets = plan.resolved_targets
    metadata = getattr(corpus, "section_metadata", None)
    sections = []
    prior = {row.pair: row for row in previous.sections} if previous else {}
    pages = chars = scanned = metadata_reads = 0
    stop = None
    for pair in targets:
        old = prior.get(pair)
        if old is None and clock() >= deadline:
            stop = "deadline"
            continue
        meta = (metadata(pair.document_id, pair.section_id) if metadata
                else corpus.get_section(pair.document_id, pair.section_id, limit=1).metadata)
        metadata_reads += 1
        section = _SectionScan(pair, meta)
        if old is not None:
            section.scanned = old.scanned_chunks
            section.candidates.extend(old.candidates)
            section.searched_queries.extend(old.searched_queries)
            section.matched = old.matched_chunks
            for hit in old.candidates:
                if hit.terms:
                    chunk = corpus.get_chunk(hit.chunk_id)
                    spans = passage_spans(chunk.text)
                    section.passages.extend((hit.chunk_id, tuple(tokenize(chunk.text[slice(*spans[span])])))
                                            for span in hit.matching_span_ids)
                    section.ranks[hit.chunk_id] = (max(len(term.split()) for term in hit.terms), len(hit.terms))
        sections.append(section)

    expanded = bool(spec and spec.expand_context)
    normalized_queries = {term: f" {_singularize(term) if expanded else term} " for term in terms}

    def matching_terms(text: str) -> tuple[tuple[str, ...], tuple]:
        if spec is None:
            folded = text.casefold()
            return tuple(term for term in terms if term in folded), ()
        normalized = _normalize(text)
        searchable = f" {_singularize(normalized) if expanded else normalized} "
        exact = tuple(term for term, query in normalized_queries.items() if query in searchable)
        length = max((len(term.split()) for term in exact), default=0)
        return exact, (length, len(exact))

    # Resume from the first least-served sections after a partial pass.
    active = _fair_sections([section for section in sections if section.scanned < section.metadata.chunk_count])
    active.sort(key=lambda section: section.scanned)
    while active and stop is None:
        for index, section in enumerate(active):
            if clock() >= lexical_deadline:
                stop = "deadline"
            elif scanned >= max_chunks:
                stop = "chunk_limit"
            elif pages >= max_pages:
                stop = "page_limit"
            if stop is not None:
                break
            sections_left = len(active) - index
            share = (max_chunks - scanned + sections_left - 1) // sections_left
            pair = section.pair
            page = corpus.read_chunks(pair.document_id, pair.section_id, offset=section.scanned,
                                      limit=min(MAX_CHUNK_ROWS, share))
            pages += 1
            for chunk in page.items:
                matched, rank = matching_terms(chunk.text)
                if matched:
                    section.matched += 1
                    spans = []
                    for span, (start, end) in passage_spans(chunk.text).items():
                        if not matching_terms(chunk.text[start:end])[0]:
                            continue
                        spans.append(span)
                        section.passages.append((chunk.chunk_id, tuple(tokenize(chunk.text[start:end]))))
                    section.ranks[chunk.chunk_id] = rank
                    current = next((hit for hit in section.candidates if hit.chunk_id == chunk.chunk_id), None) if prior else None
                    if current:
                        section.candidates.remove(current)
                    section.candidates.append(Candidate(
                        chunk.chunk_id, matched, tuple(spans), ranks=current.ranks if current else (),
                        rerank_score=current.rerank_score if current else None, queries=current.queries if current else (),
                    ))
                chars += len(chunk.text)
            scanned += len(page.items)
            section.scanned += len(page.items)
        active = [section for section in active if section.scanned < section.metadata.chunk_count]

    if spec is not None:
        _rank_question_passages(sections, plan.intent.question, plan.intent.companies)
        for section in sections:
            _lexical_requirement_windows(section, plan, information)
    semantic_queries = 0
    semantic_stop = None
    if getattr(corpus, "retrieval_mode", "lexical") == "hybrid":
        semantic_queries, semantic_stop = _attach_semantic_candidates(
            corpus, plan, spec, sections, terms, max_queries=max_semantic_queries, deadline=deadline, clock=clock,
            search_deadline=started + deadline_seconds * 0.78 if hybrid else deadline, information=information,
        )

    rows = []
    for section in sections:
        meta = section.metadata
        lexical = [hit for hit in section.candidates if not hit.semantic]
        semantic = [hit for hit in section.candidates if hit.semantic]
        from evidenceroute.research.rlm.retrieval_runtime import (
            bound_section_candidates, candidate_order,
        )

        def _strong(hit, section=section) -> bool:
            length = max((len(term.split()) for term in hit.terms), default=0)
            question = section.question_rank.get(hit.chunk_id, ())
            attached = question[0] if question else 0
            covered = question[1] if len(question) > 1 else 0
            return bool(length >= 2 or attached or covered >= 2)

        if spec is None:
            lexical.sort(key=lambda hit: (-len(hit.terms), hit.chunk_id))
            semantic.sort(key=candidate_order)
            candidates = [*lexical, *semantic[:8]]
            if any(hit.rerank_score is not None for hit in candidates):
                candidates.sort(key=candidate_order)
        else:
            lexical.sort(key=lambda hit: (
                tuple(-value for value in section.question_rank.get(hit.chunk_id, (0, 0, 0, 0.0))),
                tuple(-value for value in section.ranks.get(hit.chunk_id, ())), hit.chunk_id,
            ))
            candidates = bound_section_candidates(
                lexical, semantic, limit=spec.max_candidates_per_section, strong=_strong,
            )
        rows.append(ScannedSection(section.pair, meta.ticker, meta.fiscal_year, meta.chunk_count, section.scanned,
                                   tuple(candidates), section.matched, tuple(section.searched_queries)))
    visited = {section.pair for section in sections}
    return CorpusScan(terms, tuple(sorted(set(plan.intent.fiscal_years))), tuple(rows), pages, chars, clock() - started,
                      stop, metadata_reads, tuple(pair for pair in targets if pair not in visited), spec,
                      semantic_queries, semantic_stop, scanned)


def _attach_semantic_candidates(
    corpus, plan, spec, sections, terms, *, max_queries: int, deadline: float, clock: Callable[[], float],
    search_deadline: float | None = None, information=None,
) -> tuple[int, str | None]:
    """Search each authorized section independently of its lexical hits."""
    from evidenceroute.research.rlm.retrieval_runtime import (
        RetrievalDeadline, RetrievalOperationLimit, best_ranks, bounded_evidence_window, candidate_order,
        passage_embedder, requirement_query, retrieval_queries,
    )
    from evidenceroute.retrieval import ChunkFilter

    queries = retrieval_queries(plan, spec, terms)
    active = _fair_sections([section for section in sections if section.metadata.chunk_count])
    queries_used = 0
    rerank = bool(getattr(getattr(corpus, "retrieval", None), "rerank", False))
    limit = min(MAX_CHUNK_ROWS, spec.max_candidates_per_section if spec is not None else 8)
    embedder = passage_embedder(corpus)
    stop = None
    from evidenceroute.research.rlm.diagnostics import trace_event
    from evidenceroute.research.rlm.obligations import _filing_reports, slot_id

    compiled = {slot_id(slot): slot for slot in information or ()}
    contextual = {}
    mandatory = {}
    exploratory = {}
    for section in active:
        applicable = {}
        if information is None:
            for index, item in enumerate(plan.intent.information_requirements, 1):
                if (item.section_id in (None, section.pair.section_id)
                        and (item.effective_scope != "source_local" or not item.periods or any(
                            _filing_reports(period, section.metadata.fiscal_year) for period in item.periods))):
                    query = " ".join(requirement_query(item).split())[:MAX_QUERY_CHARS]
                    applicable.setdefault(query, []).append((index, None))
        else:
            for slot in information:
                if slot.requirement.effective_scope != "source_local" or section.pair not in slot.locations:
                    continue
                query = " ".join(requirement_query(slot.requirement).split())[:MAX_QUERY_CHARS]
                applicable.setdefault(query, []).append((None, slot_id(slot)))
        options = [(query, section, tuple(ids)) for query, ids in applicable.items()
                   if query not in section.searched_queries]
        variants = [(query, section, ((None, None),)) for query in queries
                    if query not in applicable and query not in section.searched_queries]
        if information is not None:
            raw_requirements = {requirement_query(item) for item in plan.intent.information_requirements}
            variants = [job for job in variants if job[0] not in raw_requirements]
        if not options and not section.searched_queries and variants:
            options.append(variants.pop(0))
        mandatory[section.pair] = options
        exploratory[section.pair] = variants
    ordered = sorted(active, key=lambda section: len(section.searched_queries))
    schedule = [job for group in (mandatory, exploratory)
                for row in zip_longest(*(group[section.pair] for section in ordered))
                for job in row if job is not None]
    trace_event("retrieval_schedule", {
        "query_limit": max_queries,
        "jobs": [{"query": query, "location": [section.pair.document_id, section.pair.section_id],
                  "dependencies": [dependency or index for index, dependency in ids if dependency or index]}
                 for query, section, ids in schedule],
    })
    for query, section, ids in schedule:
        if clock() >= (search_deadline or deadline):
            stop = "deadline"
            break
        if queries_used >= max_queries:
            stop = "semantic_query_limit"
            break
        queries_used += 1
        try:
            page = corpus.search_chunks(
                query, filters=ChunkFilter(
                    document_ids=(section.pair.document_id,), section_ids=(section.pair.section_id,),
                ), limit=limit, **({"_expired": lambda: clock() >= (search_deadline or deadline),
                                   "_first_stage_only": True} if rerank and information is not None else
                                  {"_expired": lambda: clock() >= (search_deadline or deadline)} if rerank else {}),
            )
        except (RetrievalDeadline, RetrievalOperationLimit) as exc:
            stop = "deadline" if isinstance(exc, RetrievalDeadline) else "retrieval_operation_limit"
            break
        saved = section.candidates.copy()
        by_id = {hit.chunk_id: index for index, hit in enumerate(saved)}
        try:
            for rank, result in enumerate(page.items, 1):
                chunk = result.chunk
                if (chunk.document_id, chunk.section_id) != (section.pair.document_id, section.pair.section_id):
                    continue
                if clock() >= deadline:
                    raise RetrievalDeadline()
                ranks = tuple(corpus.retrieval_ranks_for(query, chunk.chunk_id))
                score = corpus.retrieval_score_for(query, chunk.chunk_id) if rerank else None
                position = by_id.get(chunk.chunk_id)
                old = section.candidates[position] if position is not None else Candidate(chunk.chunk_id, (), (), True)
                window = bounded_evidence_window(chunk.text, query=query, embedder=embedder if not rerank else None)
                provenance = []
                for index, dependency in ids:
                    key = (chunk.chunk_id, dependency)
                    if key not in contextual:
                        contextual[key] = _structured_window(chunk.text, compiled.get(dependency), chunk.fiscal_year)
                    provenance.append(CandidateQuery(query, index, rank, contextual[key] or window, score,
                                                     dependency_id=dependency, retrieval_ranks=ranks))
                hit = replace(old, ranks=best_ranks(old.ranks, ranks), queries=tuple(dict.fromkeys((*old.queries, *provenance))))
                if not old.matching_span_ids or (old.semantic and candidate_order(
                    replace(old, ranks=ranks, rerank_score=score)
                ) < candidate_order(old)):
                    hit = replace(hit, matching_span_ids=window)
                if score is not None:
                    hit = replace(hit, rerank_score=max(score, old.rerank_score) if old.rerank_score is not None else score)
                if position is None:
                    section.candidates.append(hit)
                else:
                    section.candidates[position] = hit
        except RetrievalDeadline:
            section.candidates = saved
            return queries_used, "deadline"
        section.searched_queries.append(query)
        trace_event("retrieval_query", {"location": [section.pair.document_id, section.pair.section_id],
            "query": query, "dependencies": [dep for _, dep in ids if dep],
            "chunks": [item.chunk.chunk_id for item in page.items]})
    trace_event("retrieval_coverage", {
        "attempted": queries_used, "stop": stop,
        "unsearched": [[section.pair.document_id, section.pair.section_id] for section in active
                       if not section.searched_queries],
    })
    if rerank:
        if information is not None:
            ranking_stop = _rank_dependency_passages(corpus, active, information, deadline=deadline, clock=clock)
            return queries_used, stop or ranking_stop
        # Score one representative window per need on candidates likely to survive allocation.
        from evidenceroute.research.rlm.retrieval_runtime import bound_section_candidates, evidence_window
        for section in active:
            lexical = [hit for hit in section.candidates if not hit.semantic]
            semantic = [hit for hit in section.candidates if hit.semantic]
            for hit in bound_section_candidates(lexical, semantic, limit=limit, strong=lambda item: bool(item.terms)):
                windows = []
                for match in hit.queries:
                    if match.method == "lexical" or (match.dependency_id is None and match.requirement_index is None and windows):
                        windows.append(match)
                        continue
                    try:
                        window = evidence_window(corpus, corpus.get_chunk(hit.chunk_id), query=match.query,
                                                 expired=lambda: clock() >= deadline)
                    except (RetrievalDeadline, RetrievalOperationLimit) as exc:
                        reason = "deadline" if isinstance(exc, RetrievalDeadline) else "retrieval_operation_limit"
                        trace_event("passage_ranking", {"status": "incomplete", "reason": reason,
                            "location": [section.pair.document_id, section.pair.section_id]})
                        return queries_used, stop or reason
                    windows.append(replace(match, span_ids=window or match.span_ids))
                if windows:
                    lead = min(windows, key=lambda match: (match.dependency_id is None and match.requirement_index is None, match.rank))
                    index = section.candidates.index(hit)
                    section.candidates[index] = replace(
                        hit, queries=tuple(windows),
                        matching_span_ids=lead.span_ids if hit.semantic else hit.matching_span_ids,
                    )
    trace_event("passage_ranking", {"status": "completed" if rerank else "disabled"})
    return queries_used, stop


def _rank_dependency_passages(corpus, sections, information, *, deadline, clock):
    """Rerank short canonical windows in source rounds after first-stage retrieval."""
    from evidenceroute.research.rlm.diagnostics import trace_event
    from evidenceroute.research.rlm.obligations import slot_id
    from evidenceroute.research.rlm.retrieval_runtime import (
        RetrievalDeadline, _semantic_order, bounded_evidence_window, passage_embedder, requirement_query,
    )

    scorer = corpus.passage_scorer
    if scorer is None:
        trace_event("passage_ranking", {"status": "unavailable"})
        return "passage_ranking_unavailable"
    jobs = [[(section, slot) for slot in information
             if slot.requirement.effective_scope == "source_local" and section.pair in slot.locations]
            for section in sections]
    completed = 0
    for lane in zip_longest(*jobs):
        for job in filter(None, lane):
            section, slot = job
            ident = slot_id(slot)
            query = requirement_query(slot.requirement)[:MAX_QUERY_CHARS]
            # Include query variants in the pool. Score all windows against this dependency's query.
            ordered = sorted(section.candidates, key=lambda hit: min(
                ((match.rank, match.dependency_id != ident) for match in hit.queries), default=(1000, True)))
            pool = ordered[:12]
            excerpts = []
            records = []
            try:
                for hit in pool:
                    if clock() >= deadline:
                        raise RetrievalDeadline()
                    chunk = corpus.get_chunk(hit.chunk_id)
                    spans = passage_spans(chunk.text)
                    embedder = passage_embedder(corpus)
                    lexical = bounded_evidence_window(chunk.text, query=query)
                    semantic = _semantic_order(chunk.text, spans, query, embedder) or ()
                    variants = [lexical, *((span,) for _score, span in semantic[:2])]
                    # The next sentence can state a consequence or the constraint itself.
                    ordered_spans = list(spans)
                    for candidate in dict.fromkeys(variants):
                        chosen = sorted(set(candidate).intersection(spans), key=lambda span: spans[span][0])
                        if not chosen:
                            continue
                        center = ordered_spans.index(chosen[0])
                        end = max(ordered_spans.index(chosen[-1]) + 1, center + 2)
                        adjacent = ordered_spans[center:min(center + 3, end)]
                        if adjacent and spans[adjacent[-1]][1] - spans[adjacent[0]][0] <= 900:
                            chosen = adjacent
                        records.append((hit, tuple(chosen)))
                        excerpts.append(" ".join(chunk.text[slice(*spans[span])] for span in chosen))
                scores = scorer.score(query, excerpts, expired=lambda: clock() >= deadline)
            except RetrievalDeadline:
                trace_event("passage_ranking", {"status": "incomplete", "completed": completed, "reason": "deadline"})
                return "passage_ranking_deadline"
            seen = set()
            for rank, index in enumerate(sorted(range(len(records)), key=lambda index: -scores[index]), 1):
                hit, span_ids = records[index]
                if hit.chunk_id in seen:
                    continue
                seen.add(hit.chunk_id)
                original = next((match for match in hit.queries if match.dependency_id == ident
                                 and match.method == "semantic"), None)
                window = CandidateQuery(query, None, original.rank if original else rank, span_ids,
                    method="ranking", dependency_id=ident, retrieval_ranks=original.retrieval_ranks if original else (),
                    passage_rank=rank, passage_score=float(scores[index]))
                position = section.candidates.index(hit)
                section.candidates[position] = replace(hit, queries=(*hit.queries, window))
            completed += 1
    trace_event("passage_ranking", {"status": "completed", "completed": completed})
    return None
