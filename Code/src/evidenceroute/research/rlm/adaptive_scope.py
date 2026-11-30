"""Bounded indexed probes for provisional filing sections."""

from __future__ import annotations

import re
from collections.abc import Callable
from dataclasses import dataclass, replace

from evidenceroute.research.rlm.coverage import SectionTarget
from evidenceroute.research.rlm.discovery import Candidate, DiscoverySpec, _normalize, _section_query_terms, _singularize
from evidenceroute.research.rlm.environment import MAX_METADATA_ROWS, MAX_QUERY_CHARS, CorpusEnvironment
from evidenceroute.research.rlm.planning import ResearchPlan, resolve_research_plan
from evidenceroute.research.rlm.retrieval_runtime import (
    RetrievalDeadline, candidate_order, evidence_window,
)
from evidenceroute.research.rlm.spans import passage_spans
from evidenceroute.retrieval import ChunkFilter
from evidenceroute.retrieval.tokenization import tokenize
from evidenceroute.schemas import RetrievalResult


_PROBE_HITS = 8
_ISSUER = re.compile(r"\b(?:we|our|us|the company|the group)\b", re.I)
_COMPETITION = re.compile(r"\bcompet(?:itors?|ition|e[sd]?|ing)\b", re.I)
_PLURAL_IES = re.compile(r"\b([a-z]{2,})ies\b")
_RELATION = re.compile(r"\b(?:us(?:e[sd]?|ing|age)|utiliz\w*|reli\w*|depend\w*|sourc\w*|"
                       r"manufactured by|provided by|partner\w*|purchas\w*|contract\w*)\b", re.I)
_ASKS_RELATION = re.compile(r"\b(?:us(?:e[sd]?|ing|age)|utiliz\w*|rely|reliance|depend\w*|"
                            r"sourc(?:e[sd]?|ing)|purchas\w*|partner with|contract with)\b", re.I)
_PASSIVE_RELATION = re.compile(r"\b(?:manufactured|provided|supplied|sourced) (?:from|by)\b", re.I)
_FRAMING = frozenset({"third", "party", "external", "outside", "internal", "use", "describe", "filing", "filings"})


@dataclass(frozen=True)
class SectionProbe:
    pair: SectionTarget
    score: float
    matched_phrases: tuple[str, ...]
    complementary_phrases: tuple[str, ...]
    decision: str
    direct_complementary_phrases: tuple[str, ...] = ()


@dataclass(frozen=True)
class ScopeProbe:
    sections: tuple[SectionProbe, ...] = ()
    pages: int = 0
    chunks: int = 0
    stop_reason: str | None = None
    metadata_reads: int = 0


@dataclass(frozen=True)
class QuestionFocus:
    """Rank answer-bearing passages ahead of incidental mentions in a lexical pool."""

    phrases: tuple[str, ...]
    terms: frozenset[str]
    ask_about_competition: bool
    asks_relationship: bool

    @classmethod
    def from_question(cls, question: str, phrases: tuple[str, ...], companies: tuple[str, ...] = ()) -> QuestionFocus:
        terms = normalize_scope_phrase(" ".join(_section_query_terms(question, "", "", companies)))
        return cls(tuple(dict.fromkeys(map(normalize_scope_phrase, phrases))),
                   frozenset(terms.split()) - _FRAMING, bool(_COMPETITION.search(question)),
                   bool(_ASKS_RELATION.search(question)))

    def terms_in(self, text: str) -> set[str]:
        return _matches(text, self.phrases)

    def rank(self, text: str) -> tuple[int, int, int]:
        matched = self.terms_in(text)
        if not matched or (not self.ask_about_competition and _COMPETITION.search(text)):
            return (0, 0, 0)
        role = 1
        if _ISSUER.search(text):
            role = 3 if self.asks_relationship and _RELATION.search(text) else 2
        elif not self.asks_relationship or _PASSIVE_RELATION.search(text):
            role = 2
        return (role, len(self.terms.intersection(normalize_scope_phrase(text).split())),
                max(len(term.split()) for term in matched))


def complementary_terms(terms: set[str], covered: set[str]) -> set[str]:
    covered_words = set(" ".join(covered).split())
    return {term for term in terms if set(term.split()) - _FRAMING - covered_words}


def adapt_inferred_scope(
    plan: ResearchPlan, corpus: CorpusEnvironment, spec: DiscoverySpec, *,
    max_chunks: int, max_pages: int, deadline: float, clock: Callable[[], float],
    fits: Callable[[ResearchPlan, ResearchPlan], bool], information=(),
) -> tuple[ResearchPlan, ScopeProbe, dict[SectionTarget, tuple[Candidate, ...]]]:
    """Probe proposed and alternative locations, then refine the selected alternative."""
    intent = plan.intent
    # Section hints in an inferred interpretation locate evidence. The filing
    # and any literal reporting period remain the binding requirements.
    operands = tuple(dict.fromkeys(
        operand.model_copy(update={"section_id": None}) for operand in intent.required_operands
    ))
    if len(operands) != len(intent.required_operands):
        # Collapsing separate model operands would silently remove a requirement.
        return plan, ScopeProbe(stop_reason="distinct_operands"), {}
    intent = intent.model_copy(update={
        "required_operands": operands,
        "section_ids": intent.section_ids[:1],
    })
    selected = resolve_research_plan(intent, corpus, additional_locations=())
    primary_plan = selected
    documents = tuple(dict.fromkeys(
        [pair.document_id for pair in selected.resolved_targets]
        + [doc for missing in selected.missing_requirements if missing.reason == "missing_section"
           for doc in missing.document_ids]
    ))
    if not documents:
        return selected, ScopeProbe(stop_reason="no_resolved_filings"), {}
    # Give each filing the same ceiling. Preserve most of the scan allowance
    # for normal discovery in the locations that survive the probe.
    per_page = min(_PROBE_HITS, max_chunks // (2 * len(documents)))
    if not per_page or max_pages < 2 * len(documents):
        return selected, ScopeProbe(stop_reason="probe_allowance"), {}

    question_terms = _section_query_terms(intent.question, "", "", intent.companies)
    focus = QuestionFocus.from_question(intent.question, spec.phrases, intent.companies)
    phrase_tokens = tokenize(" ".join(spec.phrases))
    hybrid = getattr(corpus, "retrieval_mode", "lexical") == "hybrid"
    rerank = bool(getattr(getattr(corpus, "retrieval", None), "rerank", False))
    expired = {"_expired": lambda: clock() >= deadline} if rerank else {}
    if hybrid:
        from evidenceroute.research.rlm.retrieval_runtime import requirement_query, retrieval_queries

        queries = retrieval_queries(plan, spec) or (intent.question[:MAX_QUERY_CHARS],)
        query = queries[0]
        indexed_query = queries[1] if len(queries) > 1 and not rerank else query
    else:
        query = " ".join(dict.fromkeys((*phrase_tokens, *question_terms)))[:MAX_QUERY_CHARS]
        indexed_query = " ".join(dict.fromkeys(phrase_tokens))[:MAX_QUERY_CHARS] or query
    if not query:
        return selected, ScopeProbe(stop_reason="no_query_terms"), {}
    pages = chunks = metadata_reads = 0
    stop_reason = None
    diagnostics = []
    seeds = {}
    proposals = []
    for document in documents:
        if clock() >= deadline:
            stop_reason = "deadline"
            break
        document_query = query
        if hybrid:
            local = next((slot for slot in information if slot.requirement.effective_scope == "source_local"
                          and any(pair.document_id == document for pair in slot.locations)), None)
            if local is not None:
                document_query = requirement_query(local.requirement)[:MAX_QUERY_CHARS]
        available = {row.section_id for row in corpus.list_sections(document, limit=MAX_METADATA_ROWS).items}
        metadata_reads += 1
        suggested = available.intersection(intent.section_ids)
        by_section: dict[str, list[RetrievalResult]] = {}
        for section_ids in (suggested, available - suggested):
            if not section_ids:
                continue
            if clock() >= deadline:
                stop_reason = "deadline"
                break
            try:
                page = corpus.search_chunks(
                    document_query, filters=ChunkFilter(document_ids=(document,), section_ids=tuple(sorted(section_ids))),
                    limit=per_page, **expired,
                )
            except RetrievalDeadline:
                stop_reason = "deadline"
                break
            pages += 1
            chunks += len(page.items)
            for hit in page.items:
                by_section.setdefault(hit.chunk.section_id, []).append(hit)
        if stop_reason:
            break
        scores = {section: hits[0].score for section, hits in by_section.items()}
        _, _, proposed_terms = _rank_probe_passages(
            [hit for section in suggested for hit in by_section.get(section, ())], focus, set(focus.phrases),
            corpus=corpus, query=document_query,
        )
        if rerank:
            best_proposed = max((scores[section] for section in suggested if section in scores), default=float("-inf"))
        else:
            best_proposed = max((scores.get(section, 0) for section in suggested), default=0)
        # Refine both contenders before admitting a section. Keep two coarse pages
        # per remaining filing available even when a refinement fills its page.
        remaining = len(documents) - metadata_reads
        contenders = [
            section for section, hits in by_section.items()
            if section not in suggested and (rerank or scores[section] >= best_proposed * 0.65)
            and (hybrid or complementary_terms(set().union(*(focus.terms_in(hit.chunk.text) for hit in hits)), proposed_terms))
        ]
        for section in sorted(contenders, key=lambda section: -scores[section])[:2]:
            room = max_chunks - chunks - 2 * per_page * remaining
            if room <= 0 or pages + 2 * remaining >= max_pages:
                break
            if clock() >= deadline:
                stop_reason = "deadline"
                break
            try:
                page = corpus.search_chunks(
                    indexed_query, filters=ChunkFilter(document_ids=(document,), section_ids=(section,)),
                    limit=min(_PROBE_HITS, room), **expired,
                )
            except RetrievalDeadline:
                stop_reason = "deadline"
                break
            pages += 1
            chunks += len(page.items)
            seen = {hit.chunk.chunk_id for hit in by_section[section]}
            by_section[section].extend(hit for hit in page.items if hit.chunk.chunk_id not in seen)
            if rerank and page.items:
                scores[section] = max(scores[section], page.items[0].score)
        for section, hits in by_section.items():
            pair = SectionTarget(document, section)
            terms = set().union(*(focus.terms_in(hit.chunk.text) for hit in hits))
            novel = complementary_terms(terms, proposed_terms)
            score = scores[section]
            candidates, passage_rank, direct_terms = _rank_probe_passages(
                hits, focus, novel, retain_semantic=getattr(corpus, "retrieval_mode", "lexical") == "hybrid",
                corpus=corpus, query=indexed_query, expired=expired.get("_expired"),
            )
            reason = "suggested" if section in suggested else "weak_or_redundant"
            semantic_support = any(getattr(candidate, "semantic", False) for candidate in candidates)
            admissible = (
                bool(direct_terms) or (semantic_support and score >= best_proposed)
                if rerank else (direct_terms or semantic_support) and score >= best_proposed * 0.65
            )
            if section not in suggested and admissible:
                reason = "partition_allowance"
                priority = ((score, *passage_rank, len(direct_terms)) if rerank else
                            (*passage_rank, len(direct_terms), score / max(best_proposed, 1)))
                proposals.append((priority, pair))
            if candidates:
                seeds[pair] = candidates
            diagnostics.append(SectionProbe(pair, round(score, 4), tuple(sorted(terms)), tuple(sorted(novel)), reason,
                                            tuple(sorted(direct_terms))))

    chosen = {}
    for _, pair in sorted(proposals, key=lambda row: (tuple(-value for value in row[0]),
                                                      row[1].document_id, row[1].section_id)):
        if clock() >= deadline:
            stop_reason = "deadline"
            break
        if pair.document_id in chosen:
            continue
        candidate = resolve_research_plan(intent, corpus, additional_locations=(*chosen.values(), pair))
        if fits(primary_plan, candidate):
            selected = candidate
            chosen[pair.document_id] = pair
    admitted = set(selected.resolved_targets)
    rows = tuple(replace(row, decision="selected" if row.pair in chosen.values() else
                         "other_location_selected" if row.decision == "partition_allowance"
                         and row.pair.document_id in chosen else row.decision) for row in diagnostics)
    return selected, ScopeProbe(rows, pages, chunks, stop_reason, metadata_reads), {
        pair: candidates for pair, candidates in seeds.items() if pair in admitted
    }


def normalize_scope_phrase(text: str) -> str:
    return _singularize(_PLURAL_IES.sub(r"\1y", _normalize(text)))


def _matches(text: str, phrases: tuple[str, ...]) -> set[str]:
    normalized = f" {normalize_scope_phrase(text)} "
    return {phrase for phrase in phrases if f" {phrase} " in normalized}


def _rank_probe_passages(hits: list[RetrievalResult], focus: QuestionFocus, novel: set[str], *,
                         retain_semantic: bool = False, corpus=None, query: str = "", expired=None) -> tuple[
    tuple[Candidate, ...], tuple[int, int, int], set[str],
]:
    ranked = []
    best = (0, 0, 0)
    direct_terms = set()
    for hit in hits:
        options = []
        for span, (start, end) in passage_spans(hit.chunk.text).items():
            text = hit.chunk.text[start:end]
            rank = focus.rank(text)
            if not rank[0]:
                continue
            additional = focus.terms_in(text) & novel
            if additional and rank[0] >= 2:
                direct_terms.update(additional)
                best = max(best, rank)
            options.append(((bool(additional and rank[0] >= 2), *rank), span))
        score = (corpus.retrieval_score_for(query, hit.chunk.chunk_id)
                 if getattr(corpus, "passage_scorer", None) is not None else None)
        ranks = corpus.retrieval_ranks_for(query, hit.chunk.chunk_id) if score is not None else ()
        if not options and retain_semantic:
            try:
                window = evidence_window(corpus, hit.chunk, query=query or " ".join(focus.phrases), expired=expired)
            except RetrievalDeadline:
                continue
            if window:
                ranked.append(((0, 0, 0), hit.score, Candidate(
                    hit.chunk.chunk_id, (), window, semantic=True, ranks=ranks, rerank_score=score,
                )))
        if options:
            options.sort(key=lambda row: row[0], reverse=True)
            ranked.append((options[0][0], hit.score, Candidate(
                hit.chunk.chunk_id, tuple(sorted(focus.terms_in(hit.chunk.text))), tuple(span for _, span in options[:4]),
                ranks=ranks, rerank_score=score,
            )))
    if any(row[2].rerank_score is not None for row in ranked):
        direct = max((row for row in ranked if row[0][0]), key=lambda row: row[:2], default=None)
        ranked.sort(key=lambda row: candidate_order(row[2]))
        if direct is not None and ranked[0] != direct:
            ranked.remove(direct)
            ranked.insert(1, direct)
        return tuple(candidate for _, _, candidate in ranked), best, direct_terms
    ranked.sort(key=lambda row: (row[0], row[1]), reverse=True)
    return tuple(candidate for _, _, candidate in ranked), best, direct_terms
