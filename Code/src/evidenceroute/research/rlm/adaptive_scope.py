"""Bounded indexed probes for provisional filing sections."""

from __future__ import annotations

import re
from collections.abc import Callable
from dataclasses import dataclass, replace

from evidenceroute.research.rlm.coverage import SectionTarget
from evidenceroute.research.rlm.discovery import Candidate, DiscoverySpec, _normalize, _section_query_terms, _singularize
from evidenceroute.research.rlm.environment import MAX_METADATA_ROWS, MAX_QUERY_CHARS, CorpusEnvironment
from evidenceroute.research.rlm.planning import ResearchPlan, resolve_research_plan
from evidenceroute.research.rlm.spans import passage_spans
from evidenceroute.retrieval import ChunkFilter
from evidenceroute.retrieval.tokenization import tokenize


_PROBE_HITS = 8
_ISSUER = re.compile(r"\b(?:we|our|us)\b", re.I)
_COMPETITION = re.compile(r"\bcompet(?:itors?|ition|e[sd]?|ing)\b", re.I)
_PLURAL_IES = re.compile(r"\b([a-z]{2,})ies\b")


@dataclass(frozen=True)
class SectionProbe:
    pair: SectionTarget
    score: float
    matched_phrases: tuple[str, ...]
    complementary_phrases: tuple[str, ...]
    decision: str


@dataclass(frozen=True)
class ScopeProbe:
    sections: tuple[SectionProbe, ...] = ()
    pages: int = 0
    chunks: int = 0
    stop_reason: str | None = None
    metadata_reads: int = 0


def adapt_inferred_scope(
    plan: ResearchPlan, corpus: CorpusEnvironment, spec: DiscoverySpec, *,
    max_chunks: int, max_pages: int, deadline: float, clock: Callable[[], float],
    fits: Callable[[ResearchPlan, ResearchPlan], bool],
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
    phrases = tuple(dict.fromkeys(normalize_scope_phrase(phrase) for phrase in spec.phrases))
    phrase_tokens = tokenize(" ".join(spec.phrases))
    query = " ".join(dict.fromkeys((*phrase_tokens, *question_terms)))[:MAX_QUERY_CHARS]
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
        available = {row.section_id for row in corpus.list_sections(document, limit=MAX_METADATA_ROWS).items}
        metadata_reads += 1
        suggested = available.intersection(intent.section_ids)
        by_section: dict[str, list] = {}
        for section_ids in (suggested, available - suggested):
            if not section_ids:
                continue
            if clock() >= deadline:
                stop_reason = "deadline"
                break
            page = corpus.search_chunks(
                query, filters=ChunkFilter(document_ids=(document,), section_ids=tuple(sorted(section_ids))),
                limit=per_page,
            )
            pages += 1
            chunks += len(page.items)
            for hit in page.items:
                by_section.setdefault(hit.chunk.section_id, []).append(hit)
        if stop_reason:
            break
        proposed_terms = set()
        section_profiles = {}
        for section, hits in by_section.items():
            hits_with_phrases = [(hit, _matches(hit.chunk.text, phrases)) for hit in hits]
            terms = set().union(*(found for _, found in hits_with_phrases))
            section_profiles[section] = (hits_with_phrases, terms)
            if section in suggested:
                proposed_terms.update(terms)
        best_proposed = max((hits[0].score for section, hits in by_section.items() if section in suggested), default=0)
        for section, (hits, terms) in section_profiles.items():
            pair = SectionTarget(document, section)
            novel = terms - proposed_terms
            score = hits[0][0].score
            candidates = _rank_probe_passages(hits, phrases, novel, intent.question)
            reason = "suggested" if section in suggested else "weak_or_redundant"
            if section not in suggested and candidates and score >= best_proposed * 0.65 and novel:
                reason = "partition_allowance"
                # A strong comparable match with additional phrase coverage
                # leads. Repeated hits receive no extra weight.
                proposals.append((score / max(best_proposed, 1), len(novel), score, pair))
            if candidates:
                seeds[pair] = candidates
            diagnostics.append(SectionProbe(pair, round(score, 4), tuple(sorted(terms)), tuple(sorted(novel)), reason))

    chosen = {}
    for _, _, _, pair in sorted(proposals, key=lambda row: (-row[0], -row[1], -row[2],
                                                           row[3].document_id, row[3].section_id)):
        if clock() >= deadline:
            stop_reason = "deadline"
            break
        if pair.document_id in chosen:
            continue
        candidate = resolve_research_plan(intent, corpus, additional_locations=(*chosen.values(), pair))
        if fits(primary_plan, candidate):
            selected = candidate
            chosen[pair.document_id] = pair
    indexed_query = " ".join(dict.fromkeys(phrase_tokens))[:MAX_QUERY_CHARS] or query
    for row in diagnostics:
        if row.pair not in chosen.values() or pages >= max_pages or chunks >= max_chunks:
            continue
        if clock() >= deadline:
            stop_reason = "deadline"
            break
        pair = row.pair
        page = corpus.search_chunks(
            indexed_query, filters=ChunkFilter(document_ids=(pair.document_id,), section_ids=(pair.section_id,)),
            limit=min(_PROBE_HITS, max_chunks - chunks),
        )
        pages += 1
        chunks += len(page.items)
        ranked = _rank_probe_passages(
            [(hit, _matches(hit.chunk.text, phrases)) for hit in page.items],
            phrases, set(row.complementary_phrases), intent.question,
        )
        by_chunk = {hit.chunk_id: hit for hit in ranked}
        for hit in seeds[pair]:
            by_chunk.setdefault(hit.chunk_id, hit)
        seeds[pair] = tuple(by_chunk.values())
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


def _rank_probe_passages(hits, phrases: tuple[str, ...], novel: set[str], question: str) -> tuple[Candidate, ...]:
    ranked = []
    ask_about_competitors = bool(_COMPETITION.search(question))
    for hit, chunk_terms in hits:
        options = []
        for span, (start, end) in passage_spans(hit.chunk.text).items():
            text = hit.chunk.text[start:end]
            terms = _matches(text, phrases)
            if terms:
                direct = bool(_ISSUER.search(text)) and (ask_about_competitors or not _COMPETITION.search(text))
                rank = (bool(terms & novel), direct, max(len(term.split()) for term in terms), len(terms))
                options.append((rank, span))
        if options:
            options.sort(key=lambda row: row[0], reverse=True)
            ranked.append((options[0][0], hit.score, Candidate(
                hit.chunk.chunk_id, tuple(sorted(chunk_terms)), tuple(span for _, span in options[:4]),
            )))
    ranked.sort(key=lambda row: (row[0], row[1]), reverse=True)
    return tuple(candidate for _, _, candidate in ranked)
