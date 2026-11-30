"""Host-selected reads for a missing operand or complementary location."""

from __future__ import annotations

from dataclasses import dataclass
import re
from collections.abc import Callable
from typing import Literal

from evidenceroute.research.rlm.adaptive_scope import QuestionFocus, complementary_terms, normalize_scope_phrase
from evidenceroute.research.rlm.coverage import SectionTarget
from evidenceroute.research.rlm.discovery import Candidate
from evidenceroute.research.rlm.environment import CorpusEnvironment
from evidenceroute.research.rlm.findings import Finding
from evidenceroute.research.rlm.obligations import InformationSlot, slot_id, text_has_period
from evidenceroute.research.rlm.retrieval_runtime import (
    RetrievalConfigurationError, RetrievalDeadline, RetrievalOperationLimit,
    bounded_evidence_window, evidence_window, passage_embedder, requirement_query,
)
from evidenceroute.research.rlm.spans import passage_spans
from evidenceroute.research.rlm.synthesis import SourceOperand, distinct_operand_support


@dataclass(frozen=True)
class RecoveryRead:
    pair: SectionTarget
    reason: Literal["missing_source", "complementary_evidence", "missing_information", "claim_support"]
    chunk_id: str | None = None
    spans: tuple[str, ...] = ()
    offset: int = 0
    page_size: int = 1

    @property
    def tool(self) -> str:
        return "get_spans" if self.chunk_id is not None else "read_chunks"

    @property
    def arguments(self) -> dict:
        if self.chunk_id is not None:
            return {"chunk_id": self.chunk_id, "span_ids": list(self.spans)}
        return {"document_id": self.pair.document_id, "section_id": self.pair.section_id, "limit": self.page_size,
                "offset": self.offset}


def supports_operand(finding: Finding, operand: SourceOperand) -> bool:
    source = finding.evidence[0].source
    return (
        (source.ticker, source.fiscal_year) == (operand.ticker, operand.filing_year)
        and operand.section_id in (None, source.section_id)
        and (operand.period_text is None or any(text_has_period(operand.period_text, item.quote) for item in finding.evidence))
    )


def topical_findings(findings: tuple[Finding, ...], operand: SourceOperand, focus: QuestionFocus) -> tuple[Finding, ...]:
    return tuple(finding for finding in findings if supports_operand(finding, operand)
                 and (not focus.phrases or any(focus.rank(item.quote)[0] >= 2 for item in finding.evidence)))


def evidence_ready(
    question: str, companies: tuple[str, ...], sources: tuple[tuple[SourceOperand, tuple[SectionTarget, ...]], ...],
    findings: tuple[Finding, ...], phrases: tuple[str, ...], focus: dict[SectionTarget, tuple[str, ...]],
    *, assessed: bool = False,
) -> bool:
    """Check responsive evidence per source, with a narrower fallback for unassessed captures."""
    if not sources or not phrases or (not assessed and re.search(
        r"\b(?:all|every|list|enumerate|why|caus\w*)\b|[;?].+|\band\s+(?:what|how|whether|why)\b",
        question.strip(), re.I,
    )):
        return False
    question_focus = QuestionFocus.from_question(question, phrases, companies)
    matched_findings = {}
    for operand, pairs in sources:
        supported = [finding for finding in topical_findings(findings, operand, question_focus)
                     if finding.analysis_status == "analyzed" and not finding.conflict]
        responsive = [item.quote for finding in supported for item in finding.evidence if question_focus.rank(item.quote)[0] >= 2]
        if not responsive or (not assessed and not any(
            (role == 3 or overlap > 0) for role, overlap, _ in map(question_focus.rank, responsive)
        )):
            return False
        matched = set().union(*(question_focus.terms_in(quote) for quote in responsive))
        if any(complementary_terms(set(focus.get(pair, ())), matched) for pair in pairs):
            return False
        matched_findings[operand] = {finding.finding_id for finding in supported}
    return distinct_operand_support(tuple(operand for operand, _ in sources), matched_findings)


def information_read(
    corpus: CorpusEnvironment, slots: tuple[InformationSlot, ...], partitions: tuple[SectionTarget, ...],
    candidates: dict[SectionTarget, tuple[Candidate, ...]], seen: dict[str, set[str]],
    *, delivered_text: set[tuple[str, str, str]] | None = None,
    attempted: set[tuple[str, str]] | None = None, prioritize_requirements: bool = False,
    page_cursors: dict | None = None, scan_unread: bool = True,
) -> RecoveryRead | None:
    """Rank exact excerpts per requirement, keeping adjacent spans for antecedents and units."""
    best = None
    attempted = attempted or set()
    for pair in partitions:
        requirements = tuple(slot for slot in slots if pair in slot.locations)
        if not requirements:
            continue
        for hit in candidates.get(pair, ()):
            chunk = corpus.get_chunk(hit.chunk_id)
            if (chunk.document_id, chunk.section_id) != (pair.document_id, pair.section_id):
                continue
            spans = tuple(passage_spans(chunk.text).items())
            known = set(seen.get(hit.chunk_id, set()))
            known.update(span for chunk_id, span in attempted if chunk_id == hit.chunk_id)
            if delivered_text:
                known.update(span for span, bounds in spans
                             if (pair.document_id, pair.section_id, chunk.text[slice(*bounds)]) in delivered_text)
            for index, (span, (start, end)) in enumerate(spans):
                windows = [(span,)]
                if index and spans[index][1][0] - spans[index - 1][1][1] <= 8:
                    windows.append((spans[index - 1][0], span))
                if index + 1 < len(spans) and spans[index + 1][1][0] - end <= 8:
                    windows.append((span, spans[index + 1][0]))
                for locators in windows:
                    if all((hit.chunk_id, item) in attempted or item in known for item in locators):
                        continue
                    first = next(bounds for key, bounds in spans if key == locators[0])
                    last = next(bounds for key, bounds in spans if key == locators[-1])
                    text = chunk.text[first[0]:last[1]]
                    ranks = [slot.rank(text, chunk.fiscal_year) for slot in requirements]
                    direct = [rank for rank in ranks if rank[0]]
                    semantic = [match for match in hit.queries
                                if match.method in {"semantic", "ranking"}
                                and any(match.dependency_id == slot_id(slot) or match.dependency_id is None
                                        and match.query == requirement_query(slot.requirement) for slot in requirements)
                                and set(locators) <= set(match.span_ids)]
                    if not (direct or semantic):
                        continue
                    primary = chunk.text[start:end].lstrip()
                    needs_context = primary[:1] in "([\"“" or bool(
                        re.match(r"(?:which|that|this|these|those|it|the (?:increase|decrease|change|decline|reduction|growth))\b", primary, re.I)
                    )
                    # One strong requirement match outranks a passage that only touches several loosely.
                    # Keep the adjacent span when the selected sentence depends on it for its antecedent.
                    priority = (bool(direct), max(direct or ranks), bool(semantic), len(direct),
                                int(needs_context and len(locators) > 1),
                                -int(needs_context and len(locators) == 1), -len(locators))
                    relevance = _relevance(hit) if getattr(corpus, "passage_scorer", None) is not None else ()
                    if prioritize_requirements:
                        priority = (len(direct), *priority, *relevance)
                    else:
                        priority = (*relevance, *priority)
                    if best is None or priority > best[0]:
                        best = priority, RecoveryRead(pair, "missing_information", chunk.chunk_id, locators)
        if best is None and scan_unread:
            unread = _unread_requirement_read(corpus, pair, requirements, seen, attempted, page_cursors)
            if unread is not None:
                best = (1,), unread
    return best[1] if best else None


def _unread_requirement_read(corpus, pair, slots, seen, attempted, page_cursors=None):
    """Score unread passage windows, continuing at the next page when the cursor says so."""
    from evidenceroute.research.rlm.environment import MAX_CHUNK_ROWS
    from evidenceroute.research.rlm.spans import passage_spans

    if page_cursors is not None and page_cursors.get(pair, 0) < 0:
        return None
    offset = 0 if page_cursors is None else page_cursors.get(pair, 0)
    page = corpus.read_chunks(pair.document_id, pair.section_id, offset=offset, limit=MAX_CHUNK_ROWS)
    best = None
    for chunk in page.items:
        bounds = list(passage_spans(chunk.text).items())
        if not bounds:
            continue
        known = set(seen.get(chunk.chunk_id, ()))
        known.update(span for chunk_id, span in attempted if chunk_id == chunk.chunk_id)
        for index, (span, (start, end)) in enumerate(bounds):
            if span in known:
                continue
            text = chunk.text[start:end]
            window = [span]
            scored = text
            if index:
                previous, (previous_start, _) = bounds[index - 1]
                if previous not in known:
                    window.insert(0, previous)
                    scored = chunk.text[previous_start:end]
            rank = max(slot.rank(scored, chunk.fiscal_year) for slot in slots)
            if rank[0] <= 0:
                continue
            if best is None or rank > best[0]:
                best = rank, RecoveryRead(pair, "missing_information", chunk.chunk_id, tuple(window))
    if page_cursors is not None and best is None:
        page_cursors[pair] = page.next_offset if page.next_offset is not None else -1
    return best[1] if best else None


def focused_semantic_read(
    corpus: CorpusEnvironment, slots: tuple[InformationSlot, ...], partitions: tuple[SectionTarget, ...],
    seen: dict[str, set[str]], *, delivered_text: set[tuple[str, str, str]] | None = None,
    attempted: set[tuple[str, str]] | None = None, expired: Callable[[], bool] | None = None,
) -> RecoveryRead | None:
    """Search one unresolved requirement in each of its own locations."""
    if getattr(corpus, "retrieval_mode", "lexical") != "hybrid":
        return None
    from evidenceroute.retrieval import ChunkFilter

    attempted = attempted or set()
    delivered_text = delivered_text or set()
    authorized = set(partitions)
    rerank = bool(getattr(getattr(corpus, "retrieval", None), "rerank", False))
    deadline_args = {"_expired": expired} if rerank and expired is not None else {}
    embedder = passage_embedder(corpus)
    for slot in slots:
        query = requirement_query(slot.requirement)
        for pair in slot.locations:
            if pair not in authorized:
                continue
            try:
                page = corpus.search_chunks(
                    query, filters=ChunkFilter(document_ids=(pair.document_id,), section_ids=(pair.section_id,)),
                    limit=4, **deadline_args,
                )
            except (RetrievalDeadline, RetrievalOperationLimit):
                return None
            except RetrievalConfigurationError:
                if rerank:
                    raise
                return None
            hits = page.items
            if rerank:
                hits = sorted(hits, key=lambda hit: not slot.rank(hit.chunk.text, hit.chunk.fiscal_year)[0])
            for hit in hits:
                chunk = hit.chunk
                if (chunk.document_id, chunk.section_id) != (pair.document_id, pair.section_id):
                    continue
                spans = passage_spans(chunk.text)
                if rerank:
                    known = {
                        span for span, bounds in spans.items()
                        if (chunk.chunk_id, span) in attempted or span in seen.get(chunk.chunk_id, ())
                        or (pair.document_id, pair.section_id, chunk.text[slice(*bounds)]) in delivered_text
                    }
                    if len(known) == len(spans):
                        continue
                    try:
                        window = evidence_window(
                            corpus, chunk, query=query, expired=expired, seen=known,
                            matches_requirement=lambda text: bool(slot.rank(text, chunk.fiscal_year)[0]),
                        )
                    except RetrievalDeadline:
                        return None
                else:
                    window = bounded_evidence_window(chunk.text, query=query, embedder=embedder)
                if not window or all(
                    (chunk.chunk_id, span) in attempted or span in seen.get(chunk.chunk_id, set()) for span in window
                ):
                    continue
                if all((pair.document_id, pair.section_id, chunk.text[slice(*spans[span])]) in delivered_text
                       for span in window):
                    continue
                return RecoveryRead(pair, "missing_information", chunk.chunk_id, window)
    return None


def _relevance(hit: Candidate) -> tuple[bool, float, int]:
    return (hit.rerank_score is not None,
            hit.rerank_score if hit.rerank_score is not None else 0.0,
            -dict(hit.ranks).get("fused", 10**9))


def choose_recovery(
    corpus: CorpusEnvironment, sources: tuple[tuple[SourceOperand, tuple[SectionTarget, ...]], ...],
    candidates: dict[SectionTarget, tuple[Candidate, ...]], optional: set[SectionTarget],
    findings: tuple[Finding, ...], direct_spans: dict[str, set[str]], untried: set[SectionTarget],
    *, urgent: bool, phrases: tuple[str, ...], attempted_chunks: set[str], question: str = "",
    focus: dict[SectionTarget, tuple[str, ...]] | None = None,
    delivered_text: set[tuple[str, str, str]] | None = None,
    attempted_spans: set[tuple[str, str]] | None = None,
) -> RecoveryRead | None:
    """Consider missing obligations first. Every offered span comes from an authorized candidate."""
    question_focus = QuestionFocus.from_question(question, phrases)
    focus = focus or {}
    delivered_text = delivered_text or set()
    attempted_spans = attempted_spans or set()

    def passage_rank(text: str, *, missing_source: bool) -> tuple[int, int, int, int]:
        role, overlap, specificity = question_focus.rank(text)
        # For a missing source, prefer a passage that ties multiple discovery
        # cues together over a mention that repeats the issuer or subject name.
        cues = len(complementary_terms(question_focus.terms_in(text), set())) if missing_source else 0
        return role, cues, overlap, specificity

    complementary = None
    fallback = None
    missing = False
    for operand, pairs in sources:
        supported = topical_findings(findings, operand, question_focus)
        missing |= not supported
        covered = set().union(*(question_focus.terms_in(item.quote) for finding in supported for item in finding.evidence
                               if question_focus.rank(item.quote)[0] >= 2))
        if not supported and not urgent and all(pair in untried or pair in optional for pair in pairs):
            continue
        choices = []
        for pair in pairs:
            # A filing can be represented while a ranked complementary cue is still uncovered.
            expected = set(map(normalize_scope_phrase, focus.get(pair, ())))
            if supported and pair not in optional:
                continue
            remaining = complementary_terms(expected or set(question_focus.phrases), covered)
            if supported and not remaining:
                continue
            for hit in candidates.get(pair, ()):
                semantic_hit = bool(getattr(hit, "semantic", False))
                query_windows = tuple(span for match in hit.queries for span in match.span_ids)
                spans = tuple(span for span in dict.fromkeys((*hit.matching_span_ids, *query_windows))
                              if span not in direct_spans.get(hit.chunk_id, ())
                              and (hit.chunk_id, span) not in attempted_spans)
                if not spans:
                    continue
                chunk = corpus.get_chunk(hit.chunk_id)
                if (chunk.document_id, chunk.section_id) != (pair.document_id, pair.section_id):
                    continue
                offsets = passage_spans(chunk.text)
                excerpts = {}
                for span in spans:
                    if span in offsets:
                        text = chunk.text[slice(*offsets[span])]
                        if ((pair.document_id, pair.section_id, text) not in delivered_text
                                and (question_focus.rank(text)[0] or semantic_hit)):
                            excerpts[span] = text
                if not excerpts:
                    continue
                anchored = tuple(span for span, text in excerpts.items()
                                 if operand.period_text and text_has_period(operand.period_text, text))
                novel = tuple(span for span, text in excerpts.items() if question_focus.rank(text)[0] >= 2
                              and question_focus.terms_in(text) & remaining)
                if supported and not novel:
                    continue
                reason = "complementary_evidence" if supported else "missing_source"
                pool = novel if supported else tuple(excerpts)
                ranked = tuple(sorted(pool, key=lambda span: (
                    span in anchored, span in novel, passage_rank(excerpts[span], missing_source=not supported),
                ), reverse=True)[:2])
                if supported and operand.period_text and not anchored:
                    continue
                priority = (bool(anchored), bool(expected and novel),
                            passage_rank(excerpts[ranked[0]], missing_source=not supported))
                if getattr(corpus, "passage_scorer", None) is not None:
                    priority = (*priority[:2], *_relevance(hit), priority[-1])
                    # Keep the selected canonical window together when its leading
                    # excerpt meets the operand's period and coverage constraints.
                    if hit.rerank_score is not None and not supported and not operand.period_text:
                        ranked = tuple(excerpts)[:3]
                choices.append((priority, RecoveryRead(pair, reason, hit.chunk_id, ranked)))
        if choices:
            _, best = max(choices, key=lambda choice: choice[0])
            if not supported:
                return best
            if complementary is None:
                complementary = best
        elif not supported and urgent and fallback is None:
            seen = attempted_chunks | direct_spans.keys()
            for pair in pairs:
                offset = corpus.first_unread_chunk_offset(pair.document_id, pair.section_id, seen)
                if offset is not None:
                    fallback = RecoveryRead(pair, "missing_source", offset=offset)
                    break
    return fallback if missing else complementary
