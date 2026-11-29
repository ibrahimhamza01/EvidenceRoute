"""Host-selected reads for a missing operand or complementary location."""

from __future__ import annotations

from dataclasses import dataclass
import re
from typing import Literal

from evidenceroute.research.rlm.adaptive_scope import QuestionFocus, complementary_terms
from evidenceroute.research.rlm.coverage import SectionTarget
from evidenceroute.research.rlm.discovery import Candidate
from evidenceroute.research.rlm.environment import CorpusEnvironment
from evidenceroute.research.rlm.findings import Finding
from evidenceroute.research.rlm.spans import passage_spans
from evidenceroute.research.rlm.synthesis import SourceOperand, distinct_operand_support


@dataclass(frozen=True)
class RecoveryRead:
    pair: SectionTarget
    reason: Literal["missing_source", "complementary_evidence"]
    chunk_id: str | None = None
    spans: tuple[str, ...] = ()
    offset: int = 0

    @property
    def tool(self) -> str:
        return "get_spans" if self.chunk_id is not None else "read_chunks"

    @property
    def arguments(self) -> dict:
        if self.chunk_id is not None:
            return {"chunk_id": self.chunk_id, "span_ids": list(self.spans)}
        return {"document_id": self.pair.document_id, "section_id": self.pair.section_id, "limit": 1,
                "offset": self.offset}

    def accepts(self, name: str, arguments: dict) -> bool:
        if name != self.tool:
            return False
        if self.chunk_id is None:
            return {"limit": 1, "offset": 0, **arguments} == self.arguments
        spans = arguments.get("span_ids")
        return (arguments.keys() == {"chunk_id", "span_ids"} and arguments["chunk_id"] == self.chunk_id
                and isinstance(spans, list) and len(spans) == len(self.spans)
                and all(isinstance(span, str) for span in spans) and set(spans) == set(self.spans))

    def schema(self, original: dict) -> dict:
        if self.chunk_id is not None:
            properties = {
                "chunk_id": {"type": "string", "enum": [self.chunk_id]},
                "span_ids": {"type": "array", "items": {"type": "string", "enum": list(self.spans)},
                             "minItems": len(self.spans), "maxItems": len(self.spans), "uniqueItems": True},
            }
        else:
            properties = {
                "document_id": {"type": "string", "enum": [self.pair.document_id]},
                "section_id": {"type": "string", "enum": [self.pair.section_id]},
                "limit": {"type": "integer", "enum": [1]},
                "offset": {"type": "integer", "enum": [self.offset]},
            }
        return {**original, "input_schema": {"type": "object", "properties": properties,
                                             "required": list(properties), "additionalProperties": False}}


def supports_operand(finding: Finding, operand: SourceOperand) -> bool:
    source = finding.evidence[0].source
    return (
        (source.ticker, source.fiscal_year) == (operand.ticker, operand.filing_year)
        and operand.section_id in (None, source.section_id)
        and (operand.period_text is None or any(operand.period_text in item.quote for item in finding.evidence))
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


def choose_recovery(
    corpus: CorpusEnvironment, sources: tuple[tuple[SourceOperand, tuple[SectionTarget, ...]], ...],
    candidates: dict[SectionTarget, tuple[Candidate, ...]], optional: set[SectionTarget],
    findings: tuple[Finding, ...], direct_spans: dict[str, set[str]], untried: set[SectionTarget],
    *, urgent: bool, phrases: tuple[str, ...], attempted_chunks: set[str], question: str = "",
    focus: dict[SectionTarget, tuple[str, ...]] | None = None,
    delivered_text: set[tuple[str, str, str]] | None = None,
) -> RecoveryRead | None:
    """Consider missing obligations first. Every offered span comes from an authorized candidate."""
    question_focus = QuestionFocus.from_question(question, phrases)
    focus = focus or {}
    delivered_text = delivered_text or set()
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
            expected = set(focus.get(pair, ()))
            if supported and pair not in optional:
                continue
            remaining = complementary_terms(expected or set(question_focus.phrases), covered)
            if supported and not remaining:
                continue
            for hit in candidates.get(pair, ()):
                if hit.chunk_id in attempted_chunks:
                    continue
                spans = tuple(span for span in hit.matching_span_ids if span not in direct_spans.get(hit.chunk_id, ()))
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
                                and question_focus.rank(text)[0]):
                            excerpts[span] = text
                if not excerpts:
                    continue
                anchored = tuple(span for span, text in excerpts.items() if operand.period_text and operand.period_text in text)
                novel = tuple(span for span, text in excerpts.items() if question_focus.rank(text)[0] >= 2
                              and question_focus.terms_in(text) & remaining)
                if supported and not novel:
                    continue
                reason = "complementary_evidence" if supported else "missing_source"
                pool = novel if supported else tuple(excerpts)
                ranked = tuple(sorted(pool, key=lambda span: (
                    span in anchored, span in novel, question_focus.rank(excerpts[span]),
                ), reverse=True)[:2])
                if supported and operand.period_text and not anchored:
                    continue
                priority = (bool(anchored), bool(expected and novel), question_focus.rank(excerpts[ranked[0]]))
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
