"""Host-selected reads for a missing operand or complementary location."""

from __future__ import annotations

from dataclasses import dataclass
import re
from typing import Literal

from evidenceroute.research.rlm.adaptive_scope import _matches, normalize_scope_phrase
from evidenceroute.research.rlm.coverage import SectionTarget
from evidenceroute.research.rlm.discovery import Candidate, _section_query_terms
from evidenceroute.research.rlm.environment import CorpusEnvironment
from evidenceroute.research.rlm.findings import Finding
from evidenceroute.research.rlm.spans import passage_spans
from evidenceroute.research.rlm.synthesis import SourceOperand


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


def topical_findings(findings: tuple[Finding, ...], operand: SourceOperand, phrases: tuple[str, ...]) -> tuple[Finding, ...]:
    return tuple(finding for finding in findings if supports_operand(finding, operand)
                 and (not phrases or any(_matches(item.quote, phrases) for item in finding.evidence)))


def evidence_ready(
    question: str, companies: tuple[str, ...], sources: tuple[tuple[SourceOperand, tuple[SectionTarget, ...]], ...],
    findings: tuple[Finding, ...], phrases: tuple[str, ...], focus: dict[SectionTarget, tuple[str, ...]],
) -> bool:
    """Conservative lexical gate for moving to synthesis, with source requirements checked separately."""
    if not sources or not phrases or re.search(
        r"\b(?:all|every|list|enumerate|why|caus\w*)\b|[;?].+|\band\s+(?:what|how|whether|why)\b",
        question.strip(), re.I,
    ):
        return False
    if len({(operand.ticker, operand.filing_year) for operand, _ in sources}) != len(sources):
        # Multiple obligations can require distinct findings even when their excerpts overlap.
        return False
    phrase_words = set(" ".join(phrases).split())
    for operand, pairs in sources:
        terms = _section_query_terms(question, operand.section_id or "", "", companies)
        anchors = set(normalize_scope_phrase(" ".join(terms)).split()) & phrase_words
        excerpts = [item.quote for finding in topical_findings(findings, operand, phrases)
                    if finding.analysis_status == "analyzed" and not finding.conflict for item in finding.evidence]
        matched = set().union(*(_matches(quote, phrases) for quote in excerpts))
        if not anchors or not anchors <= set(" ".join(matched).split()):
            return False
        if any(set(focus.get(pair, ())) - matched for pair in pairs):
            return False
    return True


def choose_recovery(
    corpus: CorpusEnvironment, sources: tuple[tuple[SourceOperand, tuple[SectionTarget, ...]], ...],
    candidates: dict[SectionTarget, tuple[Candidate, ...]], optional: set[SectionTarget],
    findings: tuple[Finding, ...], direct_spans: dict[str, set[str]], untried: set[SectionTarget],
    *, urgent: bool, phrases: tuple[str, ...], attempted_chunks: set[str],
    focus: dict[SectionTarget, tuple[str, ...]] | None = None,
    delivered_text: set[tuple[str, str, str]] | None = None,
) -> RecoveryRead | None:
    """Consider missing obligations first. Every offered span comes from an authorized candidate."""
    phrases = tuple(dict.fromkeys(normalize_scope_phrase(phrase) for phrase in phrases))
    focus = focus or {}
    delivered_text = delivered_text or set()
    complementary = None
    fallback = None
    missing = False
    for operand, pairs in sources:
        supported = topical_findings(findings, operand, phrases)
        missing |= not supported
        covered = set().union(*(_matches(item.quote, phrases) for finding in supported for item in finding.evidence))
        if not supported and not urgent and all(pair in untried or pair in optional for pair in pairs):
            continue
        choices = []
        for pair in pairs:
            # A filing can be represented while a ranked complementary cue is still uncovered.
            expected = set(focus.get(pair, ()))
            if supported and pair not in optional:
                continue
            remaining = (expected or set(phrases)) - covered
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
                        if (pair.document_id, pair.section_id, text) not in delivered_text:
                            excerpts[span] = text
                if not excerpts:
                    continue
                anchored = tuple(span for span, text in excerpts.items() if operand.period_text and operand.period_text in text)
                novel = tuple(span for span, text in excerpts.items() if _matches(text, phrases) & remaining)
                if supported and not novel:
                    continue
                reason = "complementary_evidence" if supported else "missing_source"
                ranked = novel[:2] if supported else tuple(dict.fromkeys((*anchored, *novel, *excerpts)))[:2]
                priority = (bool(anchored), bool(expected and novel), pair in optional)
                choices.append((priority, RecoveryRead(pair, reason, hit.chunk_id, ranked)))
                if anchored or operand.period_text is None:
                    break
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
