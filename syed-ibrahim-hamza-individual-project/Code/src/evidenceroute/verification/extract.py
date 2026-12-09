"""Split a generated answer into factual claims without changing it.

Units are sentences (prose and bullets) and Markdown table data rows. Citation rule (strict): a
``[chunk:ID]`` marker belongs to the sentence it follows, as ``sentence_spans`` already assigns it. A sentence
without its own marker is uncited, even when another sentence on the same line is cited. A table row uses
the markers in that row; its header row is kept as context.

Skipped: headings, horizontal rules, code fences, table separators and header rows, bold labels, fixed
abstention and service messages, "**Coverage." run notes, "Insufficient evidence"/"Coverage:" notes with no
citation marker and no figure other than a year, lead-ins ending in ":" and fragments with fewer than
three words. A unit that contains a digit or a citation marker is never skipped as a lead-in, label or short
fragment.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

from evidenceroute.research.citations import CITATION_PATTERN, extract_citation_ids
from evidenceroute.research.pipeline import RETRIEVAL_ERROR_MESSAGE
from evidenceroute.research.rlm.sentences import sentence_spans
from evidenceroute.research.rlm.verify import PARTIAL_NOTE
from evidenceroute.research.standard_rag import ABSTENTION_MESSAGE, BUDGET_ERROR_MESSAGE, SERVICE_ERROR_MESSAGE
from evidenceroute.verification.schemas import Claim

FIXED_MESSAGES = (ABSTENTION_MESSAGE, BUDGET_ERROR_MESSAGE, SERVICE_ERROR_MESSAGE, RETRIEVAL_ERROR_MESSAGE)
RUN_NOTE_PREFIXES = ("**coverage.",)  # RLM run notes: always skipped
# Skipped only when the sentence has no citation marker and no figure other than a year after the prefix.
GUARDED_PREFIXES = ("insufficient evidence", "insufficient verified evidence", "coverage:")

_HEADING = re.compile(r"^\s*#{1,6}(?:\s|$)")
_RULE = re.compile(r"^\s*([-*_])(?:\s*\1){2,}\s*$")
_FENCE = re.compile(r"^\s*(?:```|~~~)")
_TABLE_SEPARATOR = re.compile(r"\|?(?:\s*:?-+:?\s*\|)+(?:\s*:?-+:?\s*)?")
_BULLET = re.compile(r"^\s*(?:[-*•+]|\d{1,2}[.)])\s+")
_BOLD_LABEL = re.compile(r"^\s*(\*\*|__)[^*_]+\1\s*:?\s*$")
_WORD = re.compile(r"[A-Za-z][A-Za-z'’-]{2,}")
_NUMBER = re.compile(r"\d+(?:[.,]\d+)*")


@dataclass(frozen=True)
class Segment:
    """One sentence, bullet sentence or table row of the answer, with why it is skipped (None = a claim)."""

    line: int
    start: int
    end: int
    kind: str
    raw_text: str
    context: str | None
    skip_reason: str | None


def _mask(line: str) -> str:
    """Hide the "(partially supported)" notes of saved RLM answers so they neither join nor pollute sentences.

    Current RLM answers no longer carry the note; saved answers from earlier runs still do.
    """
    return line.replace(PARTIAL_NOTE, " " * len(PARTIAL_NOTE))


def clean_text(text: str) -> str:
    """Claim text without citation markers or RLM notes, whitespace collapsed."""
    text = " ".join(CITATION_PATTERN.sub(" ", _mask(text)).split())
    return re.sub(r"\s+([.,;:!?])", r"\1", text)


def _row_text(line: str) -> str:
    cells = [cell.strip() for cell in clean_text(line).strip().strip("|").split("|")]
    return " | ".join(cell for cell in cells if cell)


def _has_figure(text: str) -> bool:
    """A number other than a bare year (1990-2039)."""
    return any(not (number.isdigit() and len(number) == 4 and 1990 <= int(number) <= 2039)
               for number in _NUMBER.findall(text))


def _skip_reason(raw: str, kind: str) -> str | None:
    text = _row_text(raw) if kind == "table_row" else clean_text(raw)
    if not text:
        return "empty"
    lowered = text.lower()
    if lowered in {" ".join(message.split()).lower() for message in FIXED_MESSAGES}:
        return "fixed_message"
    if raw.strip().lower().startswith(RUN_NOTE_PREFIXES):
        return "non_factual_note"
    prefix = next((item for item in GUARDED_PREFIXES if lowered.lstrip("*_ ").startswith(item)), None)
    if prefix and not CITATION_PATTERN.search(raw) and not _has_figure(lowered.lstrip("*_ ")[len(prefix):]):
        return "non_factual_note"
    if CITATION_PATTERN.search(raw) or any(char.isdigit() for char in text):
        return None
    if _BOLD_LABEL.match(text):
        return "label"
    if text.rstrip("*_ ").endswith(":"):
        return "lead_in"
    if len(_WORD.findall(text)) < 3:
        return "too_short"
    return None


def split_answer(answer: str) -> list[Segment]:
    """Every candidate unit of the answer, skipped ones included with a reason."""

    lines = answer.splitlines()
    segments: list[Segment] = []
    header: str | None = None
    in_fence = False
    for index, line in enumerate(lines):
        stripped = line.strip()
        if _FENCE.match(line):
            in_fence = not in_fence
            continue
        if in_fence or not stripped or _RULE.match(line):
            header = None
            continue
        if stripped.startswith("|"):
            if _TABLE_SEPARATOR.fullmatch(stripped):
                continue
            following = lines[index + 1].strip() if index + 1 < len(lines) else ""
            end = len(line.rstrip())
            if following.startswith("|") and _TABLE_SEPARATOR.fullmatch(following):
                header = _row_text(line)
                segments.append(Segment(index, 0, end, "table_row", line[:end], None, "table_header"))
                continue
            if not _row_text(line):
                continue
            segments.append(Segment(index, 0, end, "table_row", line[:end], header, _skip_reason(line, "table_row")))
            continue
        header = None
        if _HEADING.match(line):
            segments.append(Segment(index, 0, len(line.rstrip()), "sentence", line.rstrip(), None, "heading"))
            continue
        kind = "bullet" if _BULLET.match(line) else "sentence"
        for start, end in sentence_spans(_mask(line)):
            raw = line[start:end]
            segments.append(Segment(index, start, end, kind, raw, None, _skip_reason(raw, kind)))
    return segments


def extract_claims(answer: str) -> list[Claim]:
    """Factual claims in answer order. ``answer`` itself is never modified."""

    claims = []
    for segment in split_answer(answer):
        if segment.skip_reason is not None:
            continue
        ids = extract_citation_ids(segment.raw_text)
        text = _row_text(segment.raw_text) if segment.kind == "table_row" else clean_text(segment.raw_text)
        claims.append(Claim(
            claim_id=f"c{len(claims) + 1:03d}", text=text, raw_text=segment.raw_text, kind=segment.kind,
            line=segment.line, start=segment.start, end=segment.end, context=segment.context,
            chunk_ids=ids, citation_status="cited" if ids else "uncited",
        ))
    return claims
