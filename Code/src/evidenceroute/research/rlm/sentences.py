"""Sentence spans for published Markdown lines.

A citation marker belongs to the sentence it follows. A period does not end a sentence after a common
abbreviation (Inc., Corp., U.S., approx.), inside a number ($2.2 billion, 3.1 percent), or before a lowercase
word ("fiscal 2024. and ...").
"""

from __future__ import annotations

import re

_BOUNDARY = re.compile(r"([.!?][\"”’')\]]*)((?:[ \t]*\[chunk:[^\[\]\s]+\])*)([ \t]+)")
_ABBREVIATIONS = {
    "inc", "corp", "co", "ltd", "llc", "plc", "no", "nos", "approx", "vs", "mr", "mrs", "ms", "dr", "st", "jr", "sr",
    "e.g", "i.e", "u.s", "u.k", "u.s.a", "fig", "est", "dept", "intl",
}
_DOTTED = re.compile(r"^(?:[a-z]\.)+[a-z]$")
_OPENERS = "*_\"“‘'([#"
_BULLET = re.compile(r"^[ \t]*(?:[-*•][ \t]+|\d{1,2}[.)][ \t]+|>[ \t]*)?")


def _after_abbreviation(text: str, end_of_period: int) -> bool:
    token = re.search(r"(\S+)$", text[:end_of_period])
    if not token:
        return False
    word = token.group(1).rstrip(".!?").lstrip("([\"'“*_").lower()
    return word in _ABBREVIATIONS or bool(_DOTTED.match(word))


def sentence_spans(line: str) -> list[tuple[int, int]]:
    """(start, end) of each sentence in one line, markers included, bullet prefix excluded."""

    start = _BULLET.match(line).end()
    spans: list[tuple[int, int]] = []
    for match in _BOUNDARY.finditer(line, start):
        end = match.end(2)
        following = line[match.end(3):match.end(3) + 1 + 6]
        skipped = following.lstrip(_OPENERS)
        nxt = skipped[:1]
        if match.group(1)[0] == "." and not match.group(2) and _after_abbreviation(line, match.start(1) + 1):
            continue
        if nxt and nxt.islower():
            continue
        if match.start() < start:
            continue
        if end > start:
            spans.append((start, end))
        start = match.end(3)
    tail = line.rstrip()
    if len(tail) > start:
        spans.append((start, len(tail)))
    return spans


def split_sentences(line: str) -> list[str]:
    return [line[start:end] for start, end in sentence_spans(line)]
