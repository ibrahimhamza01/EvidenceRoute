"""Stable passage IDs based on exact character boundaries inside a canonical chunk."""

import re

_BOUNDARY = re.compile(r"(?<=[.!?])\s+|\n+")
_MAX_SPAN = 360
_PAGE_MARK = re.compile(r"(?:\d+\.?|table of contents(?:\s*\|[^\n]*)?)", re.I)


def passage_spans(text: str) -> dict[str, tuple[int, int]]:
    """Split on sentence-like boundaries, keeping source characters unchanged."""
    spans = {}
    start = 0
    boundaries = [(match.start(), match.end()) for match in _BOUNDARY.finditer(text)]
    for end, following in [*boundaries, (len(text), len(text))]:
        while start < end:
            if text[start].isspace():
                start += 1
                continue
            stop = min(end, start + _MAX_SPAN)
            if stop < end:
                space = text.rfind(" ", start, stop)
                if space > start:
                    stop = space
            trimmed = start + len(text[start:stop].rstrip())
            spans[f"{start}:{trimmed}"] = (start, trimmed)
            start = stop
        start = following
    return spans


def ends_sentence(text: str) -> bool:
    return text.rstrip().rstrip("\"'’”)]").endswith((".", "?", "!"))


def starts_continuation(text: str) -> bool:
    stripped = text.lstrip()
    return bool(stripped) and (stripped[0].islower() or stripped[0] in ",;)")


def continuation_spans(text: str, span: str) -> tuple[str, ...]:
    """Find a sentence tail in the same chunk, skipping page layout markers."""
    spans = passage_spans(text)
    following = False
    result = []
    for ident, (start, end) in spans.items():
        part = text[start:end]
        if ident == span:
            if ends_sentence(part):
                break
            following = True
            continue
        if not following or _PAGE_MARK.fullmatch(part):
            continue
        if not starts_continuation(part):
            break
        result.append(ident)
        if ends_sentence(part):
            break
    return tuple(result)
