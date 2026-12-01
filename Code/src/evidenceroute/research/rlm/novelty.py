"""Year-over-year wording checks for claims that say something is new.

A change claim is often an edit of an existing sentence ("could experience" became "have experienced"),
so a lexical match in the earlier filing does not make the claim wrong. Three outcomes are possible:
the earlier text is the same (duplicate), a close earlier version exists (modified), or none does (new).
"""

from __future__ import annotations

import re

CHANGE_CLAIM = re.compile(
    r"\b(?:new|newly|added|introduced|first time|emerged|expanded|no longer|removed|not present|absent)\b",
    re.IGNORECASE,
)
_NEGATED_CHANGE = re.compile(
    r"\b(?:no|not|nothing|without|never)\s+(?:\w+\s+)?(?:new|newly|added|introduced|expanded|removed)\b", re.IGNORECASE)
# Claims that wording did not change. Strict claims need the same text. Loose claims also allow a close edit.
_LOOSE = re.compile(
    r"\b(?:substantially|substantively|largely|essentially|virtually|nearly|mostly|broadly|materially|generally|"
    r"almost)\s+(?:identical|unchanged|the same|similar|consistent)\b"
    r"|\bsimilar\s+(?:language|wording|text|disclosures?)\b"
    r"|\bconsistent\s+(?:language|wording|text|disclosures?|across|between|throughout)\b"
    r"|\b(?:language|disclosures?|wording|text|risk factors?)\b[^.;]{0,60}\bremained\b"
    r"|\bremained\b[^.;]{0,40}\b(?:language|disclosures?|wording|text|risk factors?)\b",
    re.IGNORECASE,
)
_STRICT = re.compile(
    r"\bidentical\b|\bword[- ]for[- ]word\b|\bverbatim\b"
    r"|\bunchanged\s+(?:language|wording|text|disclosures?)\b|\bsame\s+(?:language|wording|text)\b",
    re.IGNORECASE,
)
DUPLICATE_THRESHOLD = 0.9
MODIFIED_THRESHOLD = 0.5
_SENTENCE = re.compile(r"(?<=[.!?])\s+(?=[A-Z0-9\"“(])")
_TOKEN = re.compile(r"\w+")
_STOP = {
    "that", "this", "with", "from", "have", "has", "had", "were", "was", "been", "their", "which", "would", "could",
    "about", "also", "into", "than", "then", "they", "them", "these", "those", "such", "other", "more", "some",
    "fiscal", "filing", "company", "report", "reported", "describes", "described", "added", "newly", "introduced",
}


def tokens(text: str) -> list[str]:
    return _TOKEN.findall(text.lower())


def sentences(text: str) -> list[str]:
    parts = (" ".join(part.split()) for part in _SENTENCE.split(text))
    return [part for part in parts if part]


def jaccard(left: str, right: str) -> float:
    a, b = set(tokens(left)), set(tokens(right))
    return len(a & b) / len(a | b) if a and b else 0.0


def _stems(words) -> set[str]:
    return {word[:5] for word in words}


def distinctive_sentence(claim: str, texts: list[str]) -> str | None:
    """The cited sentence that shares the most content words with the claim.

    A claim about wording ("identical language") may share no words with the text. The longest cited sentence
    is then used, so the check still compares real text.
    """

    wanted = _stems(token for token in tokens(claim) if len(token) >= 4 and token not in _STOP)
    best, best_score = None, 0.0
    longest = None
    for text in texts:
        for sentence in sentences(text):
            if len(sentence) < 40:
                continue
            if longest is None or len(sentence) > len(longest):
                longest = sentence
            words = tokens(sentence)
            overlap = len(wanted & _stems(words))
            score = overlap / (len(words) ** 0.5) if words else 0.0
            if score > best_score or (score == best_score and best is not None and len(sentence) > len(best)):
                best, best_score = sentence, score
    return best if best_score > 0 else longest


def best_match(sentence: str, chunk_texts: dict[str, str]) -> tuple[float, str | None]:
    """Highest token overlap between the sentence and any sentence of the candidate chunks.

    Containment of the whole normalized sentence counts as an exact match (1.0).
    """

    normalized = " ".join(tokens(sentence))
    best, best_id = 0.0, None
    for chunk_id, text in chunk_texts.items():
        if normalized and normalized in " ".join(tokens(text)):
            return 1.0, chunk_id
        for candidate in sentences(text):
            score = jaccard(sentence, candidate)
            if score > best:
                best, best_id = score, chunk_id
    return best, best_id


def outcome(score: float) -> str:
    if score >= DUPLICATE_THRESHOLD:
        return "duplicate"
    return "modified" if score >= MODIFIED_THRESHOLD else "new"


def is_change_claim(claim: str) -> bool:
    return bool(CHANGE_CLAIM.search(_NEGATED_CHANGE.sub(" ", claim)))


def claim_kind(claim: str) -> str | None:
    """"change", "strict" (same text), "loose" (similar text) or None. A claim of both kinds counts as a change."""

    if is_change_claim(claim):
        return "change"
    if _LOOSE.search(claim):
        return "loose"
    if _STRICT.search(claim):
        return "strict"
    return None


def containment(left: str, right: str) -> float:
    """Share of the shorter text's tokens found in the longer one."""

    a, b = set(tokens(left)), set(tokens(right))
    small, large = (a, b) if len(a) <= len(b) else (b, a)
    return len(small & large) / len(small) if small else 0.0
