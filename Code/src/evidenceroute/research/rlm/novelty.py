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
    r"|\bconsistent\s+(?:language|wording|text|disclosures?)\b"
    # "remained" only counts when it says the wording stayed the same ("remained limited" is not about wording).
    r"|\b(?:language|disclosures?|wording|text|risk factors?)\b[^.;]{0,60}\bremained\s+(?:\w+\s+)?"
    r"(?:unchanged|the same|identical|similar|consistent)\b",
    re.IGNORECASE,
)
# Claims that nothing was added ("did not introduce new risk factors"). They are checked like loose unchanged
# claims, so earlier matching text confirms them instead of contradicting them.
_NO_CHANGE = re.compile(
    r"\b(?:did|does|do|has|have|had)\s+not\s+(?:\w+\s+)?(?:introduce|add|include|disclose|identify)\b[^.;]{0,40}\bnew\b[^.;]*"
    r"|\bno\s+(?:new|material|substantive|significant|meaningful)\s+(?:\w+\s+){0,3}?"
    r"(?:changes?|risks?|language|disclosures?|factors?|additions?)\b[^.;]*"
    r"|\bwithout\s+(?:any\s+)?(?:new|material)\s+(?:changes?|additions?|risks?)\b[^.;]*",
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
    """"change", "strict" (same text), "loose" (similar text) or None.

    A claim that nothing new was added is an unchanged claim, not a change claim. Otherwise a claim of both kinds
    counts as a change.
    """

    if _NO_CHANGE.search(claim) and not is_change_claim(_NO_CHANGE.sub(" ", claim)):
        return "strict" if _STRICT.search(claim) else "loose"
    if is_change_claim(claim):
        return "change"
    if _LOOSE.search(claim):
        return "loose"
    if _STRICT.search(claim):
        return "strict"
    return None


_QUOTED = re.compile(r"[\"“”]([^\"“”]{3,120})[\"“”]|(?<!\w)[‘']([^‘’']{3,120})[’'](?!\w)")


def quoted_phrases(claim: str) -> list[str]:
    """Phrases the claim quotes, such as 'spear phishing attacks'."""

    return [phrase for match in _QUOTED.finditer(claim) for phrase in match.groups() if phrase and tokens(phrase)]


def phrase_in(phrase: str, text: str) -> bool:
    words = " ".join(tokens(phrase))
    return bool(words) and f" {words} " in f" {' '.join(tokens(text))} "


def added_words(later: str, earlier_text: str) -> set[str]:
    """Content words of the later sentence missing from its closest sentence in the earlier text.

    A long sentence with a few added words still scores high on Jaccard, so this is what shows the addition.
    Numbers and years are ignored because every filing changes its dates.
    """

    if " ".join(tokens(later)) and " ".join(tokens(later)) in " ".join(tokens(earlier_text)):
        return set()
    candidates = sentences(earlier_text) or [earlier_text]
    closest = max(candidates, key=lambda candidate: jaccard(later, candidate))
    have = _stems(tokens(closest))
    return {word for word in tokens(later)
            if len(word) >= 4 and not word.isdigit() and word not in _STOP and word[:5] not in have}


def containment(left: str, right: str) -> float:
    """Share of the shorter text's tokens found in the longer one."""

    a, b = set(tokens(left)), set(tokens(right))
    small, large = (a, b) if len(a) <= len(b) else (b, a)
    return len(small & large) / len(small) if small else 0.0
