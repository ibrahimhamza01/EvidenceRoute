"""Compare each year-over-year check with the wording of the published answer (read-only, no model calls).

Usage: python Code/examples/novelty_audit.py REPORT.json [REPORT.json ...]

For every novelty check the table shows the finding, its outcome, and the answer sentence that shares the most
words with the finding. A row is flagged when the answer's wording contradicts the outcome:
a duplicate (or confirmed) change claim that the answer still calls new, or an unchanged-wording claim whose
check came back modified or new while the answer still calls it identical or unchanged.
"""

from __future__ import annotations

import json
import re
import sys
from pathlib import Path

_TOKEN = re.compile(r"\w+")
_SENTENCE = re.compile(r"(?<=[.!?])\s+(?=[A-Z0-9*\"“(])")
_NEW_WORDS = re.compile(r"\b(?:new|newly|added|introduced|first|emerged|not present|did not appear)\b", re.IGNORECASE)
_SAME_WORDS = re.compile(
    r"\b(?:identical|unchanged|word[- ]for[- ]word|verbatim|same (?:language|wording|text)|consistent|similar)\b",
    re.IGNORECASE)
_CITATION = re.compile(r"\[chunk:[^\]]+\]")


def _words(text: str) -> set[str]:
    return {token[:5] for token in _TOKEN.findall(_CITATION.sub(" ", text).lower()) if len(token) > 3}


def final_wording(answer: str, claim: str, names: tuple[str, ...] = ()) -> str:
    """The published sentence about the same company that shares the most words with the claim."""

    wanted = _words(claim)
    best, best_score = "", 0.0
    for sentence in _SENTENCE.split(_CITATION.sub("", answer)):
        if names and not any(re.search(rf"\b{re.escape(name)}\b", sentence, re.IGNORECASE) for name in names):
            continue
        words = _words(sentence)
        score = len(wanted & words) / (len(wanted | words) or 1)
        if score > best_score:
            best, best_score = " ".join(sentence.split()), score
    return best if best_score >= 0.15 else ""


def _names(report: dict, ticker: str) -> tuple[str, ...]:
    """Ticker plus the first word of the company name, which is how an answer usually refers to it."""

    names = [ticker] if ticker else []
    for filing in (report.get("scope") or {}).get("assigned_documents") or []:
        if filing.get("ticker") == ticker:
            first = re.sub(r"[^A-Za-z&]+", " ", filing["company_name"]).split()
            if first:
                names.append(first[0].title() if len(first[0]) > 3 else first[0])
            break
    return tuple(dict.fromkeys(names))


def audit_rows(report: dict) -> list[dict]:
    rows = []
    for check in report.get("novelty_checks") or []:
        wording = final_wording(report.get("answer", ""), check["claim"], _names(report, check.get("ticker") or ""))
        outcome, kind = check.get("outcome"), check.get("kind", "change")
        flag = False
        if wording:
            if kind == "change" and outcome == "duplicate" and _NEW_WORDS.search(wording):
                flag = True
            elif kind in {"strict", "loose"} and (outcome == "new" or (kind == "strict" and outcome == "modified")) \
                    and _SAME_WORDS.search(wording):
                flag = True
        rows.append({"ticker": check.get("ticker"), "kind": kind, "outcome": outcome, "score": check.get("score"),
                     "claim": check["claim"], "answer": wording, "flag": flag})
    return rows


def main(paths: list[str]) -> int:
    flagged = 0
    for path in paths:
        report = json.loads(Path(path).read_text())
        rows = audit_rows(report)
        print(f"\n== {path}: {len(rows)} checks, {sum(row['flag'] for row in rows)} contradictions")
        print("| Ticker | Kind | Outcome | Score | Finding | Final answer wording | Flag |")
        print("|---|---|---|---|---|---|---|")
        for row in rows:
            flagged += row["flag"]
            print(f"| {row['ticker']} | {row['kind']} | {row['outcome']} | {row['score']} | {row['claim'][:90]} | "
                  f"{(row['answer'] or '(not in answer)')[:110]} | {'CONTRADICTION' if row['flag'] else ''} |")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
