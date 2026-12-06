"""Resolve a question and a short plan onto canonical filings.

Company names are matched against the registry that was loaded. The matcher
does not contain a list of issuers.
"""

from __future__ import annotations

import re
from collections.abc import Sequence
from dataclasses import dataclass

from evidenceroute.schemas import Filing

ANSWER_TYPES = {"ranking", "threshold"}
_STRONG_SCOPE = re.compile(
    r"\bevery company\b"
    r"|\ball (?:of the )?companies\b"
    r"|\b(?:every|all) filings\b"
    r"|\b(?:entire|whole) corpus\b"
    r"|\bacross the corpus\b"
    r"|\bin the collection\b",
    re.IGNORECASE,
)
_EACH_COMPANY = re.compile(r"\beach company\b", re.IGNORECASE)
_WEAK_SCOPE = re.compile(r"\b(?:which|what) companies\b", re.IGNORECASE)
_YEAR = re.compile(r"\b(?:fy\s*)?(20\d{2})\b", re.IGNORECASE)
_YEAR_RANGE = re.compile(r"\b(?:fy\s*)?(20\d{2})\s*(?:[-–—]|to|through)\s*(?:fy\s*)?(20\d{2})\b", re.IGNORECASE)
_ITEM = re.compile(
    r"\bitems?[\s_]+(\d{1,2}[a-z]?\b(?:(?:\s*,\s*(?:(?:and|or)\s+)?|\s+(?:and|or)\s+)"
    r"\d{1,2}[a-z]?\b)*)",
    re.IGNORECASE,
)
_SUFFIXES = {
    "incorporated", "inc", "corporation", "corp", "company", "co", "plc",
    "ltd", "limited", "group", "new", "com",
}
_BLOCKED_TOKENS = {
    "bank", "home", "cost", "group", "company", "energy", "health",
    "american", "general", "united", "first", "national", "johnson",
    "advanced", "systems", "financial", "global", "international",
    "holding", "holdings", "technologies", "technology", "resources",
    "natural", "consumer", "electric",
}


@dataclass(frozen=True)
class ResolvedScope:
    objective: str
    criteria: tuple[str, ...]
    queries: tuple[str, ...]
    queries_omitted: int
    filings: tuple[Filing, ...]
    section_ids: tuple[str, ...]
    explicit_section_ids: tuple[str, ...]
    missing: tuple[str, ...]
    scope_source: str
    answer_type: str | None = None
    metric: str | None = None


def normalize_plan(data: dict | None) -> dict:
    """Keep the plan fields the host understands and drop everything else."""

    source = data if isinstance(data, dict) else {}

    def texts(key: str, limit: int, width: int) -> list[str]:
        value = source.get(key)
        if not isinstance(value, list):
            return []
        items = []
        for item in value:
            text = " ".join(str(item).split())
            if text:
                items.append(text[:width])
            if len(items) >= limit:
                break
        return items

    def optional_list(key: str):
        value = source.get(key)
        return value if isinstance(value, list) else None

    objective = " ".join(str(source.get("objective") or "").split())
    answer_type = str(source.get("answer_type") or "").strip().lower()
    metric = " ".join(str(source.get("metric") or "").split())[:120]
    return {
        "answer_type": answer_type if answer_type in ANSWER_TYPES else None,
        "metric": metric or None,
        "objective": objective[:500],
        "criteria": texts("criteria", 6, 200),
        "queries": texts("queries", 8, 200),
        "tickers": optional_list("tickers"),
        "fiscal_years": optional_list("fiscal_years"),
        "document_ids": optional_list("document_ids"),
        "section_ids": optional_list("section_ids"),
    }


def resolve_scope(
    question: str,
    plan: dict | None,
    filings: Sequence[Filing],
    known_section_ids: set[str] | Sequence[str],
    *,
    max_queries: int = 3,
) -> ResolvedScope:
    normalized = normalize_plan(plan)
    ordered = tuple(sorted(filings, key=lambda filing: (filing.ticker, filing.fiscal_year, filing.document_id)))
    by_ticker: dict[str, str] = {}
    for filing in ordered:
        by_ticker.setdefault(filing.ticker, filing.company_name)
    known_tickers = set(by_ticker)
    known_years = {filing.fiscal_year for filing in ordered}
    known_documents = {filing.document_id for filing in ordered}
    known_sections = {section_id.strip().lower() for section_id in known_section_ids}

    named = _named_tickers(question, by_ticker)
    mentioned_years = []
    for match in _YEAR.finditer(question):
        year = int(match.group(1))
        if year not in mentioned_years:
            mentioned_years.append(year)
    explicit_years = {year for year in mentioned_years if year in known_years}
    for start, end in _YEAR_RANGE.findall(question):
        explicit_years.update(year for year in known_years if int(start) <= year <= int(end))

    model_tickers = _clean_tickers(normalized["tickers"])
    model_years = _clean_years(normalized["fiscal_years"])
    model_documents = _clean_strings(normalized["document_ids"])
    model_sections = [value.lower() for value in _clean_strings(normalized["section_ids"])]

    missing: list[str] = []
    for ticker in model_tickers:
        if ticker not in known_tickers:
            missing.append(f"ticker {ticker}")
    for document_id in model_documents:
        if document_id not in known_documents:
            missing.append(f"document {document_id}")

    question_names_companies = bool(named)
    question_names_years = bool(mentioned_years)
    broad = _STRONG_SCOPE.search(question) or (_EACH_COMPANY.search(question) and not named)
    if broad:
        scope_source = "all_companies"
        selected = set(known_tickers)
    elif named:
        scope_source = "explicit_companies"
        selected = set(named)
    elif _WEAK_SCOPE.search(question):
        scope_source = "all_companies"
        selected = set(known_tickers)
    elif model_tickers:
        scope_source = "model"
        selected = {ticker for ticker in model_tickers if ticker in known_tickers}
    elif model_documents and not question_names_years:
        scope_source = "model"
        selected = {
            filing.ticker for filing in ordered
            if filing.document_id in set(model_documents)
        }
    else:
        scope_source = "default_all"
        selected = set(known_tickers)

    known_model_years = {year for year in model_years if year in known_years}
    if explicit_years:
        year_filter = set(explicit_years)
    elif question_names_years:
        # Only years outside the corpus are named. A question can mention one without asking for its
        # filings (a 2025 outlook in FY2024 reports), so the planner's fiscal years decide.
        year_filter = known_model_years if model_years else set()
    elif model_years:
        year_filter = known_model_years
    else:
        year_filter = None
    # A year outside the corpus is a missing source when it is requested data: the planner asks for it,
    # or nothing else in the corpus could answer.
    for year in dict.fromkeys([*mentioned_years, *model_years]):
        if year not in known_years and (year in model_years or not year_filter):
            missing.append(f"year {year}")

    chosen = [
        filing for filing in ordered
        if filing.ticker in selected and (year_filter is None or filing.fiscal_year in year_filter)
    ]
    if (
        scope_source == "model"
        and model_documents
        and not question_names_companies
        and not question_names_years
        and not model_tickers
    ):
        allowed_documents = set(model_documents)
        chosen = [filing for filing in ordered if filing.document_id in allowed_documents]

    question_sections = _explicit_sections(question, known_sections)
    missing.extend(f"section {section_id}" for section_id in question_sections if section_id not in known_sections)
    preferences = [section_id for section_id in model_sections if section_id in known_sections]
    raw_queries = normalized["queries"]
    omitted = max(0, len(raw_queries) - max_queries)
    objective = normalized["objective"] or " ".join(question.split())
    return ResolvedScope(
        objective=objective,
        criteria=tuple(normalized["criteria"]),
        queries=tuple(raw_queries[:max_queries]),
        queries_omitted=omitted,
        filings=tuple(chosen),
        section_ids=tuple(dict.fromkeys(question_sections or preferences)),
        explicit_section_ids=tuple(question_sections),
        missing=tuple(dict.fromkeys(missing)),
        scope_source=scope_source,
        answer_type=normalized["answer_type"],
        metric=normalized["metric"] if normalized["answer_type"] else None,
    )


def _explicit_sections(question: str, known_sections: set[str]) -> list[str]:
    """Read named SEC Items and corpus section IDs, including unavailable SEC Items."""

    normalized = _normalize(question)
    padded = f" {normalized} "
    found = [
        (match.start(), f"item_{ident}")
        for match in _ITEM.finditer(question.lower())
        for ident in re.findall(r"\d{1,2}[a-z]?", match.group(1))
    ]
    for section_id in known_sections:
        readable = section_id.replace("_", " ")
        if f" {readable} " in padded:
            found.append((normalized.find(readable), section_id))
    found.sort(key=lambda pair: pair[0])
    return list(dict.fromkeys(section_id for _, section_id in found))


def _named_tickers(question: str, companies: dict[str, str]) -> list[str]:
    tokens = _normalize(question).split()
    found = []
    for ticker, name in companies.items():
        ticker_pattern = rf"(?<![A-Za-z0-9]){re.escape(ticker)}(?![A-Za-z0-9])"
        if re.search(ticker_pattern, question) or any(_spelled_in(tokens, alias) for alias in _aliases(name)):
            found.append(ticker)
    return sorted(set(found))


def _spelled_in(tokens: list[str], alias: str) -> bool:
    """True when consecutive whole tokens spell the alias, with or without its spaces.

    "jpmorgan chase" matches "JPMorgan Chase", "JPMorganChase" and "J.P. Morgan Chase". A match starts and ends
    on token boundaries, so an alias never matches inside a longer word ("meta" is not found in "metadata").
    """

    compact = alias.replace(" ", "")
    for start in range(len(tokens)):
        if not compact.startswith(tokens[start]):
            continue
        spelled = ""
        for token in tokens[start:]:
            spelled += token
            if len(spelled) >= len(compact):
                break
        if spelled == compact:
            return True
    return False


def _aliases(name: str) -> list[str]:
    parts = _normalize(name).split()
    changed = True
    while parts and changed:
        changed = False
        if parts[0] == "the":
            parts = parts[1:]
            changed = True
        elif parts[-1] in _SUFFIXES or len(parts[-1]) <= 2:
            parts = parts[:-1]
            changed = True
    if not parts:
        return []
    aliases = [" ".join(parts)]
    first = parts[0]
    if len(parts) > 1 and len(first) >= 4 and first not in _BLOCKED_TOKENS and first not in aliases:
        aliases.append(first)
    return aliases


def _normalize(value: str) -> str:
    text = value.lower().replace("&", " ")
    text = re.sub(r"[^a-z0-9 ]+", " ", text)
    return re.sub(r"\s+", " ", text).strip()


def _clean_tickers(value) -> list[str]:
    return [item.strip().upper() for item in _clean_strings(value)]


def _clean_strings(value) -> list[str]:
    if not isinstance(value, list):
        return []
    cleaned = []
    for item in value:
        text = str(item).strip()
        if text:
            cleaned.append(text)
    return cleaned


def _clean_years(value) -> list[int]:
    if not isinstance(value, list):
        return []
    years = []
    for item in value:
        if isinstance(item, bool):
            continue
        if isinstance(item, int):
            years.append(item)
        elif isinstance(item, str) and item.strip().isdigit():
            years.append(int(item.strip()))
    return years
