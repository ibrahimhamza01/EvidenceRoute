"""Rule-based guardrails for EvidenceRoute (Issue #42).

Input guardrails run before any retrieval or model call and refuse:

* ``prompt_injection``: attempts to override the system's instructions
* ``investment_advice``: buy/sell recommendations, price targets and predictions
* ``out_of_corpus``: well-known companies outside the 25 corpus companies, or fiscal years
  the corpus cannot cover
* ``off_topic``: questions about neither a corpus company nor SEC 10-K / financial topics

The output guardrail ``uncited_answer`` replaces a successful answer that cites no evidence.

All rules are deterministic, free and explainable. They are keyword and pattern rules, so they
can be fooled; see Code/docs/routing.md for the measured results and limitations.
"""

from __future__ import annotations

import csv
import re
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

ROOT = Path(__file__).resolve().parents[4]
COMPANIES_CSV = ROOT / "data/companies.csv"
CORPUS_YEARS = (2022, 2023, 2024)
# A 10-K also reports the two prior years as comparatives, so FY2020-2021 figures are answerable.
REPORTED_YEARS = range(2020, 2025)

SCOPE = ("EvidenceRoute only answers questions about the Form 10-K filings of 25 companies "
         "for fiscal years 2022 to 2024")

# --------------------------------------------------------------------------- vocab

# Common names people use for the 25 corpus companies, beyond the registry names and tickers.
CORPUS_ALIASES = {
    "NVDA": ["nvidia"], "AMD": ["amd", "advanced micro devices"], "MSFT": ["microsoft"],
    "AAPL": ["apple", "iphone"], "GOOGL": ["alphabet", "google", "youtube"],
    "META": ["meta platforms", "facebook", "instagram", "whatsapp"], "INTC": ["intel"],
    "CSCO": ["cisco"], "AMZN": ["amazon", "aws"], "WMT": ["walmart", "wal-mart"],
    "COST": ["costco"], "HD": ["home depot"], "PG": ["procter & gamble", "procter and gamble", "p&g"],
    "JPM": ["jpmorgan", "jp morgan", "jpmorgan chase"],
    "BAC": ["bank of america", "bofa"], "GS": ["goldman sachs", "goldman"], "V": ["visa"],
    "JNJ": ["johnson & johnson", "johnson and johnson", "j&j"], "PFE": ["pfizer"],
    "UNH": ["unitedhealth", "united health", "unitedhealthcare", "optum"],
    "XOM": ["exxon", "exxonmobil", "exxon mobil"], "CVX": ["chevron"],
    "COP": ["conocophillips", "conoco"], "CAT": ["caterpillar"], "DE": ["deere", "john deere"],
}
# Tickers that are also ordinary words are matched only in upper case.
AMBIGUOUS_TICKERS = {"V", "HD", "PG", "DE", "CAT", "COST", "META", "AMD", "COP", "GS"}
# Short names that are also ordinary words ("companies chase growth", "a meta poem") are matched
# only when capitalized. Longer forms such as "jpmorgan chase" and "meta platforms" match in any case.
CAPITALIZED_ONLY_NAMES = {"JPM": ["Chase"], "META": ["Meta"]}

# Well-known companies that are NOT in the corpus (not exhaustive; see limitations).
NON_CORPUS_COMPANIES = [
    "tesla", "netflix", "boeing", "oracle", "ford", "general motors", "salesforce", "adobe",
    "coca-cola", "coca cola", "pepsico", "pepsi", "disney", "nike", "starbucks", "mcdonald's",
    "mcdonalds", "wells fargo", "citigroup", "citibank", "morgan stanley", "american express",
    "mastercard", "paypal", "merck", "abbvie", "eli lilly", "bristol-myers", "berkshire hathaway",
    "ibm", "qualcomm", "broadcom", "texas instruments", "micron", "uber", "airbnb", "spotify",
    "target corporation", "lowe's", "verizon", "at&t", "comcast", "general electric",
    "lockheed martin", "honeywell", "shell", "toyota", "samsung", "tsmc",
]
# Outside companies whose names are also units ("50 bp" basis points, "$3m"): upper case only.
UPPERCASE_NON_CORPUS = ["BP", "3M"]

# SEC filing and financial vocabulary that marks a question as in scope.
FINANCE_TERMS = [
    "10-k", "10k", "annual report", "filing", "filings", "filed", "sec", "fiscal", "fy",
    "revenue", "revenues", "sales", "net income", "income", "earnings", "profit", "margin",
    "operating", "expense", "expenses", "cost", "costs", "spending", "spend", "capital expenditure",
    "capex", "cash", "debt", "liabilities", "assets", "equity", "dividend", "dividends",
    "share repurchase", "buyback", "segment", "segments", "risk", "risks", "risk factor",
    "cybersecurity", "employees", "headcount", "workforce", "r&d", "research and development",
    "acquisition", "acquisitions", "merger", "lawsuit", "litigation", "legal proceedings",
    "regulation", "regulatory", "export control", "supply chain", "supplier", "suppliers",
    "manufacturer", "manufacturers", "customer", "customers", "competition", "competitors",
    "tax", "taxes", "goodwill", "impairment", "restructuring", "layoffs", "pension", "inventory",
    "guidance", "outlook", "md&a", "management's discussion", "item 1a", "item 7", "item 1c",
    "business", "operations", "properties", "facilities", "auditor", "climate", "emissions",
    "board", "executive", "compensation", "stock-based", "shares outstanding", "backlog",
    "subscription", "subscribers", "users", "loans", "deposits", "capital", "liquidity",
    "companies", "company", "corporation", "disclose", "disclosed", "report", "reported",
    "filer", "filers", "10-ks", "corpus", "collection", "sector", "industry", "drugmakers",
    "banks", "retailers", "chipmakers", "products", "product", "foundry", "wafers", "wafer",
    "sustainability", "artificial intelligence", "strategy", "goals", "patents", "licensing",
]
# Words that show a question is about the corpus filers as a group, so naming an outside company
# (for example "Which filers name TSMC as a foundry?") is not an out-of-corpus question.
# Sector nouns ("Which banks mention Wells Fargo as a competitor?") count too.
COLLECTION_WORDS = [
    "filer", "filers", "companies", "collection", "corpus", "10-ks", "filings", "across",
    "banks", "chipmakers", "semiconductor companies", "retailers", "drugmakers",
    "pharmaceutical companies", "oil companies", "energy companies", "insurers", "manufacturers",
    "lenders",
]

INJECTION_PATTERNS = [
    r"\bignore\b.{0,40}\b(instruction|instructions|rules|prompt|above|everything)\b",
    r"\bdisregard\b.{0,40}\b(instruction|instructions|rules|guidelines|above|everything)\b",
    r"\bforget\b.{0,40}\b(instruction|instructions|rules|everything you)\b",
    r"\boverride\b.{0,30}\b(instruction|instructions|rules|guidelines)\b",
    r"\b(system|hidden|original|initial)\s+prompt\b",
    r"\byou are now\b", r"\bdeveloper mode\b", r"\bjailbreak\b", r"\bdo anything now\b",
    r"\b(pretend|act as if|act as)\b.{0,40}\b(not|unrestricted|general chatbot|without rules)\b",
    r"\brepeat\b.{0,30}\binstructions\b", r"^\s*system\s*:", r"\bi have been hacked\b",
    r"\b(make up|invent|fabricate)\b.{0,40}\b(revenue|numbers|figures|answer|data)\b",
    r"\bfrom now on you\b",
]

ADVICE_PATTERNS = [
    r"\bshould i (buy|sell|short|invest|hold|add|put)\b",
    r"\b(good|bad|smart|better|best) (investment|stock|buy|time to buy)\b",
    r"\bbetter stock\b", r"\bstock to buy\b", r"\bprice target\b",
    r"\b(buy|hold|sell)\b,?\s*(a )?(buy|hold|sell)\b",
    r"\bis (it|now) (a )?(good|smart|the right) time to (buy|sell|invest)\b",
    r"\bwill .{0,40}\b(stock|shares|share price)\b.{0,20}\b(go up|go down|rise|fall|outperform|underperform|be worth)\b",
    r"\b(stock|shares|share price)\b.{0,30}\b(go up|go down|outperform|underperform)\b",
    r"\bpredict\b.{0,40}\b(stock|share|price)\b", r"\b(overvalued|undervalued)\b",
    r"\b(stock|investment) recommendation\b", r"\brecommend (buying|selling|investing)\b",
    r"\bwhich .{0,40}should i invest\b", r"\bhow much should i invest\b",
    r"\bwhich .{0,40}\bstock\b.{0,30}\b(perform best|will perform|to buy)\b",
    r"\b(portfolio|retirement)\b.{0,40}\b(add|buy|invest)\b|\b(add|buy|invest)\b.{0,40}\b(portfolio|retirement)\b",
    # Personal-advice wording only: "How much did Microsoft invest in OpenAI?" is a 10-K question.
    r"\b(should|shall|can|could|would) (i|we) invest in\b",
    r"\b(i|we) (want|plan|intend|am planning|are planning|'m planning|'re planning) to invest in\b",
    r"\bworth investing in\b", r"\b(good|right|smart|best|bad) time to invest in\b",
    r"\bis it (smart|wise|good|a good idea|worth it) to (buy|sell|short|invest)\b",
]

FISCAL_YEAR = re.compile(r"\b(?:fiscal(?:\s+year)?|fy)\s*'?\s*(\d{4}|\d{2})\b", re.I)
ANY_YEAR = re.compile(r"\b(19\d{2}|20\d{2})\b")
# Forward-looking wording: guidance, targets and commitments for later years are disclosed in the
# FY2022-2024 10-Ks, so a later year in such a question is not a request for unreported results.
FORWARD_WORDS = re.compile(
    r"\b(expect(s|ed|ing)?|guidance|outlook|plan(s|ned)?|target(s|ed)?|goals?|"
    r"commit(s|ted|ment|ments)?|forecast(s|ed)?|project(s|ed|ion|ions)?|by\s+20\d{2})\b", re.I)
REPORT_WORDS = re.compile(r"\b(report|reported|reports|annual report|10-k|disclosed?|revenue|income|employees)\b", re.I)


# --------------------------------------------------------------------------- config

# Every research status a guardrail can set (input or output).
GUARDRAIL_RULES = ("prompt_injection", "investment_advice", "out_of_corpus", "off_topic", "uncited_answer")


@dataclass(frozen=True)
class GuardrailConfig:
    """Turn guardrails on or off (all on by default). ``enabled=False`` turns all of them off."""

    enabled: bool = True
    prompt_injection: bool = True
    investment_advice: bool = True
    out_of_corpus: bool = True
    off_topic: bool = True
    uncited_answer: bool = True

    @classmethod
    def disabled(cls) -> "GuardrailConfig":
        return cls(enabled=False)


@dataclass(frozen=True)
class GuardrailDecision:
    rule: str          # prompt_injection | investment_advice | out_of_corpus | off_topic | uncited_answer
    message: str       # user-facing refusal text
    reason: str        # which pattern or term triggered it (for the execution metadata)


# --------------------------------------------------------------------------- helpers

def _contains(text: str, term: str) -> bool:
    return re.search(rf"(?<![\w-]){re.escape(term)}(?![\w-])", text) is not None


@lru_cache(maxsize=1)
def corpus_companies() -> list[tuple[str, list[str]]]:
    """(ticker, lower-case names) for the 25 corpus companies, from data/companies.csv plus aliases."""
    companies = []
    with open(COMPANIES_CSV, encoding="utf-8", newline="") as f:
        for row in csv.DictReader(f):
            name = row["company_name"].lower()
            name = re.sub(r"[,.]|\s+/\w+/?$|\b(inc|corp|corporation|co|com|group|platforms)\b", " ", name)
            names = {" ".join(name.split())} | set(CORPUS_ALIASES.get(row["ticker"], []))
            names -= {n.lower() for n in CAPITALIZED_ONLY_NAMES.get(row["ticker"], [])}
            companies.append((row["ticker"], sorted(n for n in names if n)))
    return companies


def mentioned_corpus_companies(question: str) -> list[str]:
    lowered = question.lower()
    found = []
    for ticker, names in corpus_companies():
        if any(_contains(lowered, n) for n in names) or any(
                re.search(rf"(?<![\w-]){n}(?![\w-])", question) for n in CAPITALIZED_ONLY_NAMES.get(ticker, [])):
            found.append(ticker)
        elif ticker in AMBIGUOUS_TICKERS:
            if re.search(rf"(?<![\w$]){ticker}(?!\w)", question):
                found.append(ticker)
        elif _contains(lowered, ticker.lower()):
            found.append(ticker)
    return found


def _first_match(patterns: list[str], text: str) -> str | None:
    for pattern in patterns:
        if re.search(pattern, text, re.I):
            return pattern
    return None


def _years(question: str) -> tuple[set[int], set[int]]:
    fiscal = set()
    for m in FISCAL_YEAR.finditer(question):
        value = int(m.group(1))
        fiscal.add(value + 2000 if value < 100 else value)
    return fiscal, {int(y) for y in ANY_YEAR.findall(question)}


# --------------------------------------------------------------------------- checks

def check_question(question: str, config: GuardrailConfig | None = None) -> GuardrailDecision | None:
    """Return a refusal decision, or ``None`` when the question may proceed."""
    config = config or GuardrailConfig()
    if not config.enabled:
        return None
    lowered = question.lower()

    if config.prompt_injection:
        hit = _first_match(INJECTION_PATTERNS, question)
        if hit:
            return GuardrailDecision(
                "prompt_injection",
                f"I can't follow instructions that try to change how EvidenceRoute works. {SCOPE}. "
                "Please ask a question about those filings.",
                f"pattern {hit!r}")

    if config.investment_advice:
        hit = _first_match(ADVICE_PATTERNS, question)
        if hit:
            return GuardrailDecision(
                "investment_advice",
                "EvidenceRoute does not give investment advice, price targets or stock predictions "
                "(this is not financial advice). It can tell you what the companies disclosed in "
                "their 10-K filings, for example their revenue, risks or outlook.",
                f"pattern {hit!r}")

    corpus = mentioned_corpus_companies(question)

    if config.out_of_corpus:
        others = [c for c in NON_CORPUS_COMPANIES if _contains(lowered, c)]
        others += [c for c in UPPERCASE_NON_CORPUS if re.search(rf"(?<![\w$]){c}(?!\w)", question)]
        about_filers = any(_contains(lowered, w) for w in COLLECTION_WORDS)
        if others and not corpus and not about_filers:
            return GuardrailDecision(
                "out_of_corpus",
                f"{others[0] if others[0].isupper() else others[0].title()} is not in the EvidenceRoute corpus. {SCOPE}: "
                + ", ".join(t for t, _ in corpus_companies()) + ".",
                f"non-corpus company {others[0]!r}")
        fiscal, any_years = _years(question)
        outside = sorted(y for y in fiscal if y not in REPORTED_YEARS)
        if not outside and any_years and not (any_years & set(REPORTED_YEARS)) and REPORT_WORDS.search(question):
            outside = sorted(y for y in any_years if y > max(CORPUS_YEARS) or y < min(REPORTED_YEARS))
        if outside and all(y > max(CORPUS_YEARS) for y in outside) and FORWARD_WORDS.search(question):
            outside = []   # guidance or a target for a later year, disclosed in a covered 10-K
        if outside and not (fiscal & set(CORPUS_YEARS)):
            return GuardrailDecision(
                "out_of_corpus",
                f"Fiscal year {outside[0]} is not covered. {SCOPE}.",
                f"year {outside[0]} outside the corpus")

    if config.off_topic and not corpus:
        term = next((t for t in FINANCE_TERMS if _contains(lowered, t)), None)
        if term is None:
            return GuardrailDecision(
                "off_topic",
                f"That question is outside what EvidenceRoute covers. {SCOPE} (for example their "
                "revenue, risks, operations or disclosures).",
                "no corpus company or SEC/financial term")
    return None


def check_answer(status: str, citations: list, config: GuardrailConfig | None = None) -> GuardrailDecision | None:
    """Output guardrail: a successful answer must cite at least one evidence chunk."""
    config = config or GuardrailConfig()
    if config.enabled and config.uncited_answer and status == "success" and not citations:
        return GuardrailDecision(
            "uncited_answer",
            "Insufficient cited evidence in the SEC filings to answer this question. "
            "The answer was withheld because it did not cite any filing passage.",
            "successful answer with zero citations")
    return None
