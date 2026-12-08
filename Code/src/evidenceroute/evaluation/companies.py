"""Company names for the 25 corpus filers, used to find companies named in an answer."""

from __future__ import annotations

import re

# Tickers that are also ordinary words (V, DE, HD, PG, GS, CAT, COST) are matched by name only.
COMPANY_ALIASES: dict[str, tuple[str, ...]] = {
    "NVDA": ("NVIDIA", "NVDA"), "AMD": ("AMD", "Advanced Micro Devices"), "MSFT": ("Microsoft", "MSFT"),
    "AAPL": ("Apple", "AAPL"), "GOOGL": ("Alphabet", "Google", "GOOGL"), "META": ("Meta Platforms", "Meta"),
    "INTC": ("Intel", "INTC"), "CSCO": ("Cisco", "CSCO"), "AMZN": ("Amazon", "AMZN"),
    "WMT": ("Walmart", "WMT"), "COST": ("Costco",), "HD": ("Home Depot",),
    "PG": ("Procter & Gamble", "Procter and Gamble", "P&G"),
    "JPM": ("JPMorganChase", "JPMorgan Chase", "JPMorgan", "JPM"), "BAC": ("Bank of America", "BAC"),
    "GS": ("Goldman Sachs",), "V": ("Visa",), "JNJ": ("Johnson & Johnson", "Johnson and Johnson", "J&J", "JNJ"),
    "PFE": ("Pfizer", "PFE"), "UNH": ("UnitedHealth", "UNH"), "XOM": ("ExxonMobil", "Exxon Mobil", "Exxon", "XOM"),
    "CVX": ("Chevron", "CVX"), "COP": ("ConocoPhillips", "COP"), "CAT": ("Caterpillar",),
    "DE": ("Deere",),
}
ALL_TICKERS: tuple[str, ...] = tuple(COMPANY_ALIASES)

_ALIAS_RE = {
    ticker: re.compile(r"(?<![A-Za-z])(?:" + "|".join(re.escape(a) for a in aliases) + r")(?![A-Za-z])")
    for ticker, aliases in COMPANY_ALIASES.items()
}


def companies_mentioned(text: str) -> set[str]:
    """Tickers whose company is named in ``text``. An upper bound on companies claimed,
    since an answer may name a company to exclude it."""
    return {ticker for ticker, pattern in _ALIAS_RE.items() if pattern.search(text or "")}
