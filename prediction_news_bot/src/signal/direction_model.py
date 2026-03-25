"""
Direction model — estimates whether news is bullish (YES-positive) or bearish.
Returns score ∈ [-1, 1] and an explanation list.
"""
from __future__ import annotations

from src.models.market_definition import MarketDefinition
from src.models.news_item import NewsItem


# ── Polarity templates per event type ─────────────────────────────────────────
# Each entry: (pattern_words, direction_score)
# Matching is case-insensitive substring search on title + first 200 chars of body.
# Templates are checked in order; first match wins (break after match).

_TEMPLATES: dict[str, list[tuple[list[str], float]]] = {
    "macro": [
        # YES = rate cut happens
        (["rate cut", "cuts rates", "lowers rates", "reduces rates", "dovish", "easing"], 0.90),
        (["pause rate", "holds rates", "no change", "unchanged rate"], 0.20),
        (["rate hike", "hikes rates", "raises rates", "hawkish", "tightening"], -0.90),
        # Recession market: bad economic data = YES
        (["recession", "contraction", "gdp falls", "gdp declines", "economic slowdown"], 0.85),
        (["strong gdp", "gdp beats", "robust growth", "economic expansion"], -0.75),
        (["inflation rises", "cpi beats", "hot inflation", "above expectations"], -0.40),
        (["inflation cools", "cpi misses", "inflation slows", "disinflation"], 0.50),
        (["job losses", "layoffs", "unemployment rises", "payrolls miss"], 0.60),
        (["jobs beat", "payrolls beat", "strong jobs", "unemployment falls"], -0.55),
    ],
    "election": [
        (["wins", "victory", "elected", "leads by", "surge in polls", "polling ahead"], 0.85),
        (["loses", "defeated", "drops out", "withdraws", "trails in polls"], -0.85),
        (["debate performance", "strong debate"], 0.30),
        (["poor debate", "gaffe", "controversy"], -0.30),
        (["poll shows lead", "polling lead", "ahead in polls"], 0.60),
        (["poll shows trail", "polling behind", "behind in polls"], -0.60),
        (["endorsement"], 0.25),
        (["scandal", "indicted", "arrested"], -0.70),
    ],
    "regulatory": [
        (["approved", "approval granted", "green light", "cleared", "authorized"], 0.90),
        (["rejected", "denied", "refused", "blocked", "not approved", "no approval"], -0.90),
        (["under review", "investigating", "review period", "extended review"], -0.20),
        (["partial approval", "conditional approval"], 0.40),
        (["complete response letter", "crl", "warning letter"], -0.80),
        (["fast track", "breakthrough designation", "priority review"], 0.60),
    ],
    "geopolitical": [
        (["ceasefire", "peace deal", "truce", "agreement signed", "negotiations succeed"], 0.90),
        (["offensive", "attack", "escalation", "invasion", "war expands"], -0.85),
        (["sanctions", "embargo", "restrictions imposed"], -0.40),
        (["sanctions lifted", "restrictions eased", "normalization"], 0.50),
        (["peace talks", "diplomatic progress", "negotiations underway"], 0.40),
        (["talks collapse", "negotiations fail", "diplomacy fails"], -0.60),
    ],
    "crypto": [
        (["etf approved", "bitcoin etf", "spot etf"], 0.90),
        (["etf rejected", "etf denied", "sec rejects"], -0.85),
        (["all-time high", "ath", "new high", "bull run"], 0.80),
        (["crash", "collapse", "plummets", "bear market"], -0.80),
        (["halving", "institutional buying", "adoption"], 0.60),
        (["ban", "crackdown", "regulatory ban", "illegal"], -0.75),
    ],
    "sports": [
        (["wins", "victory", "champion", "qualified"], 0.90),
        (["loses", "defeat", "eliminated", "disqualified"], -0.90),
        (["injury", "suspended", "ruled out"], -0.50),
    ],
}

_DEFAULT_TEMPLATES: list[tuple[list[str], float]] = [
    (["confirmed", "official", "announced", "agreement", "passed", "signed"], 0.70),
    (["denied", "failed", "cancelled", "rejected", "vetoed", "reversed"], -0.70),
    (["likely", "expected", "anticipated"], 0.30),
    (["unlikely", "doubts", "concerns raised"], -0.30),
]


class DirectionModel:
    def score(
        self,
        market: MarketDefinition,
        item: NewsItem,
    ) -> tuple[float, list[str]]:
        """
        Return (direction ∈ [-1, 1], explanation).
        Positive = news is bullish for YES.
        """
        explanation: list[str] = []
        text = (item.title + " " + item.body[:300]).lower()

        # Use event-type templates first
        templates = _TEMPLATES.get(market.event_type.lower(), [])
        for patterns, dir_score in templates:
            for pat in patterns:
                if pat in text:
                    explanation.append(
                        f"Direction match ({market.event_type}): '{pat}' → {dir_score:+.2f}"
                    )
                    return dir_score, explanation

        # Fall back to default templates
        for patterns, dir_score in _DEFAULT_TEMPLATES:
            for pat in patterns:
                if pat in text:
                    explanation.append(f"Default pattern: '{pat}' → {dir_score:+.2f}")
                    return dir_score, explanation

        # No signal detected — return neutral
        explanation.append("No directional signal detected → 0.0")
        return 0.0, explanation
