"""
Source credibility ranker.
Assigns a [0, 1] credibility score to a news item based on its source.
"""
from __future__ import annotations

import re
from typing import Optional

from src.models.news_item import NewsItem


# Credibility table: (domain_pattern, credibility_score)
# Matched top-to-bottom; first match wins.
_CREDIBILITY_TABLE: list[tuple[str, float]] = [
    # Official / primary sources
    (r"federalreserve\.gov", 0.99),
    (r"whitehouse\.gov", 0.98),
    (r"sec\.gov", 0.98),
    (r"nber\.org", 0.97),
    (r"congress\.gov", 0.97),
    (r"europa\.eu", 0.96),
    (r"ecb\.europa\.eu", 0.97),
    (r"treasury\.gov", 0.97),
    (r"bls\.gov", 0.97),       # Bureau of Labor Statistics
    (r"bea\.gov", 0.97),       # Bureau of Economic Analysis
    (r"nato\.int", 0.96),
    (r"un\.org", 0.95),
    # Major wires with strong sourcing norms
    (r"reuters\.com", 0.93),
    (r"apnews\.com", 0.92),
    (r"bloomberg\.com", 0.91),
    (r"wsj\.com", 0.90),
    (r"ft\.com", 0.90),
    # Major outlets (unsourced claims possible)
    (r"nytimes\.com", 0.85),
    (r"washingtonpost\.com", 0.84),
    (r"bbc\.com", 0.84),
    (r"bbc\.co\.uk", 0.84),
    (r"cnn\.com", 0.80),
    (r"cnbc\.com", 0.80),
    (r"theguardian\.com", 0.79),
    (r"politico\.com", 0.82),
    (r"axios\.com", 0.81),
    (r"thehill\.com", 0.75),
    # Financial/crypto specific
    (r"coindesk\.com", 0.70),
    (r"cointelegraph\.com", 0.65),
    (r"decrypt\.co", 0.65),
    # Social / rumor sources
    (r"twitter\.com", 0.40),
    (r"x\.com", 0.40),
    (r"reddit\.com", 0.25),
    (r"4chan\.org", 0.05),
]

_SOURCE_TYPE_BASE: dict[str, float] = {
    "official": 0.97,
    "wire": 0.90,
    "major_media": 0.80,
    "social": 0.45,
    "blog": 0.35,
}


class SourceRanker:
    def credibility(self, item: NewsItem) -> tuple[float, list[str]]:
        """
        Return (credibility_score, explanation_list).
        credibility_score ∈ [0, 1].
        """
        explanation: list[str] = []

        # 1. Try domain match in credibility table
        domain_score = self._domain_score(item.source)
        if domain_score is not None:
            explanation.append(f"Domain match: {item.source} → {domain_score:.2f}")
            return domain_score, explanation

        # 2. Fall back to source_type base score
        base = _SOURCE_TYPE_BASE.get(item.source_type, 0.50)
        explanation.append(f"Source type '{item.source_type}' → base {base:.2f}")

        # 3. Small boost for named author on unverified sources
        if item.author and item.source_type in ("blog", "social"):
            base = min(1.0, base + 0.05)
            explanation.append("Named author: +0.05")

        return base, explanation

    def _domain_score(self, source: str) -> Optional[float]:
        """Return score for the first matching domain pattern, or None."""
        s = source.lower().strip()
        for pattern, score in _CREDIBILITY_TABLE:
            if re.search(pattern, s):
                return score
        return None
