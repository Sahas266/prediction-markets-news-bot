"""News item and derived feature data models."""
from dataclasses import dataclass, field
from typing import List, Optional


@dataclass
class NewsItem:
    news_id: str                         # deterministic hash of url or (source, title, ts)
    ts: float                            # unix timestamp of publication
    source: str                          # e.g. "reuters.com"
    author: Optional[str]
    title: str
    body: str
    url: Optional[str]
    source_type: str                     # "official", "wire", "major_media", "social", "blog"
    raw_entities: List[str] = field(default_factory=list)
    metadata: dict = field(default_factory=dict)


@dataclass
class NewsImpactFeatures:
    market_id: str
    news_id: str
    relevance: float          # [0, 1]  — how relevant to this market's resolution
    credibility: float        # [0, 1]  — source trustworthiness
    direction: float          # [-1, 1] — negative=bad for YES, positive=good for YES
    surprise: float           # >= 0    — how unexpected (higher = bigger jump)
    persistence: float        # [0, 1]  — how likely to persist vs. fade
    catalyst_match: float     # [0, 1]  — match to a scheduled catalyst
    related_market_confirmation: float   # [0, 1] — corroboration from related markets
    explanation: List[str] = field(default_factory=list)

    def jump_logodds(self, alpha: float) -> float:
        """
        ΔX = α · R · C · D · log(1 + S) · (0.5 + 0.5·P)

        Returns the signed log-odds jump this news event implies.
        """
        import math
        return (
            alpha
            * self.relevance
            * self.credibility
            * self.direction
            * math.log(1.0 + self.surprise)
            * (0.5 + 0.5 * self.persistence)
        )
