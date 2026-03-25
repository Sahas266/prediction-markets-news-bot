"""
Market registry — stores market definitions and finds candidate markets for news items.
"""
from __future__ import annotations

import re
from pathlib import Path
from typing import Dict, List, Optional

import yaml

from src.models import MarketDefinition


class MarketRegistry:
    def __init__(self) -> None:
        self._markets: Dict[str, MarketDefinition] = {}

    # ── Loading ────────────────────────────────────────────────────────────

    def load_from_yaml(self, path: str) -> None:
        """Load market definitions from a YAML file."""
        with open(path) as f:
            data = yaml.safe_load(f)
        for item in data.get("markets", []):
            mdef = MarketDefinition(**item)
            self._markets[mdef.market_id] = mdef

    def add_market(self, mdef: MarketDefinition) -> None:
        self._markets[mdef.market_id] = mdef

    # ── Lookup ─────────────────────────────────────────────────────────────

    def get_market(self, market_id: str) -> MarketDefinition:
        if market_id not in self._markets:
            raise KeyError(f"Market not found: {market_id}")
        return self._markets[market_id]

    def active_markets(self) -> List[MarketDefinition]:
        return [m for m in self._markets.values() if m.active and not m.resolved]

    def active_market_ids(self) -> List[str]:
        return [m.market_id for m in self.active_markets()]

    def all_markets(self) -> List[MarketDefinition]:
        return list(self._markets.values())

    # ── Candidate search ───────────────────────────────────────────────────

    def find_candidate_markets(
        self,
        entities: List[str],
        text: str,
        top_k: int = 10,
    ) -> List[MarketDefinition]:
        """
        Return candidate markets for a news item based on entity and keyword overlap.
        Markets are scored by match strength; only active markets are returned.
        """
        text_lower = text.lower()
        candidates: List[tuple[float, MarketDefinition]] = []

        for market in self.active_markets():
            score = self._match_score(market, entities, text_lower)
            if score > 0:
                candidates.append((score, market))

        candidates.sort(key=lambda x: x[0], reverse=True)
        return [m for _, m in candidates[:top_k]]

    def _match_score(
        self,
        market: MarketDefinition,
        entities: List[str],
        text_lower: str,
    ) -> float:
        score = 0.0

        # Entity overlap
        market_entities_lower = {e.lower() for e in market.entities + market.aliases}
        for entity in entities:
            if entity.lower() in market_entities_lower:
                score += 2.0

        # Keyword overlap in text
        for kw in market.keywords:
            if kw.lower() in text_lower:
                score += 1.0

        # Catalyst tag match
        for tag in market.catalyst_tags:
            if tag.lower() in text_lower:
                score += 0.5

        return score
