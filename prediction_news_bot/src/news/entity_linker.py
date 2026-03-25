"""
Entity linker — extracts entities from text and maps them to tracked markets.
Rule-based for MVP; no LLM dependency.
"""
from __future__ import annotations

import re
from typing import List

from src.models.news_item import NewsItem
from src.registry.market_registry import MarketRegistry


class EntityLinker:
    def __init__(self, registry: MarketRegistry) -> None:
        self._registry = registry
        # Build reverse alias → entity map at init time
        self._alias_map: dict[str, str] = {}
        for market in registry.all_markets():
            for entity in market.entities:
                self._alias_map[entity.lower()] = entity
            for alias in market.aliases:
                self._alias_map[alias.lower()] = alias

    # ── Public API ─────────────────────────────────────────────────────────

    def extract_entities(self, item: NewsItem) -> List[str]:
        """
        Extract entity mentions from the news item title and body.
        Returns a list of canonical (or alias) entity strings.
        """
        text = (item.title + " " + item.body[:500]).lower()
        found: list[str] = []

        for alias_lower, canonical in self._alias_map.items():
            if self._word_present(alias_lower, text):
                found.append(canonical)

        # Deduplicate (preserve order)
        seen: set[str] = set()
        result: list[str] = []
        for e in found:
            if e not in seen:
                seen.add(e)
                result.append(e)

        return result

    def map_to_markets(
        self,
        item: NewsItem,
        entities: List[str] | None = None,
    ) -> List[str]:
        """
        Return list of market_ids that could be affected by this news item.
        Delegates to the registry's candidate search.
        """
        if entities is None:
            entities = self.extract_entities(item)
        text = item.title + " " + item.body[:300]
        candidates = self._registry.find_candidate_markets(entities, text)
        return [m.market_id for m in candidates]

    # ── Helpers ────────────────────────────────────────────────────────────

    @staticmethod
    def _word_present(phrase: str, text: str) -> bool:
        """Check if phrase appears as a whole word (or phrase) in text."""
        # Escape special regex chars in phrase and do word-boundary match
        escaped = re.escape(phrase)
        pattern = r"(?<![a-z])" + escaped + r"(?![a-z])"
        return bool(re.search(pattern, text))
