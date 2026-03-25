"""
Relevance model — scores how relevant a news item is to a specific market.
Returns score ∈ [0, 1] and an explanation list.
"""
from __future__ import annotations

import re
import time
from typing import List

from src.models.market_definition import MarketDefinition
from src.models.news_item import NewsItem


_SECONDS_PER_DAY = 86_400.0


class RelevanceModel:
    def score(
        self,
        market: MarketDefinition,
        item: NewsItem,
        entities: List[str] | None = None,
    ) -> tuple[float, list[str]]:
        """
        Score relevance of news item to market.
        Returns (score ∈ [0,1], explanation).
        """
        explanation: list[str] = []
        raw_score = 0.0
        max_score = 0.0

        # ── 1. Entity overlap (weight 0.35) ───────────────────────────────
        entity_weight = 0.35
        max_score += entity_weight
        if entities is None:
            entities = item.raw_entities

        market_entities_lower = {e.lower() for e in market.entities + market.aliases}
        matched_entities = [e for e in entities if e.lower() in market_entities_lower]
        if matched_entities:
            entity_score = min(1.0, len(matched_entities) / max(1, len(market.entities)))
            raw_score += entity_weight * entity_score
            explanation.append(f"Entity match: {matched_entities} (+{entity_weight * entity_score:.2f})")
        else:
            # Also try string search in title+body
            text = (item.title + " " + item.body).lower()
            for e in market.entities + market.aliases:
                if e.lower() in text:
                    raw_score += entity_weight * 0.7
                    explanation.append(f"Entity text match: '{e}' (+{entity_weight * 0.7:.2f})")
                    break

        # ── 2. Keyword overlap in title (weight 0.25) ─────────────────────
        kw_weight = 0.25
        max_score += kw_weight
        title_lower = item.title.lower()
        body_lower = item.body.lower()
        title_kw_hits = sum(1 for kw in market.keywords if kw.lower() in title_lower)
        body_kw_hits = sum(1 for kw in market.keywords if kw.lower() in body_lower)
        if market.keywords:
            kw_score = min(1.0, (title_kw_hits * 1.5 + body_kw_hits * 0.5) / len(market.keywords))
            raw_score += kw_weight * kw_score
            if kw_score > 0:
                explanation.append(
                    f"Keyword match: {title_kw_hits} title / {body_kw_hits} body hits (+{kw_weight * kw_score:.2f})"
                )

        # ── 3. Event-type compatibility (weight 0.15) ─────────────────────
        et_weight = 0.15
        max_score += et_weight
        event_type_keywords = self._event_type_keywords(market.event_type)
        et_hits = sum(1 for kw in event_type_keywords if kw in title_lower or kw in body_lower)
        if et_hits > 0:
            et_score = min(1.0, et_hits / max(1, len(event_type_keywords)))
            raw_score += et_weight * et_score
            explanation.append(f"Event type '{market.event_type}': +{et_weight * et_score:.2f}")

        # ── 4. Catalyst match (weight 0.15) ───────────────────────────────
        cat_weight = 0.15
        max_score += cat_weight
        catalyst_kw = self._catalyst_keywords(market.catalyst_tags)
        cat_hits = sum(1 for kw in catalyst_kw if kw in title_lower or kw in body_lower)
        if cat_hits > 0:
            cat_score = min(1.0, cat_hits / max(1, len(catalyst_kw)))
            raw_score += cat_weight * cat_score
            explanation.append(f"Catalyst match: +{cat_weight * cat_score:.2f}")

        # ── 5. Deadline proximity (weight 0.10) ───────────────────────────
        dp_weight = 0.10
        max_score += dp_weight
        now = item.ts if item.ts > 0 else time.time()
        days_to_deadline = (market.deadline_ts - now) / _SECONDS_PER_DAY
        if 0 < days_to_deadline < 30:
            # Boost relevance as deadline approaches
            proximity_score = max(0.0, 1.0 - days_to_deadline / 30.0)
            raw_score += dp_weight * proximity_score
            explanation.append(f"Deadline proximity ({days_to_deadline:.0f}d): +{dp_weight * proximity_score:.2f}")

        # Normalize to [0, 1]
        score = raw_score / max_score if max_score > 0 else 0.0
        return round(min(1.0, score), 4), explanation

    def _event_type_keywords(self, event_type: str) -> list[str]:
        mapping = {
            "macro": ["inflation", "gdp", "interest rate", "fed", "central bank", "employment", "cpi", "fomc"],
            "election": ["election", "vote", "candidate", "poll", "ballot", "campaign", "primary"],
            "regulatory": ["regulation", "approved", "rejected", "ruling", "decision", "law", "policy", "order"],
            "geopolitical": ["war", "ceasefire", "sanctions", "treaty", "military", "conflict", "peace"],
            "crypto": ["bitcoin", "ethereum", "blockchain", "crypto", "token", "defi", "nft"],
            "sports": ["game", "match", "championship", "tournament", "season", "playoff"],
        }
        return mapping.get(event_type.lower(), [])

    def _catalyst_keywords(self, catalyst_tags: list[str]) -> list[str]:
        mapping = {
            "fomc_meeting": ["fomc", "fed meeting", "rate decision", "rate vote"],
            "fed_statement": ["federal reserve", "fed statement", "fed chair", "powell"],
            "cpi_release": ["cpi", "consumer price", "inflation data"],
            "jobs_report": ["nonfarm payroll", "unemployment rate", "jobs report", "labor"],
            "earnings": ["earnings", "revenue", "eps", "quarterly results"],
            "election_day": ["election day", "votes counted", "polls close"],
            "executive_order": ["executive order", "presidential order", "white house order"],
            "white_house_statement": ["white house", "press secretary", "presidential statement"],
            "trade_announcement": ["trade deal", "tariff announcement", "trade agreement"],
            "peace_summit": ["peace summit", "peace talks", "diplomatic meeting"],
            "diplomatic_statement": ["diplomatic", "foreign minister", "state department"],
            "gdp_release": ["gdp", "gross domestic product", "economic growth"],
            "nber_announcement": ["nber", "recession declared", "economic cycle"],
        }
        result = []
        for tag in catalyst_tags:
            result.extend(mapping.get(tag, [tag.replace("_", " ")]))
        return result
