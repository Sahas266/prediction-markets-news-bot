"""
Surprise model — estimates how unexpected the news is (how much wasn't priced in).
Returns score ≥ 0 and an explanation list.
Higher surprise → larger jump magnitude.
"""
from __future__ import annotations

import time
from typing import Optional

from src.models.market_definition import MarketDefinition
from src.models.market_definition import MarketMicrostructure
from src.models.news_item import NewsItem
from src.models.belief_state import LatentBeliefState


# Unscheduled events that have a high base surprise
_UNSCHEDULED_INDICATORS = [
    "breaking", "breaking news", "just in", "flash", "emergency",
    "surprise", "unexpected", "shock", "unscheduled", "suddenly",
    "announces", "confirms", "reveals", "admits",
]

# Scheduled / consensus events that carry low base surprise
_SCHEDULED_INDICATORS = [
    "as expected", "in line with", "consensus", "forecast", "expected",
    "anticipated", "projected", "scheduled", "routine", "regular",
    "quarterly", "monthly report", "annual report",
]

# Rumor / unverified language (reduces incremental surprise vs. fresh rumor)
_RUMOR_INDICATORS = [
    "rumor", "rumoured", "sources say", "reportedly", "according to sources",
    "unconfirmed", "speculation", "whispers",
]

# Maximum minutes after which a news item is treated as stale
_MAX_NEWS_AGE_MINUTES = 30.0
# Minimum market move (log-odds) before we consider the market "already priced in"
_PRICED_IN_LOGODDS_THRESHOLD = 0.10


class SurpriseModel:
    def score(
        self,
        market: MarketDefinition,
        item: NewsItem,
        current_state: Optional[LatentBeliefState],
        micro: Optional[MarketMicrostructure],
        related_signals: dict,
    ) -> tuple[float, list[str]]:
        """
        Estimate how surprising the news is to this market.
        Returns (surprise ≥ 0, explanation).
        """
        explanation: list[str] = []
        text = (item.title + " " + item.body[:200]).lower()

        # ── Base surprise from scheduling ─────────────────────────────────
        is_scheduled = any(ind in text for ind in _SCHEDULED_INDICATORS)
        is_unscheduled = any(ind in text for ind in _UNSCHEDULED_INDICATORS)
        is_rumor = any(ind in text for ind in _RUMOR_INDICATORS)

        if is_unscheduled and not is_scheduled:
            base_surprise = 2.0
            explanation.append("Unscheduled / breaking news: base surprise=2.0")
        elif is_scheduled and not is_unscheduled:
            base_surprise = 0.3
            explanation.append("Scheduled/consensus event: base surprise=0.3")
        elif is_rumor:
            base_surprise = 0.8
            explanation.append("Rumor/unverified: base surprise=0.8")
        else:
            base_surprise = 1.0
            explanation.append("Neutral scheduling: base surprise=1.0")

        surprise = base_surprise

        # ── Staleness penalty ─────────────────────────────────────────────
        now = time.time()
        age_minutes = (now - item.ts) / 60.0
        if age_minutes > 5.0:
            stale_factor = max(0.2, 1.0 - (age_minutes / _MAX_NEWS_AGE_MINUTES))
            surprise *= stale_factor
            explanation.append(f"Stale news ({age_minutes:.1f}min): ×{stale_factor:.2f}")

        # ── Market already moved? (priced in) ─────────────────────────────
        if micro is not None and abs(micro.recent_return) > _PRICED_IN_LOGODDS_THRESHOLD:
            priced_in_factor = max(0.3, 1.0 - abs(micro.recent_return) / 0.5)
            surprise *= priced_in_factor
            explanation.append(
                f"Market pre-moved ({micro.recent_return:+.3f} log-odds): ×{priced_in_factor:.2f}"
            )

        # ── Repeated rumor penalty ─────────────────────────────────────────
        # If we've seen a recent jump in the same direction, reduce incremental surprise
        if current_state is not None and current_state.last_jump_ts is not None:
            minutes_since_jump = (now - current_state.last_jump_ts) / 60.0
            if minutes_since_jump < 60.0 and abs(current_state.last_jump_magnitude) > 0.05:
                repeat_factor = max(0.2, minutes_since_jump / 60.0)
                surprise *= repeat_factor
                explanation.append(
                    f"Recent jump {minutes_since_jump:.0f}min ago: repeat factor ×{repeat_factor:.2f}"
                )

        # ── Related market confirmation boost ──────────────────────────────
        related_move = related_signals.get("related_move", 0.0)
        if abs(related_move) > 0.05:
            confirmation_boost = min(0.5, abs(related_move) * 0.5)
            surprise += confirmation_boost
            explanation.append(f"Related market confirmation: +{confirmation_boost:.2f}")

        return round(max(0.0, surprise), 4), explanation
