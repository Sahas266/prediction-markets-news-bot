"""
Replay runner — replays historical news through the full signal pipeline.
Used for both offline backtesting and Phase 1 dry-run validation.
"""
from __future__ import annotations

import copy
import time
from dataclasses import dataclass
from typing import Dict, List, Optional

from src.config import Config
from src.models.belief_state import LatentBeliefState, TradeDecision
from src.models.market_definition import MarketDefinition, MarketMicrostructure, OrderBookSnapshot
from src.models.news_item import NewsImpactFeatures, NewsItem
from src.registry.market_registry import MarketRegistry
from src.news.deduper import NewsDeduper
from src.news.entity_linker import EntityLinker
from src.signal.relevance_model import RelevanceModel
from src.signal.source_ranker import SourceRanker
from src.signal.direction_model import DirectionModel
from src.signal.surprise_model import SurpriseModel
from src.signal.belief_updater import BeliefUpdater
from src.pricing.pricing_engine import PricingEngine
from src.logging.decision_logger import DecisionLogger


@dataclass
class ReplayEvent:
    """A single processed event from the replay."""
    news_item: NewsItem
    market_id: str
    features: NewsImpactFeatures
    jump_logodds: float
    state_before: LatentBeliefState
    state_after: LatentBeliefState
    decision: TradeDecision
    book: Optional[OrderBookSnapshot]
    edges: dict


class ReplayRunner:
    """
    Processes a stream of news items through the full pipeline.
    Can be used in dry-run mode (no execution) or wired to paper execution.
    """

    def __init__(
        self,
        config: Config,
        registry: MarketRegistry,
        logger: DecisionLogger,
    ) -> None:
        self.config = config
        self.registry = registry
        self.logger = logger

        self.deduper = NewsDeduper()
        self.entity_linker = EntityLinker(registry)
        self.relevance_model = RelevanceModel()
        self.source_ranker = SourceRanker()
        self.direction_model = DirectionModel()
        self.surprise_model = SurpriseModel()
        self.belief_updater = BeliefUpdater(config)
        self.pricing_engine = PricingEngine(config)

        # Belief states keyed by market_id
        self._states: Dict[str, LatentBeliefState] = {}

    # ── State management ──────────────────────────────────────────────────

    def get_or_init_state(self, market_id: str) -> LatentBeliefState:
        if market_id not in self._states:
            self._states[market_id] = LatentBeliefState.initialize(
                market_id, time.time(), self.config.INITIAL_UNCERTAINTY_STD
            )
        return self._states[market_id]

    def set_state(self, state: LatentBeliefState) -> None:
        self._states[state.market_id] = state

    # ── Main processing ───────────────────────────────────────────────────

    def process_news_item(
        self,
        item: NewsItem,
        books: Optional[Dict[str, OrderBookSnapshot]] = None,
    ) -> List[ReplayEvent]:
        """
        Process one news item against all candidate markets.
        Returns a list of ReplayEvents (one per affected market).
        """
        # Dedup check
        if self.deduper.is_duplicate(item):
            return []
        self.deduper._register(item)
        self.logger.log_news(item)

        # Entity extraction + candidate markets
        entities = self.entity_linker.extract_entities(item)
        candidate_ids = self.entity_linker.map_to_markets(item, entities)

        if not candidate_ids:
            return []

        events: List[ReplayEvent] = []

        for market_id in candidate_ids:
            try:
                market = self.registry.get_market(market_id)
            except KeyError:
                continue

            book = (books or {}).get(market_id) or self._make_default_book(market_id)
            micro = MarketMicrostructure.compute(book)

            state = self.get_or_init_state(market_id)

            # ── Relevance gate ────────────────────────────────────────────
            relevance, rel_expl = self.relevance_model.score(market, item, entities)
            if relevance < self.config.MIN_RELEVANCE:
                self.logger.log_skip(item, market_id, "low_relevance", rel_expl)
                continue

            # ── Credibility gate ──────────────────────────────────────────
            credibility, cred_expl = self.source_ranker.credibility(item)
            if credibility < self.config.MIN_CREDIBILITY:
                self.logger.log_skip(item, market_id, "low_credibility", cred_expl)
                continue

            # ── Scoring ───────────────────────────────────────────────────
            direction, dir_expl = self.direction_model.score(market, item)
            surprise, surp_expl = self.surprise_model.score(market, item, state, micro, {})
            persistence = self._estimate_persistence(item, market)
            catalyst_match = self._compute_catalyst_match(item, market)

            features = NewsImpactFeatures(
                market_id=market_id,
                news_id=item.news_id,
                relevance=relevance,
                credibility=credibility,
                direction=direction,
                surprise=surprise,
                persistence=persistence,
                catalyst_match=catalyst_match,
                related_market_confirmation=0.0,
                explanation=rel_expl + cred_expl + dir_expl + surp_expl,
            )

            # ── Belief update ─────────────────────────────────────────────
            jump, jump_expl = self.belief_updater.compute_news_jump(features, state, market)
            state_before = copy.copy(state)
            state = self.belief_updater.apply_news_jump(state, jump)
            state = self.belief_updater.blend_with_market(
                state,
                market_implied_yes=book.mid_yes,
                liquidity_score=micro.liquidity_score,
            )
            self.set_state(state)

            # ── Pricing + decision ────────────────────────────────────────
            edges = self.pricing_engine.compute_edges(state, book)
            decision = self._decide_trade(market_id, state, book, edges, features)

            # ── Log ───────────────────────────────────────────────────────
            self.logger.log_belief_state(state, trigger_news_id=item.news_id)
            self.logger.log_decision(item, market, state_before, state, features, jump, decision)

            events.append(
                ReplayEvent(
                    news_item=item,
                    market_id=market_id,
                    features=features,
                    jump_logodds=jump,
                    state_before=state_before,
                    state_after=state,
                    decision=decision,
                    book=book,
                    edges=edges,
                )
            )

        return events

    def process_many(
        self,
        items: List[NewsItem],
        books: Optional[Dict[str, OrderBookSnapshot]] = None,
    ) -> List[ReplayEvent]:
        all_events = []
        for item in sorted(items, key=lambda x: x.ts):
            events = self.process_news_item(item, books)
            all_events.extend(events)
        return all_events

    # ── Decision policy ───────────────────────────────────────────────────

    def _decide_trade(
        self,
        market_id: str,
        state: LatentBeliefState,
        book: OrderBookSnapshot,
        edges: dict,
        features: NewsImpactFeatures,
    ) -> TradeDecision:
        cfg = self.config
        confidence = min(
            1.0,
            0.35 * features.relevance
            + 0.30 * features.credibility
            + 0.20 * min(features.surprise / 2.0, 1.0)
            + 0.15 * features.persistence,
        )

        if (
            edges["buy_yes"] > cfg.MIN_EDGE
            and features.direction > cfg.MIN_DIRECTION_ABS
        ):
            return TradeDecision(
                ts=time.time(),
                market_id=market_id,
                action="buy_yes",
                side="yes",
                price=book.yes_ask,
                size=self.pricing_engine.size_from_confidence(confidence),
                expected_edge=edges["buy_yes"],
                confidence=confidence,
                reasons=features.explanation,
                risk_flags=[],
            )

        if (
            edges["buy_no"] > cfg.MIN_EDGE
            and features.direction < -cfg.MIN_DIRECTION_ABS
        ):
            return TradeDecision(
                ts=time.time(),
                market_id=market_id,
                action="buy_no",
                side="no",
                price=book.no_ask,
                size=self.pricing_engine.size_from_confidence(confidence),
                expected_edge=edges["buy_no"],
                confidence=confidence,
                reasons=features.explanation,
                risk_flags=[],
            )

        return TradeDecision(
            ts=time.time(),
            market_id=market_id,
            action="hold",
            side=None,
            price=None,
            size=0.0,
            expected_edge=max(edges["buy_yes"], edges["buy_no"]),
            confidence=confidence,
            reasons=features.explanation,
            risk_flags=[],
        )

    # ── Helpers ───────────────────────────────────────────────────────────

    def _estimate_persistence(
        self, item: NewsItem, market: MarketDefinition
    ) -> float:
        """Heuristic persistence based on source type and catalyst match."""
        persistence_by_source = {
            "official": 0.90,
            "wire": 0.75,
            "major_media": 0.60,
            "social": 0.35,
            "blog": 0.25,
        }
        return persistence_by_source.get(item.source_type, 0.50)

    def _compute_catalyst_match(
        self, item: NewsItem, market: MarketDefinition
    ) -> float:
        """Score catalyst tag overlap."""
        if not market.catalyst_tags:
            return 0.0
        text = (item.title + " " + item.body[:200]).lower()
        hits = sum(1 for tag in market.catalyst_tags if tag.replace("_", " ") in text)
        return min(1.0, hits / len(market.catalyst_tags))

    @staticmethod
    def _make_default_book(market_id: str) -> OrderBookSnapshot:
        return OrderBookSnapshot(
            ts=time.time(),
            market_id=market_id,
            yes_bid=0.49, yes_ask=0.51,
            no_bid=0.49, no_ask=0.51,
            yes_bid_size=10.0, yes_ask_size=10.0,
            no_bid_size=10.0, no_ask_size=10.0,
            is_stale=True,
        )
