"""Tests for data models."""
import math
import pytest
from src.models.belief_state import LatentBeliefState, logit, sigmoid, Position
from src.models.market_definition import OrderBookSnapshot, MarketMicrostructure
from src.models.news_item import NewsImpactFeatures


def test_sigmoid_logit_inverse():
    for p in [0.1, 0.3, 0.5, 0.7, 0.9]:
        assert abs(sigmoid(logit(p)) - p) < 1e-9


def test_latent_belief_state_init():
    state = LatentBeliefState.initialize("test-market", ts=1000.0)
    assert state.logodds == 0.0
    assert abs(state.fair_yes - 0.5) < 1e-9
    assert state.fair_yes + state.fair_no == pytest.approx(1.0)


def test_confidence_interval_sensible():
    state = LatentBeliefState.initialize("m", 0.0, initial_uncertainty_std=0.3)
    lo, hi = state.confidence_interval_yes()
    assert lo < 0.5 < hi
    assert hi - lo < 0.2  # should be narrow around 50%


def test_orderbook_binary_identity():
    snap = OrderBookSnapshot(
        ts=0, market_id="x",
        yes_bid=0.52, yes_ask=0.54,
        no_bid=0.46, no_ask=0.48,
        yes_bid_size=10, yes_ask_size=10,
        no_bid_size=10, no_ask_size=10,
    )
    assert snap.validate_binary_identity()


def test_orderbook_binary_identity_fails_on_bad_data():
    snap = OrderBookSnapshot(
        ts=0, market_id="x",
        yes_bid=0.60, yes_ask=0.70,
        no_bid=0.60, no_ask=0.70,
        yes_bid_size=10, yes_ask_size=10,
        no_bid_size=10, no_ask_size=10,
    )
    assert not snap.validate_binary_identity()


def test_microstructure_compute():
    snap = OrderBookSnapshot(
        ts=0, market_id="x",
        yes_bid=0.48, yes_ask=0.52,
        no_bid=0.48, no_ask=0.52,
        yes_bid_size=100, yes_ask_size=80,
        no_bid_size=80, no_ask_size=100,
    )
    micro = MarketMicrostructure.compute(snap)
    assert micro.spread_yes == pytest.approx(0.04)
    assert micro.mid_yes == pytest.approx(0.50)
    assert micro.imbalance == pytest.approx((100 - 80) / 180)
    assert 0 <= micro.liquidity_score <= 1


def test_news_impact_features_jump():
    features = NewsImpactFeatures(
        market_id="m", news_id="n",
        relevance=1.0, credibility=1.0,
        direction=1.0, surprise=1.0,
        persistence=1.0,
        catalyst_match=1.0,
        related_market_confirmation=0.0,
    )
    jump = features.jump_logodds(alpha=0.5)
    # α·1·1·1·log(2)·1 = 0.5 * log(2) ≈ 0.347
    assert abs(jump - 0.5 * math.log(2)) < 1e-9


def test_jump_zero_on_zero_relevance():
    features = NewsImpactFeatures(
        market_id="m", news_id="n",
        relevance=0.0, credibility=1.0,
        direction=1.0, surprise=2.0,
        persistence=1.0,
        catalyst_match=0.0,
        related_market_confirmation=0.0,
    )
    assert features.jump_logodds(0.5) == 0.0


def test_position_pnl():
    pos = Position(market_id="m", side="yes", size=10.0, avg_entry_price=0.60, ts_entered=0.0)
    assert pos.unrealized_pnl(current_fair=0.70) == pytest.approx(1.0)
    assert pos.unrealized_pnl(current_fair=0.50) == pytest.approx(-1.0)
