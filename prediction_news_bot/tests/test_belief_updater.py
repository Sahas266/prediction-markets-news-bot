"""Tests for BeliefUpdater."""
import math
import time
import pytest
from src.config import Config
from src.models.belief_state import LatentBeliefState, sigmoid
from src.models.market_definition import MarketDefinition, MarketMicrostructure, OrderBookSnapshot
from src.models.news_item import NewsImpactFeatures
from src.signal.belief_updater import BeliefUpdater


@pytest.fixture
def cfg():
    return Config(ALPHA=0.5)


@pytest.fixture
def updater(cfg):
    return BeliefUpdater(cfg)


@pytest.fixture
def state():
    return LatentBeliefState.initialize("m", ts=time.time(), initial_uncertainty_std=0.3)


@pytest.fixture
def micro():
    snap = OrderBookSnapshot(
        ts=time.time(), market_id="m",
        yes_bid=0.48, yes_ask=0.52,
        no_bid=0.48, no_ask=0.52,
        yes_bid_size=100, yes_ask_size=100,
        no_bid_size=100, no_ask_size=100,
    )
    return MarketMicrostructure.compute(snap)


@pytest.fixture
def market():
    return MarketDefinition(
        market_id="m", venue="polymarket",
        title="Test", description="", resolution_rule="",
        event_type="macro", entities=["Fed"], aliases=[],
        keywords=["rate"], deadline_ts=time.time() + 86400,
        catalyst_tags=[],
    )


def test_background_update_no_drift(updater, state, micro):
    """With all beta=0, logodds should not change."""
    new_state = updater.apply_background_update(state, micro, {}, dt_seconds=5.0)
    assert new_state.logodds == pytest.approx(state.logodds)


def test_background_update_uncertainty_grows(updater, state, micro):
    """Uncertainty should grow slightly when idle."""
    new_state = updater.apply_background_update(state, micro, {}, dt_seconds=100.0)
    assert new_state.uncertainty_std > state.uncertainty_std


def test_news_jump_positive_direction(updater, state, market):
    features = NewsImpactFeatures(
        market_id="m", news_id="n1",
        relevance=0.9, credibility=0.9,
        direction=1.0, surprise=2.0, persistence=0.8,
        catalyst_match=1.0, related_market_confirmation=0.0,
    )
    jump, expl = updater.compute_news_jump(features, state, market)
    assert jump > 0
    assert len(expl) > 0


def test_news_jump_negative_direction(updater, state, market):
    features = NewsImpactFeatures(
        market_id="m", news_id="n2",
        relevance=0.9, credibility=0.9,
        direction=-1.0, surprise=2.0, persistence=0.8,
        catalyst_match=1.0, related_market_confirmation=0.0,
    )
    jump, _ = updater.compute_news_jump(features, state, market)
    assert jump < 0


def test_apply_news_jump_moves_probability(updater, state):
    state_after = updater.apply_news_jump(state, jump_logodds=1.0)
    assert state_after.fair_yes > 0.5


def test_apply_news_jump_shrinks_uncertainty(updater, state):
    state_after = updater.apply_news_jump(state, jump_logodds=1.0)
    assert state_after.uncertainty_std < state.uncertainty_std


def test_blend_with_market_moves_toward_market(updater, state):
    # Market implies 70% but model says 50%
    state_after = updater.blend_with_market(state, market_implied_yes=0.70, liquidity_score=0.8)
    assert state_after.fair_yes > state.fair_yes


def test_blend_no_change_when_liquidity_zero(updater, state):
    state_after = updater.blend_with_market(state, market_implied_yes=0.90, liquidity_score=0.0)
    assert state_after.logodds == pytest.approx(state.logodds)
