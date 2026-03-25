"""Tests for PricingEngine."""
import time
import pytest
from src.config import Config
from src.models.belief_state import LatentBeliefState
from src.models.market_definition import OrderBookSnapshot
from src.pricing.pricing_engine import PricingEngine


@pytest.fixture
def cfg():
    return Config(FEE_RATE=0.02, SLIPPAGE_BUFFER=0.01, UNCERTAINTY_PENALTY_K=1.0)


@pytest.fixture
def engine(cfg):
    return PricingEngine(cfg)


@pytest.fixture
def state_at_70():
    from src.models.belief_state import logit
    s = LatentBeliefState.initialize("m", time.time(), 0.10)
    s.logodds = logit(0.70)
    return s


@pytest.fixture
def tight_book():
    # yes_ask=0.55: raw edge = 0.70 - 0.55 = 0.15, total cost = fee(0.02)+slip(0.01)+sigma(0.10) = 0.13 → net +0.02
    return OrderBookSnapshot(
        ts=time.time(), market_id="m",
        yes_bid=0.53, yes_ask=0.55,
        no_bid=0.45, no_ask=0.47,
        yes_bid_size=100, yes_ask_size=100,
        no_bid_size=100, no_ask_size=100,
    )


def test_fair_yes_correct(engine, state_at_70):
    assert engine.fair_yes(state_at_70) == pytest.approx(0.70, abs=0.001)


def test_fair_no_complements(engine, state_at_70):
    assert engine.fair_yes(state_at_70) + engine.fair_no(state_at_70) == pytest.approx(1.0)


def test_buy_yes_edge_positive_when_underpriced(engine, state_at_70, tight_book):
    """Fair=0.70, ask=0.65 → raw edge=0.05 > costs."""
    edges = engine.compute_edges(state_at_70, tight_book)
    assert edges["buy_yes"] > 0
    assert edges["buy_no"] < 0  # fair_no=0.30, no_ask=0.37 → negative


def test_edge_decreases_with_uncertainty(engine, tight_book):
    """Higher uncertainty_std should reduce net edge."""
    from src.models.belief_state import logit, LatentBeliefState
    state_low = LatentBeliefState.initialize("m", time.time(), 0.05)
    state_low.logodds = logit(0.70)
    state_high = LatentBeliefState.initialize("m", time.time(), 0.25)
    state_high.logodds = logit(0.70)
    edges_low = engine.compute_edges(state_low, tight_book)
    edges_high = engine.compute_edges(state_high, tight_book)
    assert edges_low["buy_yes"] > edges_high["buy_yes"]


def test_hold_when_no_edge(engine):
    """When fair = market mid, edge should be negative (costs eat it all)."""
    from src.models.belief_state import logit, LatentBeliefState
    state = LatentBeliefState.initialize("m", time.time(), 0.10)
    state.logodds = logit(0.50)
    book = OrderBookSnapshot(
        ts=time.time(), market_id="m",
        yes_bid=0.48, yes_ask=0.52,
        no_bid=0.48, no_ask=0.52,
        yes_bid_size=100, yes_ask_size=100,
        no_bid_size=100, no_ask_size=100,
    )
    edges = engine.compute_edges(state, book)
    assert edges["best_action"] == "hold"


def test_size_from_confidence(engine):
    assert engine.size_from_confidence(1.0) == engine.config.MAX_TRADE_NOTIONAL
    assert engine.size_from_confidence(0.5) == pytest.approx(50.0)
    assert engine.size_from_confidence(0.0) == 0.0
