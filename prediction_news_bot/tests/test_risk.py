"""Tests for RiskEngine."""
import time
import pytest
from unittest.mock import MagicMock
from src.config import Config
from src.models.belief_state import TradeDecision
from src.models.market_definition import OrderBookSnapshot
from src.risk.risk_engine import RiskEngine


@pytest.fixture
def cfg():
    return Config(
        MIN_CREDIBILITY=0.65,
        MIN_RELEVANCE=0.55,
        MAX_TRADE_NOTIONAL=100.0,
        MAX_MARKET_EXPOSURE=300.0,
        MIN_BOOK_DEPTH=5.0,
        FEE_RATE=0.02,
        BOOK_STALE_SECONDS=30.0,
    )


@pytest.fixture
def engine(cfg):
    return RiskEngine(cfg)


@pytest.fixture
def good_decision():
    return TradeDecision(
        ts=time.time(), market_id="m",
        action="buy_yes", side="yes",
        price=0.60, size=50.0,
        expected_edge=0.05, confidence=0.75,
        reasons=["test"], risk_flags=[],
    )


@pytest.fixture
def good_book():
    return OrderBookSnapshot(
        ts=time.time(), market_id="m",
        yes_bid=0.58, yes_ask=0.62,
        no_bid=0.38, no_ask=0.42,
        yes_bid_size=100, yes_ask_size=100,
        no_bid_size=100, no_ask_size=100,
    )


@pytest.fixture
def portfolio_mock():
    p = MagicMock()
    p.market_exposure.return_value = 0.0
    p.get_cash.return_value = 10000.0
    return p


def test_approve_good_trade(engine, good_decision, good_book, portfolio_mock):
    ok, flags = engine.validate(good_decision, portfolio_mock, good_book, 0.90, 0.80)
    assert ok
    assert flags == []


def test_reject_low_credibility(engine, good_decision, good_book, portfolio_mock):
    ok, flags = engine.validate(good_decision, portfolio_mock, good_book, 0.50, 0.80)
    assert not ok
    assert any("LOW_CREDIBILITY" in f for f in flags)


def test_reject_low_relevance(engine, good_decision, good_book, portfolio_mock):
    ok, flags = engine.validate(good_decision, portfolio_mock, good_book, 0.90, 0.40)
    assert not ok
    assert any("LOW_RELEVANCE" in f for f in flags)


def test_reject_stale_book(engine, good_decision, portfolio_mock):
    stale = OrderBookSnapshot(
        ts=time.time() - 60, market_id="m",
        yes_bid=0.58, yes_ask=0.62,
        no_bid=0.38, no_ask=0.42,
        yes_bid_size=100, yes_ask_size=100,
        no_bid_size=100, no_ask_size=100,
        is_stale=True,
    )
    ok, flags = engine.validate(good_decision, portfolio_mock, stale, 0.90, 0.80)
    assert not ok


def test_reject_insufficient_depth(engine, portfolio_mock):
    shallow_decision = TradeDecision(
        ts=time.time(), market_id="m",
        action="buy_yes", side="yes",
        price=0.60, size=50.0,
        expected_edge=0.05, confidence=0.75,
        reasons=[], risk_flags=[],
    )
    shallow_book = OrderBookSnapshot(
        ts=time.time(), market_id="m",
        yes_bid=0.58, yes_ask=0.62,
        no_bid=0.38, no_ask=0.42,
        yes_bid_size=1.0, yes_ask_size=1.0,   # below MIN_BOOK_DEPTH
        no_bid_size=1.0, no_ask_size=1.0,
    )
    ok, flags = engine.validate(shallow_decision, portfolio_mock, shallow_book, 0.90, 0.80)
    assert not ok
    assert any("INSUFFICIENT_DEPTH" in f for f in flags)


def test_size_capped_at_max(engine, good_book, portfolio_mock):
    oversized = TradeDecision(
        ts=time.time(), market_id="m",
        action="buy_yes", side="yes",
        price=0.60, size=999.0,   # way over max
        expected_edge=0.05, confidence=0.75,
        reasons=[], risk_flags=[],
    )
    ok, flags = engine.validate(oversized, portfolio_mock, good_book, 0.90, 0.80)
    assert ok
    assert oversized.size == pytest.approx(100.0)
    assert any("SIZE_CAPPED" in f for f in flags)


def test_hold_always_approved(engine, good_book, portfolio_mock):
    hold = TradeDecision(
        ts=time.time(), market_id="m",
        action="hold", side=None,
        price=None, size=0.0,
        expected_edge=0.0, confidence=0.3,
        reasons=[], risk_flags=[],
    )
    ok, flags = engine.validate(hold, portfolio_mock, good_book, 0.0, 0.0)
    assert ok
