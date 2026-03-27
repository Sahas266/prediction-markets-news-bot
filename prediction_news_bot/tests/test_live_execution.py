"""Tests for LiveExecutionEngine (dry-run mode — no network calls)."""
import time
import uuid
import pytest

from src.config import Config
from src.execution.live_execution import LiveExecutionEngine
from src.models.belief_state import TradeDecision
from src.models.market_definition import MarketDefinition, OrderBookSnapshot


# ── Fixtures ──────────────────────────────────────────────────────────────────

class _FakePortfolio:
    """Minimal portfolio stub for testing."""
    def __init__(self):
        self.fills = []
        self.cash = 10_000.0

    def apply_fill(self, fill):
        self.fills.append(fill)
        self.cash -= fill.price * fill.size + fill.fee

    def get_cash(self):
        return self.cash


class _FakeRegistry:
    """Registry stub that returns a single pre-configured market."""
    def __init__(self, market: MarketDefinition):
        self._market = market

    def get_market(self, market_id: str):
        return self._market if self._market.market_id == market_id else None


def _make_market(token_id_yes="0xabc123", token_id_no="0xdef456"):
    return MarketDefinition(
        market_id="test-market",
        venue="polymarket",
        title="Test market",
        description="",
        resolution_rule="",
        event_type="macro",
        entities=["Fed"],
        aliases=[],
        keywords=["rate"],
        deadline_ts=time.time() + 86400,
        catalyst_tags=[],
        token_id_yes=token_id_yes,
        token_id_no=token_id_no,
    )


def _make_book():
    return OrderBookSnapshot(
        ts=time.time(),
        market_id="test-market",
        yes_bid=0.60,
        yes_ask=0.62,
        no_bid=0.38,
        no_ask=0.40,
        yes_bid_size=200.0,
        yes_ask_size=200.0,
        no_bid_size=200.0,
        no_ask_size=200.0,
    )


def _make_decision(side="yes", size=50.0, price=0.62):
    return TradeDecision(
        ts=time.time(),
        market_id="test-market",
        action="buy_yes" if side == "yes" else "buy_no",
        side=side,
        price=price,
        size=size,
        expected_edge=0.06,
        confidence=0.75,
        reasons=["test"],
        risk_flags=[],
    )


@pytest.fixture
def cfg():
    return Config(FEE_RATE=0.02, POLYGON_PRIVATE_KEY="", MIN_MATIC_BALANCE=0.10)


@pytest.fixture
def engine(cfg):
    portfolio = _FakePortfolio()
    registry = _FakeRegistry(_make_market())
    return LiveExecutionEngine(cfg, portfolio, registry, dry_run=True)


# ── Tests ─────────────────────────────────────────────────────────────────────

def test_dry_run_returns_fill(engine):
    """Dry-run mode should return a Fill without hitting any network."""
    decision = _make_decision()
    book = _make_book()
    fill = engine.submit_marketable_order(decision, book)
    assert fill is not None
    assert fill.market_id == "test-market"
    assert fill.side == "yes"
    assert fill.is_paper is False  # live (dry-run) fill is not paper


def test_dry_run_fill_price_is_ask(engine):
    book = _make_book()
    decision = _make_decision(side="yes")
    fill = engine.submit_marketable_order(decision, book)
    assert fill.price == pytest.approx(book.yes_ask)


def test_dry_run_no_fill_buy_uses_no_ask(engine):
    book = _make_book()
    decision = _make_decision(side="no", price=0.40)
    fill = engine.submit_marketable_order(decision, book)
    assert fill.price == pytest.approx(book.no_ask)


def test_dry_run_fee_computed(engine):
    book = _make_book()
    decision = _make_decision(size=100.0, price=book.yes_ask)
    fill = engine.submit_marketable_order(decision, book)
    expected_fee = book.yes_ask * 100.0 * 0.02
    assert fill.fee == pytest.approx(expected_fee)


def test_dry_run_fill_size_capped_by_depth(engine):
    """Fill size should not exceed available book depth."""
    book = _make_book()
    book.yes_ask_size = 30.0  # thin book
    decision = _make_decision(size=100.0)  # want more than available
    fill = engine.submit_marketable_order(decision, book)
    assert fill.size == pytest.approx(30.0)


def test_dry_run_portfolio_updated(engine):
    book = _make_book()
    decision = _make_decision(size=50.0)
    initial_cash = engine.portfolio.get_cash()
    engine.submit_marketable_order(decision, book)
    assert engine.portfolio.get_cash() < initial_cash  # cash decreased
    assert len(engine.portfolio.fills) == 1


def test_dry_run_order_id_prefixed_dry(engine):
    book = _make_book()
    fill = engine.submit_marketable_order(_make_decision(), book)
    assert fill.order_id.startswith("DRY_")


def test_fill_count_increments(engine):
    book = _make_book()
    assert engine.fill_count() == 0
    engine.submit_marketable_order(_make_decision(), book)
    assert engine.fill_count() == 1
    engine.submit_marketable_order(_make_decision(), book)
    assert engine.fill_count() == 2


def test_missing_token_id_dry_run_still_works(cfg):
    """In dry-run, missing token_id is shown in log but does not block."""
    portfolio = _FakePortfolio()
    registry = _FakeRegistry(_make_market(token_id_yes=None, token_id_no=None))
    engine = LiveExecutionEngine(cfg, portfolio, registry, dry_run=True)
    fill = engine.submit_marketable_order(_make_decision(), _make_book())
    # Dry-run proceeds regardless (it just logs "NOT_SET")
    assert fill is not None


def test_unknown_market_raises(engine):
    """Submitting for an unknown market_id should raise ValueError."""
    decision = _make_decision()
    decision.market_id = "nonexistent-market"
    with pytest.raises(ValueError, match="Unknown market"):
        engine.submit_marketable_order(decision, _make_book())


def test_preflight_flags_missing_token_id(cfg):
    """preflight_check should flag markets with missing token IDs."""
    portfolio = _FakePortfolio()
    market = _make_market(token_id_yes=None, token_id_no=None)
    registry = _FakeRegistry(market)
    engine = LiveExecutionEngine(cfg, portfolio, registry, dry_run=True)
    decision = _make_decision()
    reasons = engine.preflight_check(decision, market)
    assert any("NO_TOKEN_ID" in r for r in reasons)


def test_consecutive_errors_counter(cfg):
    """reset_error_count should clear the counter."""
    portfolio = _FakePortfolio()
    registry = _FakeRegistry(_make_market())
    engine = LiveExecutionEngine(cfg, portfolio, registry, dry_run=True)
    engine._consecutive_errors = 2
    engine.reset_error_count()
    assert engine.consecutive_errors() == 0


def test_get_fills_returns_copy(engine):
    book = _make_book()
    engine.submit_marketable_order(_make_decision(), book)
    fills = engine.get_fills()
    fills.clear()
    assert engine.fill_count() == 1  # original not mutated
