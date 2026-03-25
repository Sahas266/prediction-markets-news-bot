"""Tests for PortfolioState."""
import tempfile
import time
import os
import pytest
from src.config import Config
from src.models.belief_state import Fill, LatentBeliefState
from src.state.portfolio_state import PortfolioState


@pytest.fixture
def portfolio():
    cfg = Config(PAPER_STARTING_CASH=5000.0)
    with tempfile.NamedTemporaryFile(suffix=".db", delete=False) as f:
        db_path = f.name
    try:
        ps = PortfolioState(cfg, db_path=db_path)
        yield ps
        ps.close()
    finally:
        os.unlink(db_path)


def test_starting_cash(portfolio):
    assert portfolio.get_cash() == pytest.approx(5000.0)


def test_apply_fill_debits_cash(portfolio):
    fill = Fill(
        fill_id="f1", ts=time.time(),
        market_id="m", side="yes",
        price=0.60, size=10.0, fee=0.12,
        order_id="o1", is_paper=True,
    )
    portfolio.apply_fill(fill)
    # 5000 - (0.60 * 10 + 0.12) = 5000 - 6.12 = 4993.88
    assert portfolio.get_cash() == pytest.approx(4993.88)


def test_apply_fill_creates_position(portfolio):
    fill = Fill(
        fill_id="f2", ts=time.time(),
        market_id="m2", side="yes",
        price=0.55, size=20.0, fee=0.22,
        order_id="o2", is_paper=True,
    )
    portfolio.apply_fill(fill)
    pos = portfolio.get_position("m2")
    assert pos is not None
    assert pos.size == pytest.approx(20.0)
    assert pos.avg_entry_price == pytest.approx(0.55)


def test_market_exposure(portfolio):
    fill = Fill(
        fill_id="f3", ts=time.time(),
        market_id="m3", side="yes",
        price=0.70, size=50.0, fee=0.70,
        order_id="o3", is_paper=True,
    )
    portfolio.apply_fill(fill)
    assert portfolio.market_exposure("m3") == pytest.approx(0.70 * 50.0)


def test_belief_state_roundtrip(portfolio):
    state = LatentBeliefState.initialize("m-test", ts=time.time())
    state.logodds = 0.5
    portfolio.save_belief_state(state)
    loaded = portfolio.get_belief_state("m-test")
    assert loaded is not None
    assert loaded.logodds == pytest.approx(0.5)


def test_get_or_init_creates_state(portfolio):
    state = portfolio.get_or_init_belief_state("new-market")
    assert state is not None
    assert state.logodds == 0.0   # initialized at 50%


def test_mark_to_market_profit(portfolio):
    fill = Fill(
        fill_id="f4", ts=time.time(),
        market_id="m4", side="yes",
        price=0.60, size=10.0, fee=0.12,
        order_id="o4", is_paper=True,
    )
    portfolio.apply_fill(fill)
    pnl = portfolio.mark_to_market("m4", fair_yes=0.70)
    assert pnl == pytest.approx(1.0)


def test_position_averaging(portfolio):
    """Two fills at different prices should average correctly."""
    for i, (price, size) in enumerate([(0.60, 10.0), (0.80, 10.0)]):
        fill = Fill(
            fill_id=f"f{i}", ts=time.time(),
            market_id="avg-market", side="yes",
            price=price, size=size, fee=0.0,
            order_id=f"o{i}", is_paper=True,
        )
        portfolio.apply_fill(fill)
    pos = portfolio.get_position("avg-market")
    assert pos.size == pytest.approx(20.0)
    assert pos.avg_entry_price == pytest.approx(0.70)
