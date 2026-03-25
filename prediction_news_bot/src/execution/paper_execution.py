"""
Paper execution engine — simulates fills at market prices without real orders.
"""
from __future__ import annotations

import time
import uuid

from src.config import Config
from src.models.belief_state import Fill, TradeDecision
from src.models.market_definition import OrderBookSnapshot
from src.state.portfolio_state import PortfolioState


class PaperExecutionEngine:
    """
    Simulates aggressive taker fills at the current best ask/bid.
    All fills are marked is_paper=True and charged the configured fee rate.
    """

    def __init__(self, config: Config, portfolio: PortfolioState) -> None:
        self.config = config
        self.portfolio = portfolio
        self._fill_history: list[Fill] = []

    def submit_marketable_order(
        self,
        decision: TradeDecision,
        book: OrderBookSnapshot,
    ) -> Fill:
        """
        Simulate a taker fill for the given decision.
        Price = ask (for buys). Size may be reduced if insufficient depth.
        """
        side = decision.side  # "yes" or "no"
        if side == "yes":
            fill_price = book.yes_ask
            available_size = book.yes_ask_size
        else:
            fill_price = book.no_ask
            available_size = book.no_ask_size

        # Fill size capped by available depth
        fill_size = min(decision.size, available_size if available_size > 0 else decision.size)

        fee = fill_price * fill_size * self.config.FEE_RATE

        fill = Fill(
            fill_id=uuid.uuid4().hex,
            ts=time.time(),
            market_id=decision.market_id,
            side=side,
            price=fill_price,
            size=fill_size,
            fee=fee,
            order_id=uuid.uuid4().hex,
            is_paper=True,
        )

        self.portfolio.apply_fill(fill)
        self._fill_history.append(fill)
        return fill

    def get_fills(self) -> list[Fill]:
        return list(self._fill_history)

    def fill_count(self) -> int:
        return len(self._fill_history)
