"""
Risk engine — validates trade decisions before execution.
Enforces position limits, credibility/relevance gates, book depth, and feed staleness.
"""
from __future__ import annotations

import time
from typing import TYPE_CHECKING

from src.config import Config
from src.models.belief_state import TradeDecision
from src.models.market_definition import OrderBookSnapshot

if TYPE_CHECKING:
    from src.state.portfolio_state import PortfolioState


class RiskEngine:
    def __init__(self, config: Config) -> None:
        self.config = config
        self._halted: bool = False
        self._halt_reason: str = ""

    # ── Trade validation ───────────────────────────────────────────────────

    def validate(
        self,
        decision: TradeDecision,
        portfolio: "PortfolioState",
        book: OrderBookSnapshot,
        credibility: float,
        relevance: float,
    ) -> tuple[bool, list[str]]:
        """
        Return (approved, risk_flags).
        Modifies decision.size in-place if exposure cap requires reduction.
        """
        flags: list[str] = []

        # Global halt
        if self._halted:
            flags.append(f"SYSTEM_HALT: {self._halt_reason}")
            return False, flags

        # Hold decisions need no further checks
        if decision.action == "hold":
            return True, flags

        # ── Credibility gate ──────────────────────────────────────────────
        if credibility < self.config.MIN_CREDIBILITY:
            flags.append(f"LOW_CREDIBILITY: {credibility:.2f} < {self.config.MIN_CREDIBILITY}")
            return False, flags

        # ── Relevance gate ────────────────────────────────────────────────
        if relevance < self.config.MIN_RELEVANCE:
            flags.append(f"LOW_RELEVANCE: {relevance:.2f} < {self.config.MIN_RELEVANCE}")
            return False, flags

        # ── Stale book ────────────────────────────────────────────────────
        if book.is_stale:
            flags.append("STALE_BOOK")
            return False, flags

        book_age = time.time() - book.ts
        if book_age > self.config.BOOK_STALE_SECONDS:
            flags.append(f"BOOK_TOO_OLD: {book_age:.0f}s > {self.config.BOOK_STALE_SECONDS}s")
            return False, flags

        # ── Book depth ────────────────────────────────────────────────────
        side_size = book.yes_ask_size if decision.side == "yes" else book.no_ask_size
        if side_size < self.config.MIN_BOOK_DEPTH:
            flags.append(f"INSUFFICIENT_DEPTH: {side_size:.2f} < {self.config.MIN_BOOK_DEPTH}")
            return False, flags

        # ── Notional cap ──────────────────────────────────────────────────
        if decision.size > self.config.MAX_TRADE_NOTIONAL:
            flags.append(f"SIZE_CAPPED: {decision.size:.2f} → {self.config.MAX_TRADE_NOTIONAL:.2f}")
            decision.size = self.config.MAX_TRADE_NOTIONAL

        # ── Exposure cap ──────────────────────────────────────────────────
        current_exposure = portfolio.market_exposure(decision.market_id)
        headroom = self.config.MAX_MARKET_EXPOSURE - current_exposure
        if headroom <= 0:
            flags.append(f"EXPOSURE_LIMIT_REACHED: {current_exposure:.2f}")
            return False, flags
        if decision.size > headroom:
            flags.append(f"EXPOSURE_REDUCED: {decision.size:.2f} → {headroom:.2f}")
            decision.size = headroom

        # ── Cash check (paper trading) ────────────────────────────────────
        cash = portfolio.get_cash()
        cost = (decision.price or 0.0) * decision.size * (1 + self.config.FEE_RATE)
        if cash < cost:
            flags.append(f"INSUFFICIENT_CASH: need {cost:.2f}, have {cash:.2f}")
            return False, flags

        return True, flags

    # ── Position sizing ────────────────────────────────────────────────────

    def max_size(self, market_id: str, confidence: float, liquidity: float) -> float:
        """Compute maximum allowed size for a new trade."""
        base = self.config.MAX_TRADE_NOTIONAL * confidence
        liquidity_adjusted = base * max(0.1, liquidity)
        return round(min(self.config.MAX_TRADE_NOTIONAL, liquidity_adjusted), 2)

    # ── System halt ───────────────────────────────────────────────────────

    def should_halt(self, system_state: dict) -> tuple[bool, list[str]]:
        """
        Check system-level conditions that warrant halting all trading.
        Returns (should_halt, reasons).
        """
        reasons: list[str] = []

        # Consecutive fill failures
        if system_state.get("consecutive_fill_failures", 0) >= 3:
            reasons.append("3 consecutive fill failures")

        # Total portfolio loss > 20%
        starting_cash = system_state.get("starting_cash", self.config.PAPER_STARTING_CASH)
        current_equity = system_state.get("current_equity", starting_cash)
        if starting_cash > 0 and (current_equity / starting_cash) < 0.80:
            reasons.append(f"Equity drawdown: {current_equity/starting_cash:.1%}")

        # Feed has been silent
        last_news_ts = system_state.get("last_news_ts", time.time())
        if time.time() - last_news_ts > 600:  # 10 minutes
            reasons.append("News feed silent > 10 minutes")

        if reasons:
            self._halted = True
            self._halt_reason = "; ".join(reasons)
            return True, reasons

        return False, []

    def reset_halt(self) -> None:
        self._halted = False
        self._halt_reason = ""
