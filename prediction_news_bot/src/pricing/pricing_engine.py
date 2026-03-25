"""
Pricing engine — converts latent belief state to executable fair value
and computes expected edge for YES/NO actions.
"""
from __future__ import annotations

from src.config import Config
from src.models.belief_state import LatentBeliefState, sigmoid
from src.models.market_definition import OrderBookSnapshot


class PricingEngine:
    def __init__(self, config: Config) -> None:
        self.config = config

    def fair_yes(self, state: LatentBeliefState) -> float:
        """Point estimate fair probability for YES."""
        return sigmoid(state.logodds)

    def fair_no(self, state: LatentBeliefState) -> float:
        """Point estimate fair probability for NO (= 1 - fair_yes)."""
        return 1.0 - self.fair_yes(state)

    def compute_edges(
        self,
        state: LatentBeliefState,
        book: OrderBookSnapshot,
        fee_rate: float | None = None,
        slippage_buffer: float | None = None,
    ) -> dict[str, float]:
        """
        Compute net expected edge for all possible actions.

        Edge formula (taker):
            buy_yes_edge = fair_yes - yes_ask - fee_rate - slippage - k·σ
            buy_no_edge  = fair_no  - no_ask  - fee_rate - slippage - k·σ

        Returns dict with keys: buy_yes, buy_no, best_action, best_edge.
        """
        cfg = self.config
        fee = fee_rate if fee_rate is not None else cfg.FEE_RATE
        slip = slippage_buffer if slippage_buffer is not None else cfg.SLIPPAGE_BUFFER
        k = cfg.UNCERTAINTY_PENALTY_K

        uncertainty_cost = k * state.uncertainty_std
        total_cost = fee + slip + uncertainty_cost

        f_yes = self.fair_yes(state)
        f_no = self.fair_no(state)

        buy_yes_edge = f_yes - book.yes_ask - total_cost
        buy_no_edge = f_no - book.no_ask - total_cost

        best_edge = max(buy_yes_edge, buy_no_edge)
        best_action = (
            "buy_yes" if buy_yes_edge >= buy_no_edge and buy_yes_edge > 0
            else "buy_no" if buy_no_edge > 0
            else "hold"
        )

        return {
            "buy_yes": round(buy_yes_edge, 6),
            "buy_no": round(buy_no_edge, 6),
            "best_action": best_action,
            "best_edge": round(best_edge, 6),
            "fair_yes": round(f_yes, 6),
            "fair_no": round(f_no, 6),
            "uncertainty_cost": round(uncertainty_cost, 6),
            "total_cost": round(total_cost, 6),
        }

    def size_from_confidence(self, confidence: float) -> float:
        """
        Kelly-inspired position sizing, capped by MAX_TRADE_NOTIONAL.
        Simple linear scaling: size = confidence × MAX_TRADE_NOTIONAL.
        """
        return round(min(self.config.MAX_TRADE_NOTIONAL, confidence * self.config.MAX_TRADE_NOTIONAL), 2)
