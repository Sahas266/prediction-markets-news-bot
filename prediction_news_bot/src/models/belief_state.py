"""Latent belief state and trade decision models."""
from dataclasses import dataclass, field
from typing import List, Optional
import math


def sigmoid(x: float) -> float:
    """Numerically stable sigmoid."""
    if x >= 0:
        return 1.0 / (1.0 + math.exp(-x))
    e = math.exp(x)
    return e / (1.0 + e)


def logit(p: float) -> float:
    """Log-odds of probability p. Clamps p away from 0 and 1."""
    p = max(1e-6, min(1 - 1e-6, p))
    return math.log(p / (1.0 - p))


@dataclass
class LatentBeliefState:
    market_id: str
    ts: float
    logodds: float                          # X_t — latent log-odds of YES
    uncertainty_std: float                  # one-sigma band in log-odds space
    last_model_update_ts: float
    regime: str = "normal"                  # "normal", "high_uncertainty", "post_jump", "near_deadline"
    last_jump_ts: Optional[float] = None
    last_jump_magnitude: float = 0.0
    driver_tags: List[str] = field(default_factory=list)

    @property
    def fair_yes(self) -> float:
        """Point estimate fair probability of YES."""
        return sigmoid(self.logodds)

    @property
    def fair_no(self) -> float:
        return 1.0 - self.fair_yes

    def confidence_interval_yes(self) -> tuple[float, float]:
        """Approximate 68% CI for fair_yes (one sigma in log-odds)."""
        lo = sigmoid(self.logodds - self.uncertainty_std)
        hi = sigmoid(self.logodds + self.uncertainty_std)
        return lo, hi

    @classmethod
    def initialize(cls, market_id: str, ts: float, initial_uncertainty_std: float = 0.30) -> "LatentBeliefState":
        """New market starts at 50% (log-odds=0) with moderate uncertainty."""
        return cls(
            market_id=market_id,
            ts=ts,
            logodds=0.0,
            uncertainty_std=initial_uncertainty_std,
            last_model_update_ts=ts,
        )


@dataclass
class TradeDecision:
    ts: float
    market_id: str
    action: str              # "buy_yes", "buy_no", "hold"
    side: Optional[str]      # "yes" or "no"
    price: Optional[float]   # intended execution price
    size: float              # dollar notional
    expected_edge: float     # net expected edge after fees + slippage + uncertainty penalty
    confidence: float        # [0, 1]
    reasons: List[str]
    risk_flags: List[str]


@dataclass
class Position:
    market_id: str
    side: str                   # "yes" or "no"
    size: float                 # contracts (= dollar notional at entry price)
    avg_entry_price: float
    ts_entered: float
    realized_pnl: float = 0.0

    def unrealized_pnl(self, current_fair: float) -> float:
        """Mark-to-model PnL. current_fair is fair_yes for YES positions."""
        if self.side == "yes":
            return self.size * (current_fair - self.avg_entry_price)
        else:
            return self.size * ((1.0 - current_fair) - self.avg_entry_price)


@dataclass
class Fill:
    fill_id: str
    ts: float
    market_id: str
    side: str                   # "yes" or "no"
    price: float
    size: float                 # contracts
    fee: float                  # dollar fee paid
    order_id: str
    is_paper: bool = True
