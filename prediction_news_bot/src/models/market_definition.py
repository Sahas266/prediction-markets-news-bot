"""Market metadata and order book data models."""
from dataclasses import dataclass, field
from typing import List, Optional
import math


@dataclass
class MarketDefinition:
    market_id: str
    venue: str                               # "polymarket"
    title: str
    description: str
    resolution_rule: str
    event_type: str                          # "election", "regulatory", "sports", "macro", etc.
    entities: List[str]                      # canonical entity names
    aliases: List[str]                       # alternative names for entity linking
    keywords: List[str]                      # keyword matching list
    deadline_ts: float                       # unix timestamp for market resolution
    catalyst_tags: List[str]                 # "election_day", "fed_meeting", "earnings", etc.
    related_markets: List[str] = field(default_factory=list)
    related_external_series: List[str] = field(default_factory=list)
    timezone: str = "UTC"
    active: bool = True
    resolved: bool = False
    resolution_value: Optional[float] = None   # 1.0 = YES resolved, 0.0 = NO resolved
    # Polymarket-specific
    condition_id: Optional[str] = None       # Polymarket condition_id
    token_id_yes: Optional[str] = None       # Polymarket YES token ID
    token_id_no: Optional[str] = None        # Polymarket NO token ID


@dataclass
class OrderBookSnapshot:
    ts: float
    market_id: str
    yes_bid: float        # best bid price for YES token
    yes_ask: float        # best ask price for YES token
    no_bid: float         # best bid price for NO token (≈ 1 - yes_ask)
    no_ask: float         # best ask price for NO token (≈ 1 - yes_bid)
    yes_bid_size: float   # dollar depth at best YES bid
    yes_ask_size: float   # dollar depth at best YES ask
    no_bid_size: float
    no_ask_size: float
    is_stale: bool = False

    def validate_binary_identity(self, tol: float = 0.005) -> bool:
        """In a binary market yes_bid + no_ask ≈ 1 and yes_ask + no_bid ≈ 1."""
        return (
            abs(self.yes_bid + self.no_ask - 1.0) < tol
            and abs(self.yes_ask + self.no_bid - 1.0) < tol
        )

    @property
    def mid_yes(self) -> float:
        return (self.yes_bid + self.yes_ask) / 2.0


@dataclass
class MarketMicrostructure:
    spread_yes: float           # yes_ask - yes_bid
    mid_yes: float              # (yes_bid + yes_ask) / 2
    imbalance: float            # (yes_bid_size - yes_ask_size) / total_size, ∈ [-1, 1]
    recent_return: float        # mid change over last refresh window
    realized_vol: float         # rolling std of mid returns (log-odds)
    liquidity_score: float      # 0–1 composite: depth + spread tightness
    last_trade_price: Optional[float] = None

    @staticmethod
    def compute(snapshot: "OrderBookSnapshot", prev_mid: Optional[float] = None) -> "MarketMicrostructure":
        spread = snapshot.yes_ask - snapshot.yes_bid
        mid = snapshot.mid_yes
        total_size = snapshot.yes_bid_size + snapshot.yes_ask_size
        imbalance = (
            (snapshot.yes_bid_size - snapshot.yes_ask_size) / total_size
            if total_size > 0
            else 0.0
        )
        recent_return = 0.0
        if prev_mid is not None and prev_mid > 0:
            # Return in log-odds space
            def logit(p: float) -> float:
                p = max(0.001, min(0.999, p))
                return math.log(p / (1 - p))
            recent_return = logit(mid) - logit(prev_mid)

        # Liquidity score: 1.0 when spread is 0 and book is deep
        depth_score = min(1.0, (snapshot.yes_bid_size + snapshot.yes_ask_size) / 200.0)
        spread_score = max(0.0, 1.0 - spread / 0.10)   # spread > 10 cents → score 0
        liquidity_score = 0.5 * depth_score + 0.5 * spread_score

        return MarketMicrostructure(
            spread_yes=spread,
            mid_yes=mid,
            imbalance=imbalance,
            recent_return=recent_return,
            realized_vol=0.0,   # updated externally with rolling window
            liquidity_score=liquidity_score,
        )
