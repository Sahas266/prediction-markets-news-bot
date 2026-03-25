"""
Market data service — fetches live order book snapshots from Polymarket CLOB.
Uses py-clob-client for authenticated requests.
Falls back to public REST endpoints when no API key is present.
"""
from __future__ import annotations

import asyncio
import time
from collections import deque
from typing import Deque, Dict, Optional

from src.config import Config
from src.models.market_definition import (
    MarketDefinition,
    MarketMicrostructure,
    OrderBookSnapshot,
)


# Rolling window length for realized vol computation
_VOL_WINDOW = 20


class MarketDataService:
    """
    Wraps the Polymarket CLOB API.
    Maintains the latest snapshot and a rolling mid history per market.
    """

    def __init__(self, config: Config) -> None:
        self.config = config
        self._latest: Dict[str, OrderBookSnapshot] = {}
        self._mid_history: Dict[str, Deque[float]] = {}
        self._client = self._build_client()

    # ── Client construction ────────────────────────────────────────────────

    def _build_client(self):
        """Build py-clob-client if credentials are present, else None (public mode)."""
        try:
            from py_clob_client.client import ClobClient
            from py_clob_client.clob_types import ApiCreds

            if self.config.POLYMARKET_API_KEY:
                creds = ApiCreds(
                    api_key=self.config.POLYMARKET_API_KEY,
                    api_secret="",   # not needed for read-only
                    api_passphrase="",
                )
                return ClobClient(
                    host=self.config.POLYMARKET_HOST,
                    chain_id=137,    # Polygon mainnet
                    creds=creds,
                )
            else:
                return ClobClient(host=self.config.POLYMARKET_HOST, chain_id=137)
        except ImportError:
            return None  # will fall back to raw HTTP

    # ── Sync API ───────────────────────────────────────────────────────────

    def fetch_orderbook(self, market: MarketDefinition) -> OrderBookSnapshot:
        """Fetch the current best bid/ask for a market."""
        if self._client is not None and market.token_id_yes:
            return self._fetch_via_clob_client(market)
        return self._fetch_via_http(market)

    def compute_microstructure(
        self,
        snapshot: OrderBookSnapshot,
        prev_mid: Optional[float] = None,
    ) -> MarketMicrostructure:
        micro = MarketMicrostructure.compute(snapshot, prev_mid)
        # Inject rolling realized vol if history available
        hist = self._mid_history.get(snapshot.market_id)
        if hist and len(hist) >= 3:
            import math
            logodds_hist = []
            for m in hist:
                m_clamped = max(0.001, min(0.999, m))
                logodds_hist.append(math.log(m_clamped / (1 - m_clamped)))
            returns = [logodds_hist[i] - logodds_hist[i-1] for i in range(1, len(logodds_hist))]
            mean_r = sum(returns) / len(returns)
            variance = sum((r - mean_r) ** 2 for r in returns) / len(returns)
            micro.realized_vol = round(variance ** 0.5, 6)
        return micro

    def update_history(self, snapshot: OrderBookSnapshot) -> None:
        """Record mid price in rolling history for vol computation."""
        mid = snapshot.mid_yes
        if snapshot.market_id not in self._mid_history:
            self._mid_history[snapshot.market_id] = deque(maxlen=_VOL_WINDOW)
        self._mid_history[snapshot.market_id].append(mid)
        self._latest[snapshot.market_id] = snapshot

    def get_latest(self, market_id: str) -> Optional[OrderBookSnapshot]:
        snap = self._latest.get(market_id)
        if snap and (time.time() - snap.ts) > self.config.BOOK_STALE_SECONDS:
            snap.is_stale = True
        return snap

    # ── Async wrappers ─────────────────────────────────────────────────────

    async def fetch_orderbook_async(self, market: MarketDefinition) -> OrderBookSnapshot:
        loop = asyncio.get_event_loop()
        snap = await loop.run_in_executor(None, self.fetch_orderbook, market)
        self.update_history(snap)
        return snap

    # ── Implementation: py-clob-client ────────────────────────────────────

    def _fetch_via_clob_client(self, market: MarketDefinition) -> OrderBookSnapshot:
        try:
            book = self._client.get_order_book(market.token_id_yes)
            # book.bids / book.asks are sorted best-first
            yes_bid = float(book.bids[0].price) if book.bids else 0.0
            yes_ask = float(book.asks[0].price) if book.asks else 1.0
            yes_bid_size = float(book.bids[0].size) if book.bids else 0.0
            yes_ask_size = float(book.asks[0].size) if book.asks else 0.0
        except Exception as e:
            print(f"[market_data] CLOB error for {market.market_id}: {e}")
            return self._make_stub_snapshot(market)

        no_bid = round(1.0 - yes_ask, 6)
        no_ask = round(1.0 - yes_bid, 6)
        snap = OrderBookSnapshot(
            ts=time.time(),
            market_id=market.market_id,
            yes_bid=yes_bid,
            yes_ask=yes_ask,
            no_bid=no_bid,
            no_ask=no_ask,
            yes_bid_size=yes_bid_size,
            yes_ask_size=yes_ask_size,
            no_bid_size=yes_ask_size,  # approximate
            no_ask_size=yes_bid_size,
        )
        if not snap.validate_binary_identity():
            snap.is_stale = True
        return snap

    # ── Implementation: raw HTTP fallback ─────────────────────────────────

    def _fetch_via_http(self, market: MarketDefinition) -> OrderBookSnapshot:
        """
        Fallback: scrape Polymarket's public API for mid prices.
        Only provides mid price (no depth data) — suitable for backtesting.
        """
        import urllib.request, json
        if not market.condition_id:
            return self._make_stub_snapshot(market)
        try:
            url = f"https://clob.polymarket.com/markets/{market.condition_id}"
            with urllib.request.urlopen(url, timeout=5) as resp:
                data = json.loads(resp.read())
            tokens = data.get("tokens", [])
            yes_token = next((t for t in tokens if t.get("outcome", "").upper() == "YES"), None)
            if not yes_token:
                return self._make_stub_snapshot(market)
            price = float(yes_token.get("price", 0.5))
            # Approximate book from single price (no real depth)
            spread = 0.02
            yes_bid = round(price - spread / 2, 4)
            yes_ask = round(price + spread / 2, 4)
            return OrderBookSnapshot(
                ts=time.time(),
                market_id=market.market_id,
                yes_bid=yes_bid,
                yes_ask=yes_ask,
                no_bid=round(1.0 - yes_ask, 4),
                no_ask=round(1.0 - yes_bid, 4),
                yes_bid_size=10.0,
                yes_ask_size=10.0,
                no_bid_size=10.0,
                no_ask_size=10.0,
            )
        except Exception as e:
            print(f"[market_data] HTTP fallback error for {market.market_id}: {e}")
            return self._make_stub_snapshot(market)

    @staticmethod
    def _make_stub_snapshot(market: MarketDefinition) -> OrderBookSnapshot:
        """Return a stale stub when data is unavailable."""
        return OrderBookSnapshot(
            ts=time.time(),
            market_id=market.market_id,
            yes_bid=0.49,
            yes_ask=0.51,
            no_bid=0.49,
            no_ask=0.51,
            yes_bid_size=0.0,
            yes_ask_size=0.0,
            no_bid_size=0.0,
            no_ask_size=0.0,
            is_stale=True,
        )
