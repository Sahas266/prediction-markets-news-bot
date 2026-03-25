"""
Backtest data loader — loads recorded news items and order book snapshots
from the SQLite decision log for replay.
"""
from __future__ import annotations

import json
import sqlite3
from pathlib import Path
from typing import Dict, List

from src.models.market_definition import OrderBookSnapshot
from src.models.news_item import NewsItem


class BacktestDataLoader:
    """
    Loads historical data recorded by DecisionLogger for offline replay.
    All data is sorted by timestamp ascending.
    """

    def __init__(self, db_path: str) -> None:
        if not Path(db_path).exists():
            raise FileNotFoundError(f"Backtest DB not found: {db_path}")
        self._conn = sqlite3.connect(db_path, check_same_thread=False)

    def load_news(
        self,
        since_ts: float = 0.0,
        until_ts: float = float("inf"),
    ) -> List[NewsItem]:
        rows = self._conn.execute(
            "SELECT news_id,ts,source,source_type,title,body,url,metadata "
            "FROM news_raw WHERE ts>=? AND ts<=? ORDER BY ts ASC",
            (since_ts, until_ts),
        ).fetchall()
        items = []
        for r in rows:
            items.append(
                NewsItem(
                    news_id=r[0],
                    ts=r[1],
                    source=r[2] or "",
                    author=None,
                    title=r[4] or "",
                    body=r[5] or "",
                    url=r[6],
                    source_type=r[3] or "major_media",
                    metadata=json.loads(r[7]) if r[7] else {},
                )
            )
        return items

    def load_snapshots(
        self,
        market_id: str,
        since_ts: float = 0.0,
        until_ts: float = float("inf"),
    ) -> List[OrderBookSnapshot]:
        rows = self._conn.execute(
            "SELECT ts,yes_bid,yes_ask,yes_bid_size,yes_ask_size "
            "FROM market_snapshots WHERE market_id=? AND ts>=? AND ts<=? ORDER BY ts ASC",
            (market_id, since_ts, until_ts),
        ).fetchall()
        snaps = []
        for r in rows:
            ts, yes_bid, yes_ask, yes_bid_size, yes_ask_size = r
            no_bid = round(1.0 - yes_ask, 6)
            no_ask = round(1.0 - yes_bid, 6)
            snaps.append(
                OrderBookSnapshot(
                    ts=ts,
                    market_id=market_id,
                    yes_bid=yes_bid or 0.49,
                    yes_ask=yes_ask or 0.51,
                    no_bid=no_bid,
                    no_ask=no_ask,
                    yes_bid_size=yes_bid_size or 10.0,
                    yes_ask_size=yes_ask_size or 10.0,
                    no_bid_size=yes_ask_size or 10.0,
                    no_ask_size=yes_bid_size or 10.0,
                )
            )
        return snaps

    def get_snapshot_at(
        self,
        market_id: str,
        ts: float,
    ) -> OrderBookSnapshot | None:
        """Get the most recent snapshot before (or at) a given timestamp."""
        row = self._conn.execute(
            "SELECT ts,yes_bid,yes_ask,yes_bid_size,yes_ask_size "
            "FROM market_snapshots WHERE market_id=? AND ts<=? ORDER BY ts DESC LIMIT 1",
            (market_id, ts),
        ).fetchone()
        if not row:
            return None
        t, yes_bid, yes_ask, yes_bid_size, yes_ask_size = row
        return OrderBookSnapshot(
            ts=t,
            market_id=market_id,
            yes_bid=yes_bid or 0.49,
            yes_ask=yes_ask or 0.51,
            no_bid=round(1.0 - (yes_ask or 0.51), 6),
            no_ask=round(1.0 - (yes_bid or 0.49), 6),
            yes_bid_size=yes_bid_size or 10.0,
            yes_ask_size=yes_ask_size or 10.0,
            no_bid_size=yes_ask_size or 10.0,
            no_ask_size=yes_bid_size or 10.0,
        )

    def available_markets(self) -> List[str]:
        rows = self._conn.execute(
            "SELECT DISTINCT market_id FROM market_snapshots"
        ).fetchall()
        return [r[0] for r in rows]

    def close(self) -> None:
        self._conn.close()
