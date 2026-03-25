"""
Decision logger — stores every model decision to SQLite for replay and audit.
"""
from __future__ import annotations

import json
import sqlite3
import time
from pathlib import Path
from typing import Optional

from src.models.belief_state import LatentBeliefState, TradeDecision, Fill
from src.models.market_definition import MarketDefinition, OrderBookSnapshot
from src.models.news_item import NewsItem, NewsImpactFeatures


_SCHEMA_SQL = """
PRAGMA journal_mode=WAL;

CREATE TABLE IF NOT EXISTS news_raw (
    news_id     TEXT PRIMARY KEY,
    ts          REAL NOT NULL,
    source      TEXT,
    source_type TEXT,
    title       TEXT,
    body        TEXT,
    url         TEXT,
    metadata    TEXT
);

CREATE TABLE IF NOT EXISTS market_snapshots (
    id          INTEGER PRIMARY KEY AUTOINCREMENT,
    ts          REAL NOT NULL,
    market_id   TEXT NOT NULL,
    yes_bid     REAL,
    yes_ask     REAL,
    no_bid      REAL,
    no_ask      REAL,
    yes_bid_size REAL,
    yes_ask_size REAL
);
CREATE INDEX IF NOT EXISTS idx_snapshots_market_ts ON market_snapshots (market_id, ts);

CREATE TABLE IF NOT EXISTS belief_state_history (
    id                  INTEGER PRIMARY KEY AUTOINCREMENT,
    market_id           TEXT NOT NULL,
    ts                  REAL NOT NULL,
    logodds             REAL,
    fair_yes            REAL,
    uncertainty_std     REAL,
    regime              TEXT,
    last_jump_ts        REAL,
    trigger_news_id     TEXT
);
CREATE INDEX IF NOT EXISTS idx_belief_market_ts ON belief_state_history (market_id, ts);

CREATE TABLE IF NOT EXISTS trade_decisions (
    id                  INTEGER PRIMARY KEY AUTOINCREMENT,
    ts                  REAL NOT NULL,
    market_id           TEXT,
    news_id             TEXT,
    action              TEXT,
    side                TEXT,
    price               REAL,
    size                REAL,
    expected_edge       REAL,
    confidence          REAL,
    reasons             TEXT,
    risk_flags          TEXT,
    fair_yes_before     REAL,
    fair_yes_after      REAL,
    logodds_before      REAL,
    logodds_after       REAL,
    uncertainty_before  REAL,
    uncertainty_after   REAL,
    relevance           REAL,
    credibility         REAL,
    direction           REAL,
    surprise            REAL,
    persistence         REAL,
    jump_logodds        REAL
);

CREATE TABLE IF NOT EXISTS fills (
    fill_id     TEXT PRIMARY KEY,
    ts          REAL NOT NULL,
    market_id   TEXT,
    side        TEXT,
    price       REAL,
    size        REAL,
    fee         REAL,
    order_id    TEXT,
    is_paper    INTEGER
);

CREATE TABLE IF NOT EXISTS risk_events (
    id          INTEGER PRIMARY KEY AUTOINCREMENT,
    ts          REAL NOT NULL,
    market_id   TEXT,
    news_id     TEXT,
    reason      TEXT,
    details     TEXT
);

CREATE TABLE IF NOT EXISTS replay_runs (
    id          INTEGER PRIMARY KEY AUTOINCREMENT,
    ts          REAL NOT NULL,
    run_id      TEXT,
    config_json TEXT,
    summary     TEXT
);
"""


class DecisionLogger:
    def __init__(self, db_path: str = "data/bot.db") -> None:
        Path(db_path).parent.mkdir(parents=True, exist_ok=True)
        self._conn = sqlite3.connect(db_path, check_same_thread=False)
        self._conn.executescript(_SCHEMA_SQL)
        self._conn.commit()

    # ── News ──────────────────────────────────────────────────────────────

    def log_news(self, item: NewsItem) -> None:
        self._conn.execute(
            "INSERT OR IGNORE INTO news_raw VALUES (?,?,?,?,?,?,?,?)",
            (item.news_id, item.ts, item.source, item.source_type,
             item.title, item.body, item.url, json.dumps(item.metadata)),
        )
        self._conn.commit()

    # ── Market snapshot ───────────────────────────────────────────────────

    def log_snapshot(self, snap: OrderBookSnapshot) -> None:
        self._conn.execute(
            "INSERT INTO market_snapshots (ts,market_id,yes_bid,yes_ask,no_bid,no_ask,yes_bid_size,yes_ask_size) "
            "VALUES (?,?,?,?,?,?,?,?)",
            (snap.ts, snap.market_id, snap.yes_bid, snap.yes_ask,
             snap.no_bid, snap.no_ask, snap.yes_bid_size, snap.yes_ask_size),
        )
        self._conn.commit()

    # ── Belief state ──────────────────────────────────────────────────────

    def log_belief_state(
        self,
        state: LatentBeliefState,
        trigger_news_id: Optional[str] = None,
    ) -> None:
        self._conn.execute(
            "INSERT INTO belief_state_history "
            "(market_id,ts,logodds,fair_yes,uncertainty_std,regime,last_jump_ts,trigger_news_id) "
            "VALUES (?,?,?,?,?,?,?,?)",
            (state.market_id, state.ts, state.logodds, state.fair_yes,
             state.uncertainty_std, state.regime, state.last_jump_ts, trigger_news_id),
        )
        self._conn.commit()

    # ── Trade decision ────────────────────────────────────────────────────

    def log_decision(
        self,
        item: NewsItem,
        market: MarketDefinition,
        state_before: LatentBeliefState,
        state_after: LatentBeliefState,
        features: NewsImpactFeatures,
        jump_logodds: float,
        decision: TradeDecision,
    ) -> None:
        self._conn.execute(
            """INSERT INTO trade_decisions (
                ts, market_id, news_id, action, side, price, size,
                expected_edge, confidence, reasons, risk_flags,
                fair_yes_before, fair_yes_after, logodds_before, logodds_after,
                uncertainty_before, uncertainty_after,
                relevance, credibility, direction, surprise, persistence, jump_logodds
            ) VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)""",
            (
                decision.ts, decision.market_id, item.news_id,
                decision.action, decision.side, decision.price, decision.size,
                decision.expected_edge, decision.confidence,
                json.dumps(decision.reasons), json.dumps(decision.risk_flags),
                state_before.fair_yes, state_after.fair_yes,
                state_before.logodds, state_after.logodds,
                state_before.uncertainty_std, state_after.uncertainty_std,
                features.relevance, features.credibility,
                features.direction, features.surprise, features.persistence,
                jump_logodds,
            ),
        )
        self._conn.commit()

    def log_skip(
        self,
        item: NewsItem,
        market_id: str,
        reason: str,
        details: list[str],
    ) -> None:
        self._conn.execute(
            "INSERT INTO risk_events (ts,market_id,news_id,reason,details) VALUES (?,?,?,?,?)",
            (time.time(), market_id, item.news_id, reason, json.dumps(details)),
        )
        self._conn.commit()

    # ── Fill ──────────────────────────────────────────────────────────────

    def log_fill(self, fill: Fill) -> None:
        self._conn.execute(
            "INSERT OR IGNORE INTO fills VALUES (?,?,?,?,?,?,?,?,?)",
            (fill.fill_id, fill.ts, fill.market_id, fill.side,
             fill.price, fill.size, fill.fee, fill.order_id, int(fill.is_paper)),
        )
        self._conn.commit()

    # ── Queries ───────────────────────────────────────────────────────────

    def get_decisions(self, market_id: Optional[str] = None, limit: int = 1000) -> list[dict]:
        if market_id:
            rows = self._conn.execute(
                "SELECT * FROM trade_decisions WHERE market_id=? ORDER BY ts DESC LIMIT ?",
                (market_id, limit),
            ).fetchall()
        else:
            rows = self._conn.execute(
                "SELECT * FROM trade_decisions ORDER BY ts DESC LIMIT ?", (limit,)
            ).fetchall()
        cols = [d[0] for d in self._conn.execute("SELECT * FROM trade_decisions LIMIT 0").description]
        return [dict(zip(cols, r)) for r in rows]

    def get_snapshots(self, market_id: str, since_ts: float = 0.0) -> list[dict]:
        rows = self._conn.execute(
            "SELECT * FROM market_snapshots WHERE market_id=? AND ts>=? ORDER BY ts",
            (market_id, since_ts),
        ).fetchall()
        cols = [d[0] for d in self._conn.execute("SELECT * FROM market_snapshots LIMIT 0").description]
        return [dict(zip(cols, r)) for r in rows]

    def close(self) -> None:
        self._conn.close()
