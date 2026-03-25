"""
Portfolio state — tracks cash, positions, fills, and latent belief states.
Backed by SQLite for persistence across restarts.
"""
from __future__ import annotations

import json
import sqlite3
import time
from pathlib import Path
from typing import Dict, List, Optional

from src.config import Config
from src.models.belief_state import Fill, LatentBeliefState, Position


_SCHEMA = """
PRAGMA journal_mode=WAL;

CREATE TABLE IF NOT EXISTS cash_ledger (
    id          INTEGER PRIMARY KEY AUTOINCREMENT,
    ts          REAL NOT NULL,
    amount      REAL NOT NULL,
    reason      TEXT
);

CREATE TABLE IF NOT EXISTS positions (
    market_id           TEXT NOT NULL,
    side                TEXT NOT NULL,
    size                REAL NOT NULL,
    avg_entry_price     REAL NOT NULL,
    ts_entered          REAL NOT NULL,
    realized_pnl        REAL DEFAULT 0.0,
    PRIMARY KEY (market_id, side)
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

CREATE TABLE IF NOT EXISTS belief_states (
    market_id           TEXT PRIMARY KEY,
    ts                  REAL,
    logodds             REAL,
    uncertainty_std     REAL,
    regime              TEXT,
    last_jump_ts        REAL,
    last_jump_magnitude REAL,
    driver_tags         TEXT
);
"""


class PortfolioState:
    def __init__(self, config: Config, db_path: Optional[str] = None) -> None:
        self.config = config
        path = db_path or config.DB_PATH
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        self._conn = sqlite3.connect(path, check_same_thread=False)
        self._conn.executescript(_SCHEMA)
        self._conn.commit()
        self._ensure_starting_cash()

    # ── Cash ──────────────────────────────────────────────────────────────

    def _ensure_starting_cash(self) -> None:
        total = self._conn.execute("SELECT COALESCE(SUM(amount),0) FROM cash_ledger").fetchone()[0]
        if total == 0:
            self._conn.execute(
                "INSERT INTO cash_ledger (ts,amount,reason) VALUES (?,?,?)",
                (time.time(), self.config.PAPER_STARTING_CASH, "initial_deposit"),
            )
            self._conn.commit()

    def get_cash(self) -> float:
        return self._conn.execute(
            "SELECT COALESCE(SUM(amount),0) FROM cash_ledger"
        ).fetchone()[0]

    def _debit_cash(self, amount: float, reason: str = "") -> None:
        self._conn.execute(
            "INSERT INTO cash_ledger (ts,amount,reason) VALUES (?,?,?)",
            (time.time(), -amount, reason),
        )

    def _credit_cash(self, amount: float, reason: str = "") -> None:
        self._conn.execute(
            "INSERT INTO cash_ledger (ts,amount,reason) VALUES (?,?,?)",
            (time.time(), amount, reason),
        )

    # ── Positions ─────────────────────────────────────────────────────────

    def get_position(self, market_id: str) -> Optional[Position]:
        rows = self._conn.execute(
            "SELECT market_id, side, size, avg_entry_price, ts_entered, realized_pnl "
            "FROM positions WHERE market_id=?",
            (market_id,),
        ).fetchall()
        if not rows:
            return None
        # Return the largest position if there are multiple sides
        row = max(rows, key=lambda r: r[2])
        return Position(
            market_id=row[0],
            side=row[1],
            size=row[2],
            avg_entry_price=row[3],
            ts_entered=row[4],
            realized_pnl=row[5],
        )

    def get_all_positions(self) -> List[Position]:
        rows = self._conn.execute(
            "SELECT market_id, side, size, avg_entry_price, ts_entered, realized_pnl FROM positions"
        ).fetchall()
        return [
            Position(market_id=r[0], side=r[1], size=r[2],
                     avg_entry_price=r[3], ts_entered=r[4], realized_pnl=r[5])
            for r in rows
        ]

    def market_exposure(self, market_id: str) -> float:
        """Total dollar exposure in this market (sum of position notionals)."""
        result = self._conn.execute(
            "SELECT COALESCE(SUM(size * avg_entry_price),0) FROM positions WHERE market_id=?",
            (market_id,),
        ).fetchone()[0]
        return float(result)

    def total_exposure(self) -> float:
        result = self._conn.execute(
            "SELECT COALESCE(SUM(size * avg_entry_price),0) FROM positions"
        ).fetchone()[0]
        return float(result)

    # ── Fill application ───────────────────────────────────────────────────

    def apply_fill(self, fill: Fill) -> None:
        """
        Record a fill and update position + cash.
        Handles partial closes and position averaging.
        """
        # Debit cash (cost + fee)
        outlay = fill.price * fill.size + fill.fee
        self._debit_cash(outlay, reason=f"fill:{fill.fill_id}")

        # Insert fill record
        self._conn.execute(
            "INSERT OR IGNORE INTO fills VALUES (?,?,?,?,?,?,?,?,?)",
            (fill.fill_id, fill.ts, fill.market_id, fill.side,
             fill.price, fill.size, fill.fee, fill.order_id, int(fill.is_paper)),
        )

        # Update position (upsert)
        existing = self._conn.execute(
            "SELECT size, avg_entry_price FROM positions WHERE market_id=? AND side=?",
            (fill.market_id, fill.side),
        ).fetchone()

        if existing:
            old_size, old_price = existing
            new_size = old_size + fill.size
            new_avg = (old_price * old_size + fill.price * fill.size) / new_size
            self._conn.execute(
                "UPDATE positions SET size=?, avg_entry_price=? WHERE market_id=? AND side=?",
                (new_size, new_avg, fill.market_id, fill.side),
            )
        else:
            self._conn.execute(
                "INSERT INTO positions VALUES (?,?,?,?,?,?)",
                (fill.market_id, fill.side, fill.size, fill.price, fill.ts, 0.0),
            )

        self._conn.commit()

    # ── PnL ───────────────────────────────────────────────────────────────

    def mark_to_market(self, market_id: str, fair_yes: float) -> float:
        """Return unrealized PnL for all positions in this market."""
        positions = self._conn.execute(
            "SELECT side, size, avg_entry_price FROM positions WHERE market_id=?",
            (market_id,),
        ).fetchall()
        total = 0.0
        for side, size, entry in positions:
            fair = fair_yes if side == "yes" else (1.0 - fair_yes)
            total += size * (fair - entry)
        return total

    def total_unrealized_pnl(self, belief_states: Dict[str, LatentBeliefState]) -> float:
        total = 0.0
        for market_id, state in belief_states.items():
            total += self.mark_to_market(market_id, state.fair_yes)
        return total

    def total_realized_pnl(self) -> float:
        result = self._conn.execute(
            "SELECT COALESCE(SUM(realized_pnl),0) FROM positions"
        ).fetchone()[0]
        return float(result)

    def current_equity(self, belief_states: Dict[str, LatentBeliefState]) -> float:
        cash = self.get_cash()
        unrealized = self.total_unrealized_pnl(belief_states)
        exposure = self.total_exposure()
        return cash + exposure + unrealized

    # ── Belief state ──────────────────────────────────────────────────────

    def get_belief_state(self, market_id: str) -> Optional[LatentBeliefState]:
        row = self._conn.execute(
            "SELECT ts,logodds,uncertainty_std,regime,last_jump_ts,last_jump_magnitude,driver_tags "
            "FROM belief_states WHERE market_id=?",
            (market_id,),
        ).fetchone()
        if not row:
            return None
        ts, logodds, sigma, regime, ljt, ljm, tags_json = row
        return LatentBeliefState(
            market_id=market_id,
            ts=ts,
            logodds=logodds,
            uncertainty_std=sigma,
            last_model_update_ts=ts,
            regime=regime or "normal",
            last_jump_ts=ljt,
            last_jump_magnitude=ljm or 0.0,
            driver_tags=json.loads(tags_json) if tags_json else [],
        )

    def save_belief_state(self, state: LatentBeliefState) -> None:
        self._conn.execute(
            """INSERT INTO belief_states
               (market_id,ts,logodds,uncertainty_std,regime,last_jump_ts,last_jump_magnitude,driver_tags)
               VALUES (?,?,?,?,?,?,?,?)
               ON CONFLICT(market_id) DO UPDATE SET
               ts=excluded.ts, logodds=excluded.logodds,
               uncertainty_std=excluded.uncertainty_std, regime=excluded.regime,
               last_jump_ts=excluded.last_jump_ts,
               last_jump_magnitude=excluded.last_jump_magnitude,
               driver_tags=excluded.driver_tags""",
            (
                state.market_id, state.ts, state.logodds, state.uncertainty_std,
                state.regime, state.last_jump_ts, state.last_jump_magnitude,
                json.dumps(state.driver_tags),
            ),
        )
        self._conn.commit()

    def get_or_init_belief_state(
        self, market_id: str, initial_uncertainty_std: float = 0.30
    ) -> LatentBeliefState:
        state = self.get_belief_state(market_id)
        if state is None:
            state = LatentBeliefState.initialize(market_id, time.time(), initial_uncertainty_std)
            self.save_belief_state(state)
        return state

    # ── Summary ───────────────────────────────────────────────────────────

    def summary(self) -> dict:
        positions = self.get_all_positions()
        return {
            "cash": round(self.get_cash(), 2),
            "realized_pnl": round(self.total_realized_pnl(), 2),
            "open_positions": len(positions),
            "total_exposure": round(self.total_exposure(), 2),
        }

    def close(self) -> None:
        self._conn.close()
