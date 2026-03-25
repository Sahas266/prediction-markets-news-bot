"""
Backtester — runs replay over historical data and computes performance metrics.
"""
from __future__ import annotations

import copy
import json
import time
from collections import defaultdict
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional

from src.backtest.data_loader import BacktestDataLoader
from src.backtest.replay_runner import ReplayEvent, ReplayRunner
from src.config import Config
from src.logging.decision_logger import DecisionLogger
from src.models.market_definition import OrderBookSnapshot
from src.models.news_item import NewsItem
from src.registry.market_registry import MarketRegistry


@dataclass
class BacktestMetrics:
    total_decisions: int = 0
    hold_count: int = 0
    buy_yes_count: int = 0
    buy_no_count: int = 0
    total_paper_pnl: float = 0.0
    total_edge_at_entry: float = 0.0
    hit_count: int = 0            # trades that moved in predicted direction
    miss_count: int = 0
    by_source_type: Dict[str, dict] = field(default_factory=dict)
    by_event_type: Dict[str, dict] = field(default_factory=dict)
    by_credibility_bucket: Dict[str, dict] = field(default_factory=dict)
    by_surprise_bucket: Dict[str, dict] = field(default_factory=dict)

    @property
    def trade_count(self) -> int:
        return self.buy_yes_count + self.buy_no_count

    @property
    def hit_rate(self) -> float:
        total = self.hit_count + self.miss_count
        return self.hit_count / total if total > 0 else 0.0

    @property
    def avg_edge(self) -> float:
        return self.total_edge_at_entry / self.trade_count if self.trade_count > 0 else 0.0

    def to_dict(self) -> dict:
        return {
            "total_decisions": self.total_decisions,
            "trade_count": self.trade_count,
            "hold_count": self.hold_count,
            "buy_yes": self.buy_yes_count,
            "buy_no": self.buy_no_count,
            "total_paper_pnl": round(self.total_paper_pnl, 4),
            "avg_edge_at_entry": round(self.avg_edge, 4),
            "hit_rate": round(self.hit_rate, 4),
            "by_source_type": self.by_source_type,
            "by_event_type": self.by_event_type,
        }


class Backtester:
    """
    Runs full replay over stored data and computes detailed performance metrics.
    """

    def __init__(
        self,
        config: Config,
        registry: MarketRegistry,
        db_path: str,
    ) -> None:
        self.config = config
        self.registry = registry
        self.db_path = db_path

    def run(
        self,
        since_ts: float = 0.0,
        until_ts: float = float("inf"),
        output_path: Optional[str] = None,
    ) -> BacktestMetrics:
        loader = BacktestDataLoader(self.db_path)
        news_items = loader.load_news(since_ts, until_ts)
        print(f"[backtest] Loaded {len(news_items)} news items")

        # Build per-market snapshot lookup
        market_ids = loader.available_markets()
        all_snaps: Dict[str, List[OrderBookSnapshot]] = {}
        for mid in market_ids:
            all_snaps[mid] = loader.load_snapshots(mid, since_ts, until_ts)
        print(f"[backtest] Snapshot data for {len(market_ids)} markets")

        # Run replay with a fresh logger (in-memory for backtest)
        import tempfile, os
        with tempfile.NamedTemporaryFile(suffix=".db", delete=False) as f:
            bt_db = f.name
        try:
            logger = DecisionLogger(bt_db)
            runner = ReplayRunner(self.config, self.registry, logger)

            metrics = BacktestMetrics()
            all_events: List[ReplayEvent] = []

            for item in sorted(news_items, key=lambda x: x.ts):
                # Get closest book snapshot before this news item
                books = {}
                for mid in market_ids:
                    snap = loader.get_snapshot_at(mid, item.ts)
                    if snap:
                        books[mid] = snap

                events = runner.process_news_item(item, books)
                all_events.extend(events)
                self._update_metrics(metrics, events, item, all_snaps)

            print(f"[backtest] Processed {len(all_events)} events → {metrics.trade_count} trades")

            if output_path:
                self._save_results(metrics, all_events, output_path)

        finally:
            loader.close()
            os.unlink(bt_db)

        return metrics

    def _update_metrics(
        self,
        metrics: BacktestMetrics,
        events: List[ReplayEvent],
        item: NewsItem,
        all_snaps: Dict[str, List[OrderBookSnapshot]],
    ) -> None:
        for event in events:
            metrics.total_decisions += 1
            decision = event.decision

            if decision.action == "hold":
                metrics.hold_count += 1
                continue

            if decision.action == "buy_yes":
                metrics.buy_yes_count += 1
            else:
                metrics.buy_no_count += 1

            metrics.total_edge_at_entry += event.edges.get("best_edge", 0.0)

            # Simulate PnL: look at market 5 minutes after decision
            snaps = all_snaps.get(event.market_id, [])
            future_snap = self._get_snap_after(snaps, item.ts, offset_seconds=300)
            if future_snap:
                entry_price = decision.price or 0.5
                if decision.side == "yes":
                    pnl = (future_snap.mid_yes - entry_price) * decision.size
                else:
                    pnl = ((1.0 - future_snap.mid_yes) - entry_price) * decision.size
                metrics.total_paper_pnl += pnl
                # Hit = price moved in predicted direction
                if decision.side == "yes" and future_snap.mid_yes > entry_price:
                    metrics.hit_count += 1
                elif decision.side == "no" and future_snap.mid_yes < entry_price:
                    metrics.hit_count += 1
                else:
                    metrics.miss_count += 1

            # Breakdowns by source type
            stype = item.source_type
            if stype not in metrics.by_source_type:
                metrics.by_source_type[stype] = {"trades": 0, "hits": 0}
            metrics.by_source_type[stype]["trades"] += 1

    @staticmethod
    def _get_snap_after(
        snaps: List[OrderBookSnapshot],
        base_ts: float,
        offset_seconds: float,
    ) -> Optional[OrderBookSnapshot]:
        target = base_ts + offset_seconds
        for snap in snaps:
            if snap.ts >= target:
                return snap
        return None

    def _save_results(
        self,
        metrics: BacktestMetrics,
        events: List[ReplayEvent],
        output_path: str,
    ) -> None:
        Path(output_path).parent.mkdir(parents=True, exist_ok=True)
        result = {
            "run_ts": time.time(),
            "metrics": metrics.to_dict(),
            "event_count": len(events),
        }
        with open(output_path, "w") as f:
            json.dump(result, f, indent=2)
        print(f"[backtest] Results saved to {output_path}")
