"""
Main async event loop — runs news polling and book refresh concurrently.
Supports both Phase 1 (signal-only) and Phase 2 (paper trading) modes.
"""
from __future__ import annotations

import asyncio
import copy
import json
import time
from pathlib import Path
from typing import Dict, Optional

from src.config import Config
from src.logging.decision_logger import DecisionLogger
from src.market_data.market_data_service import MarketDataService
from src.models.belief_state import LatentBeliefState
from src.models.market_definition import MarketMicrostructure, OrderBookSnapshot
from src.registry.market_registry import MarketRegistry
from src.backtest.replay_runner import ReplayRunner
from src.execution.paper_execution import PaperExecutionEngine
from src.execution.live_execution import LiveExecutionEngine
from src.risk.risk_engine import RiskEngine
from src.state.portfolio_state import PortfolioState
from src.news.ingestion import NewsIngestionService


class BotServices:
    """Container for all initialized services."""

    def __init__(
        self,
        config: Config,
        markets_yaml: str = "config/markets.yaml",
        live_dry_run: bool = True,
    ) -> None:
        self.config = config
        self.registry = MarketRegistry()
        self.registry.load_from_yaml(markets_yaml)
        self.logger = DecisionLogger(config.DB_PATH)
        self.runner = ReplayRunner(config, self.registry, self.logger)
        self.news_service = NewsIngestionService(config)

        self.portfolio = PortfolioState(config)
        self.market_data = MarketDataService(config)
        self.risk_engine = RiskEngine(config)

        if config.PAPER_MODE:
            self.execution = PaperExecutionEngine(config, self.portfolio)
        else:
            # Private key required for real orders but not for dry-run simulation
            if not live_dry_run and not config.POLYGON_PRIVATE_KEY:
                raise RuntimeError(
                    "POLYGON_PRIVATE_KEY is required for live trading. "
                    "Set it in .env or use --dry-run / PAPER_MODE=True."
                )
            self.execution = LiveExecutionEngine(
                config, self.portfolio, self.registry, dry_run=live_dry_run
            )
            mode = "DRY-RUN" if live_dry_run else "LIVE"
            print(f"[init] Live execution engine initialized ({mode})")

        # Load persisted belief states into runner
        for market_id in self.registry.active_market_ids():
            state = self.portfolio.get_or_init_belief_state(
                market_id, config.INITIAL_UNCERTAINTY_STD
            )
            self.runner.set_state(state)

        self._last_news_ts: float = time.time()
        self._system_state: dict = {
            "starting_cash": config.PAPER_STARTING_CASH,
            "consecutive_fill_failures": 0,
            "last_news_ts": time.time(),
        }


async def news_loop(services: BotServices) -> None:
    """Poll news sources and process items through the signal pipeline."""
    cfg = services.config
    print("[news_loop] Started")
    while True:
        try:
            items = await services.news_service.poll_async()
            if items:
                services._system_state["last_news_ts"] = time.time()
                print(f"[news_loop] {len(items)} new items")

            # Get latest books for all active markets
            books: Dict[str, OrderBookSnapshot] = {}
            for market_id in services.registry.active_market_ids():
                snap = services.market_data.get_latest(market_id)
                if snap:
                    books[market_id] = snap

            for item in items:
                events = services.runner.process_news_item(item, books)
                for event in events:
                    decision = event.decision
                    if decision.action == "hold":
                        continue

                    book = event.book or books.get(event.market_id)
                    if not book:
                        continue

                    # Risk check
                    ok, flags = services.risk_engine.validate(
                        decision,
                        services.portfolio,
                        book,
                        event.features.credibility,
                        event.features.relevance,
                    )
                    decision.risk_flags.extend(flags)

                    if ok:
                        fill = services.execution.submit_marketable_order(decision, book)
                        if fill is not None:
                            services.logger.log_fill(fill)
                            mode = "paper" if cfg.PAPER_MODE else ("dry_run" if getattr(services.execution, "dry_run", False) else "live")
                            print(
                                f"[{mode}] FILL {decision.action.upper()} {decision.market_id} "
                                f"@ {fill.price:.3f} × {fill.size:.2f} | edge={decision.expected_edge:.3f}"
                            )
                    else:
                        print(
                            f"[signal] {decision.action.upper()} {decision.market_id} "
                            f"fair={event.state_after.fair_yes:.3f} "
                            f"edge={decision.expected_edge:.3f} "
                            f"flags={flags}"
                        )

        except Exception as e:
            print(f"[news_loop] Error: {e}")

        await asyncio.sleep(cfg.NEWS_POLL_INTERVAL_SECONDS)


async def book_refresh_loop(services: BotServices) -> None:
    """Periodically refresh order books and apply background drift."""
    cfg = services.config
    print("[book_loop] Started")
    while True:
        try:
            for market_id in services.registry.active_market_ids():
                market = services.registry.get_market(market_id)
                try:
                    snap = await services.market_data.fetch_orderbook_async(market)
                    services.logger.log_snapshot(snap)

                    state = services.runner.get_or_init_state(market_id)
                    prev_mid = None
                    old_snap = services.market_data.get_latest(market_id)
                    if old_snap:
                        prev_mid = old_snap.mid_yes

                    micro = services.market_data.compute_microstructure(snap, prev_mid)
                    dt = time.time() - state.last_model_update_ts
                    state = services.runner.belief_updater.apply_background_update(
                        state, micro, {}, dt
                    )
                    services.runner.set_state(state)
                    services.portfolio.save_belief_state(state)
                except Exception as e:
                    print(f"[book_loop] Error for {market_id}: {e}")

            # Propagate consecutive errors from live execution engine
            if hasattr(services.execution, "consecutive_errors"):
                services._system_state["consecutive_fill_failures"] = services.execution.consecutive_errors()

            # Check halt conditions
            services._system_state["current_equity"] = services.portfolio.current_equity(
                {mid: services.runner.get_or_init_state(mid)
                 for mid in services.registry.active_market_ids()}
            )
            halt, reasons = services.risk_engine.should_halt(services._system_state)
            if halt:
                print(f"[HALT] {reasons}")

        except Exception as e:
            print(f"[book_loop] Error: {e}")

        await asyncio.sleep(cfg.REFRESH_INTERVAL_SECONDS)


async def status_loop(services: BotServices) -> None:
    """Print a periodic status summary."""
    while True:
        await asyncio.sleep(60)
        summary = services.portfolio.summary()
        fills = services.execution.fill_count()
        print(
            f"[status] cash=${summary['cash']:.2f} "
            f"pnl=${summary['realized_pnl']:.2f} "
            f"exposure=${summary['total_exposure']:.2f} "
            f"fills={fills} "
            f"positions={summary['open_positions']}"
        )


async def run(
    config: Config,
    markets_yaml: str = "config/markets.yaml",
    live_dry_run: bool = True,
) -> None:
    services = BotServices(config, markets_yaml, live_dry_run=live_dry_run)
    mode = "paper" if config.PAPER_MODE else f"live({'dry_run' if live_dry_run else 'REAL'})"
    print(f"[main] Starting bot | mode={mode} | db={config.DB_PATH}")
    print(f"[main] Tracking {len(services.registry.active_market_ids())} markets")
    await asyncio.gather(
        news_loop(services),
        book_refresh_loop(services),
        status_loop(services),
    )
