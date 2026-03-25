#!/usr/bin/env python3
"""
Phase 2 CLI — run the full paper trading loop against live Polymarket data.

Usage:
    cd prediction_news_bot
    python scripts/run_paper_trading.py [--markets config/markets.yaml]
    python scripts/run_paper_trading.py --status          # print portfolio summary
    python scripts/run_paper_trading.py --backtest        # run backtest on recorded data
"""
import argparse
import asyncio
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

from dotenv import load_dotenv
load_dotenv(Path(__file__).parent.parent.parent / ".env")

from src.config import Config
from src.main import run as run_bot
from src.state.portfolio_state import PortfolioState
from src.backtest.backtester import Backtester
from src.registry.market_registry import MarketRegistry


def print_status(config: Config) -> None:
    portfolio = PortfolioState(config)
    summary = portfolio.summary()
    print("\n=== Portfolio Status ===")
    for k, v in summary.items():
        print(f"  {k}: {v}")
    positions = portfolio.get_all_positions()
    if positions:
        print("\n=== Open Positions ===")
        for p in positions:
            print(f"  {p.market_id} [{p.side.upper()}] "
                  f"size={p.size:.2f} entry={p.avg_entry_price:.3f} "
                  f"realized_pnl={p.realized_pnl:.2f}")
    portfolio.close()


def run_backtest(config: Config, markets_yaml: str) -> None:
    registry = MarketRegistry()
    registry.load_from_yaml(markets_yaml)
    bt = Backtester(config, registry, config.DB_PATH)
    metrics = bt.run(output_path="data/backtests/latest.json")
    print("\n=== Backtest Results ===")
    import json
    print(json.dumps(metrics.to_dict(), indent=2))


def main() -> None:
    parser = argparse.ArgumentParser(description="Phase 2 paper trading bot")
    parser.add_argument("--markets", default="config/markets.yaml")
    parser.add_argument("--db", default="data/paper_trading.db")
    parser.add_argument("--status", action="store_true", help="Print portfolio status and exit")
    parser.add_argument("--backtest", action="store_true", help="Run backtest on recorded data")
    args = parser.parse_args()

    config = Config.from_env_and_yaml()
    config.DB_PATH = args.db
    config.PAPER_MODE = True

    os.makedirs("data/backtests", exist_ok=True)

    if args.status:
        print_status(config)
        return

    if args.backtest:
        run_backtest(config, args.markets)
        return

    print("=== Prediction Markets News Bot — Paper Trading ===")
    print(f"DB: {config.DB_PATH}")
    print(f"Starting cash: ${config.PAPER_STARTING_CASH:.2f}")
    print(f"Markets yaml: {args.markets}")
    print("Press Ctrl+C to stop.\n")

    try:
        asyncio.run(run_bot(config, args.markets))
    except KeyboardInterrupt:
        print("\n[main] Stopped by user")
        print_status(config)


if __name__ == "__main__":
    main()
