#!/usr/bin/env python3
"""
Phase 3 CLI -- live trading against Polymarket CLOB with real USDC.

Usage:
    cd prediction_news_bot

    # Dry-run (default) -- logs what would be submitted, no real orders
    python scripts/run_live_trading.py --dry-run

    # Go live -- requires POLYGON_PRIVATE_KEY in .env AND explicit --confirm-live flag
    python scripts/run_live_trading.py --confirm-live

    # Status / balance check
    python scripts/run_live_trading.py --status

Requirements:
  - .env file with POLYGON_PRIVATE_KEY set
  - markets.yaml with token_id_yes / token_id_no filled in for each market
  - Sufficient USDC on Polymarket and MATIC on Polygon for gas

WARNING: This script submits real on-chain orders. Losses are real.
         Do not run live until paper trading shows consistent positive edge.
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
from src.execution.live_execution import LiveExecutionEngine
from src.main import run as run_bot
from src.registry.market_registry import MarketRegistry
from src.state.portfolio_state import PortfolioState


_LIVE_BANNER = """
================================================================
     PREDICTION MARKETS BOT -- LIVE TRADING MODE
================================================================
  Real USDC will be spent. Real orders will be submitted.
  Losses are permanent and irreversible.

  Checklist before going live:
    [x] Paper trading ran for >=7 days with positive edge
    [x] All market token_id_yes/token_id_no fields filled in
    [x] POLYGON_PRIVATE_KEY set in .env
    [x] USDC deposited on Polymarket
    [x] MATIC available for gas (>=0.1 MATIC recommended)
================================================================
"""

_DRY_RUN_BANNER = """
================================================================
     PREDICTION MARKETS BOT -- LIVE DRY-RUN MODE
================================================================
  Simulates live order submission without real transactions.
  Uses your real POLYGON_PRIVATE_KEY to calculate addresses
  and check balances, but sends NO orders to the chain.
================================================================
"""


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


def check_balances(config: Config) -> None:
    """Print USDC and MATIC balances for the configured wallet."""
    if not config.POLYGON_PRIVATE_KEY:
        print("NOTE: POLYGON_PRIVATE_KEY not set -- skipping balance check.")
        return

    portfolio = PortfolioState(config)
    registry = MarketRegistry()
    engine = LiveExecutionEngine(config, portfolio, registry, dry_run=True)

    print("\n=== Wallet Balances ===")
    try:
        usdc = engine.check_usdc_balance()
        print(f"  USDC (Polymarket collateral): ${usdc:.2f}")
    except Exception as e:
        print(f"  USDC check failed: {e}")

    try:
        matic = engine.check_matic_balance()
        status = "OK" if matic >= config.MIN_MATIC_BALANCE else "LOW -- top up MATIC for gas"
        print(f"  MATIC (Polygon gas):           {matic:.4f} [{status}]")
    except Exception as e:
        print(f"  MATIC check failed: {e}")

    portfolio.close()


def validate_market_token_ids(markets_yaml: str) -> list[str]:
    """Return list of markets missing token_id_yes or token_id_no."""
    registry = MarketRegistry()
    registry.load_from_yaml(markets_yaml)
    missing = []
    for mid in registry.active_market_ids():
        m = registry.get_market(mid)
        if m and (not m.token_id_yes or not m.token_id_no):
            missing.append(mid)
    return missing


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Phase 3 live trading bot",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument("--markets", default="config/markets.yaml")
    parser.add_argument("--db", default="data/live_trading.db")
    parser.add_argument(
        "--dry-run",
        action="store_true",
        default=True,
        help="(default) Log orders without submitting. Safe to run anytime.",
    )
    parser.add_argument(
        "--confirm-live",
        action="store_true",
        default=False,
        help="Actually submit orders. Requires POLYGON_PRIVATE_KEY and all token IDs set.",
    )
    parser.add_argument(
        "--status",
        action="store_true",
        help="Print portfolio status and wallet balances, then exit.",
    )
    args = parser.parse_args()

    config = Config.from_env_and_yaml()
    config.DB_PATH = args.db
    config.PAPER_MODE = False  # Phase 3: live mode

    os.makedirs("data", exist_ok=True)

    if args.status:
        print_status(config)
        check_balances(config)
        return

    # Determine dry-run vs live
    live_dry_run = not args.confirm_live

    if args.confirm_live:
        # Extra safety gates for real trading
        if not config.POLYGON_PRIVATE_KEY:
            print("ERROR: POLYGON_PRIVATE_KEY not set. Add it to .env before going live.")
            sys.exit(1)

        missing_tokens = validate_market_token_ids(args.markets)
        if missing_tokens:
            print("ERROR: The following markets are missing token_id_yes/token_id_no:")
            for mid in missing_tokens:
                print(f"  - {mid}")
            print("Fill these in config/markets.yaml before going live.")
            sys.exit(1)

        print(_LIVE_BANNER)
        check_balances(config)

        # Final confirmation prompt
        confirm = input("\nType 'I UNDERSTAND' to begin live trading: ").strip()
        if confirm != "I UNDERSTAND":
            print("Aborted.")
            sys.exit(0)
    else:
        print(_DRY_RUN_BANNER)

    print(f"DB: {config.DB_PATH}")
    print(f"Markets: {args.markets}")
    mode_label = "LIVE" if args.confirm_live else "DRY-RUN"
    print(f"Mode: {mode_label}")
    print("Press Ctrl+C to stop.\n")

    try:
        asyncio.run(run_bot(config, args.markets, live_dry_run=live_dry_run))
    except KeyboardInterrupt:
        print("\n[main] Stopped by user")
        print_status(config)


if __name__ == "__main__":
    main()
