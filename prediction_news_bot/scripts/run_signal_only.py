#!/usr/bin/env python3
"""
Phase 1 CLI — run the signal pipeline in dry-run mode.
Polls live news, prints structured JSON trade candidates without executing anything.

Usage:
    cd prediction_news_bot
    python scripts/run_signal_only.py [--once] [--markets config/markets.yaml]
"""
import argparse
import asyncio
import json
import os
import sys
import time
from pathlib import Path

# Ensure src/ is on path
sys.path.insert(0, str(Path(__file__).parent.parent))

from dotenv import load_dotenv
load_dotenv(Path(__file__).parent.parent.parent / ".env")

from src.config import Config
from src.logging.decision_logger import DecisionLogger
from src.registry.market_registry import MarketRegistry
from src.backtest.replay_runner import ReplayRunner
from src.news.ingestion import NewsIngestionService


def format_event(event) -> dict:
    """Format a ReplayEvent as the structured output described in plan.md."""
    s = event.state_after
    f = event.features
    d = event.decision
    return {
        "market_id": event.market_id,
        "fair_yes": round(s.fair_yes, 4),
        "market_yes_ask": round(event.book.yes_ask, 4) if event.book else None,
        "buy_yes_edge": round(event.edges.get("buy_yes", 0), 4),
        "buy_no_edge": round(event.edges.get("buy_no", 0), 4),
        "confidence": round(d.confidence, 4),
        "uncertainty_std": round(s.uncertainty_std, 4),
        "action": d.action,
        "size": d.size,
        "reasons": f.explanation[:3],
        "source_credibility": round(f.credibility, 4),
        "relevance": round(f.relevance, 4),
        "direction": round(f.direction, 4),
        "surprise": round(f.surprise, 4),
        "persistence": round(f.persistence, 4),
        "jump_logodds": round(event.jump_logodds, 4),
        "risk_flags": d.risk_flags,
        "news_headline": event.news_item.title,
        "news_source": event.news_item.source,
    }


async def run_once(config: Config, markets_yaml: str) -> None:
    registry = MarketRegistry()
    registry.load_from_yaml(markets_yaml)
    logger = DecisionLogger(config.DB_PATH)
    runner = ReplayRunner(config, registry, logger)
    news_svc = NewsIngestionService(config)

    print(f"[signal] Polling news once... (tracking {len(registry.active_market_ids())} markets)")
    items = news_svc.poll()
    print(f"[signal] Fetched {len(items)} items")
    events = runner.process_many(items)
    trades = [e for e in events if e.decision.action != "hold"]
    print(f"[signal] {len(events)} events | {len(trades)} trade candidates\n")
    for event in events:
        print(json.dumps(format_event(event), indent=2))


async def run_continuous(config: Config, markets_yaml: str) -> None:
    registry = MarketRegistry()
    registry.load_from_yaml(markets_yaml)
    logger = DecisionLogger(config.DB_PATH)
    runner = ReplayRunner(config, registry, logger)
    news_svc = NewsIngestionService(config)

    print(f"[signal] Running continuously (Ctrl+C to stop)")
    while True:
        try:
            items = await news_svc.poll_async()
            if items:
                events = runner.process_many(items)
                for event in events:
                    print(json.dumps(format_event(event), indent=2))
        except Exception as e:
            print(f"[signal] Error: {e}")
        await asyncio.sleep(config.NEWS_POLL_INTERVAL_SECONDS)


def main() -> None:
    parser = argparse.ArgumentParser(description="Phase 1 signal engine (dry-run)")
    parser.add_argument("--once", action="store_true", help="Poll once and exit")
    parser.add_argument("--markets", default="config/markets.yaml")
    parser.add_argument("--db", default="data/signal_only.db")
    parser.add_argument("--min-edge", type=float, default=0.04)
    args = parser.parse_args()

    config = Config.from_env_and_yaml()
    config.DB_PATH = args.db
    config.MIN_EDGE = args.min_edge
    config.PAPER_MODE = False   # signal only — no execution

    os.makedirs("data", exist_ok=True)

    if args.once:
        asyncio.run(run_once(config, args.markets))
    else:
        asyncio.run(run_continuous(config, args.markets))


if __name__ == "__main__":
    main()
