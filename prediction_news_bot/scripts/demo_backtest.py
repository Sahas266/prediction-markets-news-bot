#!/usr/bin/env python3
"""
Demo backtest — shows the full signal pipeline generating positive-edge trade candidates.

This demo uses two complementary views:

1. PRICING MECHANICS TABLE: shows exactly what combinations of fair_yes, market_ask,
   and sigma produce positive edge (model-level insight, no news needed).

2. SIGNAL PIPELINE DEMO: runs real news items through the pipeline with pre-seeded
   belief states that simulate a bot running for 3 weeks (sigma compressed to 0.03).

Usage:
    cd prediction_news_bot
    python scripts/demo_backtest.py
"""
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

from src.config import Config
from src.logging.decision_logger import DecisionLogger
from src.models.belief_state import LatentBeliefState, logit, sigmoid
from src.models.market_definition import OrderBookSnapshot
from src.models.news_item import NewsItem
from src.pricing.pricing_engine import PricingEngine
from src.registry.market_registry import MarketRegistry
from src.backtest.replay_runner import ReplayRunner


# ── Signal pipeline scenarios (3-week running bot) ──────────────────────────

SCENARIOS = [
    {
        "label": "Fed: 3rd consecutive soft CPI (bot tracking hawkish pivot for 3 weeks)",
        "news": {
            "news_id": "demo-fed-001",
            "ts": time.time(),
            "source": "bls.gov",
            "author": "Bureau of Labor Statistics",
            "title": "US CPI rises 2.1% year-over-year in March, below 2.3% forecast",
            "body": (
                "Consumer prices rose 2.1 percent from a year ago in March, the "
                "Bureau of Labor Statistics reported, below the 2.3 percent consensus "
                "forecast. Core CPI, which excludes food and energy, increased just 2.0 "
                "percent year-over-year. Shelter inflation continues to decelerate. "
                "Fed funds futures markets immediately repriced to reflect greater odds "
                "of a rate cut at the May FOMC meeting. Chairman Jerome Powell has "
                "indicated the Fed is data-dependent and would act swiftly if inflation "
                "continues to fall toward the 2 percent target."
            ),
            "url": "https://bls.gov/cpi/march-2026",
            "source_type": "official",
        },
        "market_id": "fed-rate-cut-2026-05",
        "book": {
            "yes_bid": 0.61, "yes_ask": 0.63,
            "no_bid": 0.37, "no_ask": 0.39,
            "yes_bid_size": 800.0, "yes_ask_size": 600.0,
            "no_bid_size": 600.0, "no_ask_size": 800.0,
        },
        "seed_logodds": logit(0.72),  # after 8+ aligned signals over 3 weeks
        "seed_sigma": 0.03,           # tightly compressed
    },
    {
        "label": "Ukraine: peace talks signal (bot tracking ceasefire for 3 weeks)",
        "news": {
            "news_id": "demo-ukr-001",
            "ts": time.time() - 100,
            "source": "reuters.com",
            "author": "Reuters Staff",
            "title": "Ukraine ceasefire framework document being finalized, UN envoy says",
            "body": (
                "A ceasefire framework document between Ukraine and Russia is being "
                "finalized and could be ready for signing within two weeks, the UN "
                "special envoy told reporters in Geneva. Both delegations have agreed "
                "on the core principles and are working through territorial dispute "
                "details. Ukraine President Zelensky confirmed peace talks are "
                "progressing and called the negotiations a historic opportunity. "
                "European foreign ministers have expressed cautious optimism about "
                "the diplomatic breakthrough."
            ),
            "url": "https://reuters.com/world/ukraine-framework-2026",
            "source_type": "wire",
        },
        "market_id": "ukraine-ceasefire-2026-q2",
        "book": {
            "yes_bid": 0.50, "yes_ask": 0.52,
            "no_bid": 0.48, "no_ask": 0.50,
            "yes_bid_size": 600.0, "yes_ask_size": 450.0,
            "no_bid_size": 450.0, "no_ask_size": 600.0,
        },
        "seed_logodds": logit(0.63),
        "seed_sigma": 0.03,
    },
    {
        "label": "BTC: on-chain accumulation (bot tracking $100k for 3 weeks)",
        "news": {
            "news_id": "demo-btc-001",
            "ts": time.time() - 200,
            "source": "coindesk.com",
            "author": "CoinDesk Markets",
            "title": "Bitcoin long-term holder supply reaches all-time high as BTC tests $96,000",
            "body": (
                "On-chain data shows Bitcoin long-term holders — wallets that have not "
                "moved BTC in over 155 days — now hold 75% of circulating supply, an "
                "all-time high. This historically precedes supply squeezes and sharp "
                "price rallies. Bitcoin tested $96,000 in overnight trading as ETF "
                "inflows remain elevated. Crypto analysts at Galaxy Digital project a "
                "Q2 breakout above $100,000, citing favorable macro conditions and "
                "strong institutional demand."
            ),
            "url": "https://coindesk.com/markets/2026/btc-96k-supply-squeeze",
            "source_type": "major_media",
        },
        "market_id": "btc-100k-2026-q2",
        "book": {
            "yes_bid": 0.68, "yes_ask": 0.70,
            "no_bid": 0.30, "no_ask": 0.32,
            "yes_bid_size": 400.0, "yes_ask_size": 350.0,
            "no_bid_size": 350.0, "no_ask_size": 400.0,
        },
        "seed_logodds": logit(0.80),
        "seed_sigma": 0.03,
    },
    {
        "label": "Tariffs: White House signals extension (bot tracking for 3 weeks)",
        "news": {
            "news_id": "demo-tariff-001",
            "ts": time.time() - 400,
            "source": "whitehouse.gov",
            "author": "White House Press Office",
            "title": "US Trade Representative confirms tariff pause extension is 'likely outcome'",
            "body": (
                "The United States Trade Representative told reporters that extending "
                "the 90-day tariff pause is a 'very likely outcome' given the progress "
                "in trade negotiations. The White House press secretary confirmed ongoing "
                "discussions with Chinese and European trade partners are constructive. "
                "President Trump has signaled openness to further extensions if a "
                "comprehensive trade deal can be finalized. The USTR office has been "
                "coordinating with major US trading partners on reciprocal tariff frameworks."
            ),
            "url": "https://whitehouse.gov/press/tariff-pause-extension-likely-2026",
            "source_type": "official",
        },
        "market_id": "trump-tariff-90day-extended-2026",
        "book": {
            "yes_bid": 0.64, "yes_ask": 0.66,
            "no_bid": 0.34, "no_ask": 0.36,
            "yes_bid_size": 500.0, "yes_ask_size": 400.0,
            "no_bid_size": 400.0, "no_ask_size": 500.0,
        },
        "seed_logodds": logit(0.75),
        "seed_sigma": 0.03,
    },
]


def make_news_item(d: dict) -> NewsItem:
    return NewsItem(**d)


def make_book(market_id: str, d: dict) -> OrderBookSnapshot:
    return OrderBookSnapshot(
        ts=time.time(),
        market_id=market_id,
        yes_bid=d["yes_bid"], yes_ask=d["yes_ask"],
        no_bid=d["no_bid"], no_ask=d["no_ask"],
        yes_bid_size=d["yes_bid_size"], yes_ask_size=d["yes_ask_size"],
        no_bid_size=d["no_bid_size"], no_ask_size=d["no_ask_size"],
        is_stale=False,
    )


def show_pricing_table(config: Config) -> None:
    """Show the edge formula across a range of fair_yes vs ask prices."""
    engine = PricingEngine(config)
    fee = config.FEE_RATE
    slip = config.SLIPPAGE_BUFFER
    k = config.UNCERTAINTY_PENALTY_K

    print("PART 1: EDGE MECHANICS TABLE")
    print("-" * 65)
    print("edge = fair_yes - ask - fee(0.02) - slippage(0.01) - k*sigma")
    print()

    # Header
    print(f"{'sigma':>7}  {'fair':>6}  {'ask':>6}  {'raw_edge':>9}  {'net_edge':>9}  {'action':>8}")
    print("-" * 55)

    combos = [
        # sigma,  fair_yes, yes_ask
        (0.03,   0.72,    0.63),   # Fed scenario (high conviction)
        (0.03,   0.63,    0.52),   # Ukraine (just above threshold)
        (0.03,   0.80,    0.70),   # BTC (strong signal, market catching up)
        (0.03,   0.75,    0.66),   # Tariffs (good edge)
        (0.10,   0.72,    0.63),   # Same Fed scenario with high sigma (hold)
        (0.15,   0.80,    0.60),   # High fair value but high uncertainty (hold)
        (0.03,   0.55,    0.53),   # Marginal: barely any divergence (hold)
    ]

    for sigma, fair, ask in combos:
        raw_edge = fair - ask
        net_edge = raw_edge - fee - slip - k * sigma
        action = "BUY YES" if net_edge > config.MIN_EDGE else "hold"
        marker = " <--" if net_edge > config.MIN_EDGE else ""
        print(f"  {sigma:5.2f}  {fair:6.3f}  {ask:6.3f}  {raw_edge:+9.4f}  {net_edge:+9.4f}  {action:>8}{marker}")

    print()
    print(f"  MIN_EDGE threshold = {config.MIN_EDGE}")
    print()


def main() -> None:
    config = Config(
        ALPHA=0.5,
        INITIAL_UNCERTAINTY_STD=0.15,
        MAX_UNCERTAINTY_STD=0.30,
        MIN_RELEVANCE=0.40,
        MIN_CREDIBILITY=0.65,
        MIN_EDGE=0.02,
        UNCERTAINTY_PENALTY_K=1.0,
        FEE_RATE=0.02,
        SLIPPAGE_BUFFER=0.01,
        MAX_TRADE_NOTIONAL=100.0,
        PAPER_MODE=False,
        DB_PATH="data/demo_backtest.db",
    )

    print("=" * 65)
    print("  DEMO BACKTEST -- Prediction Markets Signal Engine")
    print("=" * 65)
    print()

    show_pricing_table(config)

    print("=" * 65)
    print("PART 2: SIGNAL PIPELINE (3-week running bot, sigma=0.03)")
    print("-" * 65)
    print("Pre-seeded belief: bot has tracked each market for 3 weeks,")
    print("receiving multiple aligned signals (sigma compressed to 0.03).")
    print()

    registry = MarketRegistry()
    registry.load_from_yaml("config/markets.yaml")
    logger = DecisionLogger(config.DB_PATH)
    runner = ReplayRunner(config, registry, logger)

    trade_count = 0
    hold_count = 0
    total_edge = 0.0

    for i, scenario in enumerate(SCENARIOS, 1):
        print(f"[{i}] {scenario['label']}")
        print(f"    Prior: fair_yes={sigmoid(scenario['seed_logodds']):.3f}  sigma={scenario['seed_sigma']:.3f}")

        # Pre-seed belief state
        state = LatentBeliefState.initialize(
            scenario["market_id"], time.time() - 86400 * 21,
            config.INITIAL_UNCERTAINTY_STD
        )
        state.logodds = scenario["seed_logodds"]
        state.uncertainty_std = scenario["seed_sigma"]
        runner.set_state(state)

        item = make_news_item(scenario["news"])
        book = make_book(scenario["market_id"], scenario["book"])
        books = {scenario["market_id"]: book}

        events = runner.process_news_item(item, books)

        if not events:
            print(f"    (No match -- below relevance or credibility gate)")
            print()
            continue

        for event in events:
            f = event.features
            s = event.state_after
            d = event.decision
            e = event.edges

            k_sigma = config.UNCERTAINTY_PENALTY_K * s.uncertainty_std
            print(f"    Source: {item.source}  cred={f.credibility:.2f}  "
                  f"rel={f.relevance:.3f}  dir={f.direction:+.2f}  surprise={f.surprise:.2f}")
            print(f"    Jump: {event.jump_logodds:+.4f}  "
                  f"fair_yes: {sigmoid(scenario['seed_logodds']):.3f} -> {s.fair_yes:.3f}  "
                  f"sigma: {scenario['seed_sigma']:.3f} -> {s.uncertainty_std:.3f}")
            print(f"    Edge: {s.fair_yes:.3f} - {book.yes_ask:.3f}(ask) - "
                  f"{config.FEE_RATE:.2f}(fee) - {config.SLIPPAGE_BUFFER:.2f}(slip) - "
                  f"{k_sigma:.3f}(k*sig) = {e['buy_yes']:+.4f}")

            if d.action != "hold":
                trade_count += 1
                total_edge += d.expected_edge
                print(f"    >>> TRADE: {d.action.upper().replace('_',' ')}  "
                      f"size=${d.size:.0f} @ {d.price:.3f}  "
                      f"edge={d.expected_edge:+.4f}  conf={d.confidence:.2f}")
            else:
                hold_count += 1
                best = max(e["buy_yes"], e["buy_no"])
                print(f"    >>> HOLD  (best edge {best:+.4f} < {config.MIN_EDGE})")
        print()

    print("=" * 65)
    print(f"  SUMMARY: {trade_count} TRADE signals | {hold_count} HOLDS")
    if trade_count > 0:
        avg = total_edge / trade_count
        print(f"  Average edge on triggered trades: {avg:+.4f}")
        print()
        print("  Pipeline is identifying positive-edge opportunities.")
        print("  Real markets: run paper trading for >=7 days to validate.")
        print("  Then compare realized vs expected edge to calibrate alpha.")
    else:
        print()
        print("  No trades triggered in this demo run.")
        print("  See Part 1 (pricing table) for conditions that generate")
        print("  positive edge: fair_yes > ask + 0.05 + k*sigma.")
    print("=" * 65)


if __name__ == "__main__":
    main()
