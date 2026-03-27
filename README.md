# Prediction Markets News Bot

A news-driven trading bot for binary prediction markets built on a **jump diffusion** model. Fair value is represented as a latent log-odds belief state updated by two processes: continuous background drift (order flow, time decay) and discrete news jumps (Merton-style Poisson events). The bot compares fair value to executable market prices and trades only when expected edge exceeds fees, slippage, and model uncertainty.

**Target venue:** Polymarket (CLOB, USDC on Polygon)

---

## Architecture

```
news sources (RSS + NewsAPI)
        │
        ▼
news_ingestion → deduper → entity_linker
                                  │
                           candidate markets
                                  │
        ┌─────────────────────────┤
        │                         │
relevance_model              market_data_service
source_ranker                (Polymarket CLOB)
direction_model                   │
surprise_model                    ▼
        │                  OrderBookSnapshot
        ▼                  MarketMicrostructure
NewsImpactFeatures
        │
        ▼
belief_updater  ──── ΔX = α·R·C·D·log(1+S)·(0.5+0.5P)
(log-odds state)──── market blend: X = (1-w)·X_model + w·X_mkt
        │
        ▼
pricing_engine  ──── edge = fair_yes - ask - fees - k·σ
        │
        ▼
risk_engine  ──── validate size, exposure, depth, staleness
        │
        ▼
paper_execution  ──── simulated fill at ask price
portfolio_state  ──── SQLite: cash, positions, fills, belief states
decision_logger  ──── SQLite: full audit trail for replay
```

---

## Project Status

| Phase | Status | Description |
|-------|--------|-------------|
| Phase 1 | **Complete** | Signal engine — news → belief update → fair value → candidate trades (no execution) |
| Phase 2 | **Complete** | Paper trading — live Polymarket data, simulated fills, portfolio tracking, backtesting |
| Phase 3 | **Complete** | Live execution — on-chain order submission via Polygon private key, dry-run mode |

**Test coverage:** 62/62 unit tests passing

---

## Quick Start

```bash
cd prediction_news_bot

# Activate virtual environment
.venv\Scripts\activate          # Windows CMD/PowerShell
source .venv/Scripts/activate   # Git Bash / macOS

# Run Phase 1 — signal engine only, no execution
python scripts/run_signal_only.py --once    # single poll, print JSON output
python scripts/run_signal_only.py           # continuous polling

# Run Phase 2 — paper trading against live Polymarket data
python scripts/run_paper_trading.py         # start the bot
python scripts/run_paper_trading.py --status     # portfolio summary
python scripts/run_paper_trading.py --backtest   # backtest on recorded data

# Run Phase 3 — live trading (set POLYGON_PRIVATE_KEY in .env first)
python scripts/run_live_trading.py --dry-run     # dry-run: logs orders, sends nothing
python scripts/run_live_trading.py --status      # wallet balances + portfolio
python scripts/run_live_trading.py --confirm-live  # REAL orders — see checklist

# Run tests
python -m pytest tests/ -v
```

---

## Configuration

### Environment variables (`.env` in project root)

```bash
NEWSAPI_API_KEY=<your key>          # newsapi.org — free tier: 100 req/day
POLYMARKET_API_KEY=<your key>       # Polymarket CLOB API key (read-only for Phase 1/2)
POLYGON_PRIVATE_KEY=<key>           # Polygon private key — Phase 3 live trading
```

### Strategy parameters (`config/strategy.yaml`)

| Parameter | Default | Description |
|-----------|---------|-------------|
| `ALPHA` | 0.5 | Jump magnitude scaling factor |
| `MIN_RELEVANCE` | 0.55 | Minimum relevance score to process a news item |
| `MIN_CREDIBILITY` | 0.65 | Minimum source credibility to process |
| `MIN_EDGE` | 0.04 | Minimum net edge (after fees + uncertainty) to trade |
| `UNCERTAINTY_PENALTY_K` | 1.0 | k·σ added to required edge |
| `FEE_RATE` | 0.02 | Polymarket taker fee (2%) |
| `MAX_TRADE_NOTIONAL` | $100 | Max dollar size per trade |
| `MAX_MARKET_EXPOSURE` | $300 | Max total exposure per market |
| `PAPER_STARTING_CASH` | $10,000 | Starting virtual cash for paper trading |

### Markets (`config/markets.yaml`)

5 sample Polymarket markets pre-configured:
- `fed-rate-cut-2026-05` — Will the Fed cut rates at May 2026 FOMC?
- `trump-tariff-90day-extended-2026` — Will Trump extend the tariff pause?
- `ukraine-ceasefire-2026-q2` — Will there be a Ukraine ceasefire by Q2 2026?
- `btc-100k-2026-q2` — Will Bitcoin hit $100k by Q2 2026?
- `us-recession-2026` — Will the US enter a recession in 2026?

To add real Polymarket markets, fill in `condition_id` and `token_id_yes` fields from the Polymarket CLOB API.

---

## Module Reference

```
prediction_news_bot/
├── config/
│   ├── markets.yaml          # market definitions (entities, keywords, catalysts)
│   ├── sources.yaml          # news source configuration
│   └── strategy.yaml         # model parameters
├── src/
│   ├── config.py             # Config dataclass with all parameters
│   ├── main.py               # async event loop (news + book refresh)
│   ├── models/               # MarketDefinition, NewsItem, LatentBeliefState, etc.
│   ├── registry/             # MarketRegistry — entity/keyword candidate lookup
│   ├── market_data/          # Polymarket CLOB wrapper (py-clob-client)
│   ├── news/                 # ingestion (RSS+NewsAPI), deduper, entity_linker
│   ├── signal/               # belief_updater, relevance, direction, source_ranker, surprise
│   ├── pricing/              # edge computation with fee + uncertainty cost
│   ├── risk/                 # trade validation, exposure caps, system halt
│   ├── execution/            # paper_execution (Phase 2)
│   ├── state/                # portfolio_state (SQLite: cash, positions, fills, belief states)
│   ├── logging/              # decision_logger (full audit trail to SQLite)
│   └── backtest/             # backtester, replay_runner, data_loader
├── scripts/
│   ├── run_signal_only.py    # Phase 1 CLI
│   ├── run_paper_trading.py  # Phase 2 CLI
│   └── run_live_trading.py   # Phase 3 CLI (dry-run + live)
└── tests/                    # 62 unit tests
```

---

## The Jump Diffusion Model

**State:** latent log-odds of YES:
```
X_t = log(p_t / (1 - p_t))        p_t = sigmoid(X_t)
```

**News jump:**
```
ΔX = α · R · C · D · log(1 + S) · (0.5 + 0.5·P)

R = relevance [0,1]   C = credibility [0,1]   D = direction [-1,1]
S = surprise ≥ 0      P = persistence [0,1]   α = 0.5 (default)
```

**Trade threshold:**
```
edge = fair_yes - ask - fee_rate - slippage - k·σ  >  MIN_EDGE
```

See `plan.md` for full theory, gap analysis, and calibration notes.

---

## Backtesting

```bash
# Collect live data first (run paper trading for a few days)
python scripts/run_paper_trading.py

# Then backtest on recorded data
python scripts/run_paper_trading.py --backtest
```

Metrics: PnL, hit rate, avg edge at entry, per-source-type / per-event-type breakdown, false positive rate. Ablation suite tests each component in isolation.

---

## Going Live (Phase 3)

Phase 3 is implemented. To use it:

1. Fill in `token_id_yes` and `token_id_no` in `config/markets.yaml` for each market you want to trade (find these in the Polymarket CLOB API or UI)
2. Set `POLYGON_PRIVATE_KEY` in `.env`
3. Deposit USDC on Polymarket and ensure ≥0.1 MATIC on Polygon for gas
4. Test with dry-run first: `python scripts/run_live_trading.py --dry-run`
5. When satisfied: `python scripts/run_live_trading.py --confirm-live`

**Do not go live until paper trading backtest shows consistent positive edge.**
