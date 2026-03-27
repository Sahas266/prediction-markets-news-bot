# Prediction Markets News Bot — Revised Plan

> Reviewed and improved from `initialplan.md`.
> Author: Claude Sonnet 4.6 + strategy review session, 2026-03-24.
> **Updated 2026-03-25**: All three phases implemented. 62/62 tests passing.

---

## Implementation Status

| Phase | Status | Details |
|-------|--------|---------|
| Phase 1: Signal Engine | **✅ Complete** | 17 modules, 62/62 tests passing |
| Phase 2: Paper Trading | **✅ Complete** | Live Polymarket data, simulated fills, portfolio tracking, backtesting |
| Phase 3: Live Execution | **✅ Complete** | py-clob-client signed order submission, dry-run + live modes |

**Environment:** `.venv/` at `prediction_news_bot/.venv/` — activate with `source .venv/Scripts/activate` (Git Bash) or `.venv\Scripts\activate` (CMD).

**Key env vars (`.env` in project root):**
- `NEWSAPI_API_KEY` — NewsAPI.org key (note: `NEWSAPI_API_KEY`, not `NEWSAPI_KEY`)
- `POLYMARKET_API_KEY` — Polymarket CLOB key (read-only for Phase 1/2)

---

## Part 0: Strategy Review — Jump Diffusion for Prediction Markets

This section explains the theory behind the bot for readers who are not familiar with jump diffusion models. It also evaluates how well the initial draft applies the theory.

### 0.1 What is Jump Diffusion?

Jump diffusion is a class of stochastic processes that combine two types of randomness:

1. **Continuous diffusion** — small, continuous, normally-distributed random changes over time (Brownian motion). Think of a stock's price jittering slightly every second due to order flow.

2. **Discrete jumps** — sudden, large, discontinuous changes triggered by events (Poisson process). Think of a stock gapping 10% on an earnings surprise.

The classic model is **Merton (1976)**:

```
dS/S = (μ - λk̄) dt  +  σ dW  +  (J - 1) dN
       ───────────────   ──────   ─────────────
       drift term        diffusion   jump term
```

Where:
- `μ dt` = expected drift per unit time
- `σ dW` = Brownian motion (continuous, small, Gaussian)
- `dN` = Poisson jump counter — fires with intensity λ (expected jumps/unit time)
- `J` = jump multiplier; `log(J) ~ Normal(μ_J, σ_J²)`
- `k̄ = E[J - 1]` = compensation term so the drift is correctly stated

### 0.2 Why Jump Diffusion Fits Prediction Markets

Prediction markets trade on **information**. Their prices represent collective beliefs about the probability of a binary outcome. This creates a natural two-regime dynamic:

| Regime | Driver | Model component |
|--------|--------|-----------------|
| Between events | Order flow, time decay toward 50%, related market movements | Continuous background drift |
| On news | Earnings, rulings, announcements, policy changes | Discrete jump |

Prediction markets are arguably *more* jump-driven than equities. A "Will X win?" market barely moves for days, then teleports 20 cents on a single headline. Jump diffusion is the right mental model.

### 0.3 Why Model Log-Odds, Not Price

The initial plan makes a key correct choice: modeling the latent fair probability in **log-odds** space rather than in probability space directly.

```
X_t = log( p_t / (1 - p_t) )    ← log-odds (logit transform)
p_t = 1 / (1 + exp(-X_t))       ← back to probability (sigmoid)
```

**Why this is better:**

- **Log-odds is unbounded** (lives on the real line). Brownian motion and linear models work naturally in unbounded spaces. Probability lives on [0, 1], which makes arithmetic messy near the extremes.
- **Log-odds updates are additive and Bayesian.** In Bayesian inference, if you have a prior log-odds `X_prior` and a likelihood with log-odds `X_evidence`, the posterior is simply their sum (under the log-linear likelihood assumption). News jumps in log-odds space are Bayesian updates.
- **Calibration.** Logit-space prediction errors have nicer statistical properties than probability-space errors.

This is exactly the approach used in:
- Kalman filter-style belief trackers
- Log-linear Bayesian classifiers
- Market microstructure models of informed trading (Kyle 1985)

### 0.4 The Jump Formula — Evaluation

The proposed jump formula is:

```
ΔX = α · R · C · D · log(1 + S) · (0.5 + 0.5·P)
```

Where R=relevance, C=credibility, D=direction ∈ [-1,1], S=surprise ≥ 0, P=persistence ∈ [0,1].

**What it gets right:**

- **Multiplicative structure** correctly captures joint necessity: low relevance OR low credibility should suppress the whole jump. The product achieves this.
- **Signed direction** D ∈ [-1, 1] means the formula handles YES-positive and YES-negative news symmetrically.
- **`log(1 + S)`** creates diminishing returns to surprise — the marginal value of going from S=5 to S=10 is less than going from S=0 to S=5. This is realistic.
- **`(0.5 + 0.5·P)`** means jumps are at least half-strength even for low-persistence news (e.g., a rumor still moves the market somewhat), but high-persistence news gets full credit. This is a reasonable prior.

**Gaps and calibration concerns:**

1. **The scale of α is unspecified.** If D=1, R=1, C=1, S=2 (medium surprise), P=1: `ΔX = α · log(3) ≈ 1.1α`. A shift of +1.1 in log-odds moves probability from 50% → 75%. Is that the right scale for a major unscheduled announcement? Probably yes for very high α, but α needs empirical calibration. Start with `α = 0.5` for MVP.

2. **R, C are independent but should interact more.** A highly credible source about an irrelevant topic should suppress differently than a slightly relevant source with low credibility. The product R·C handles this, but consider adding a minimum threshold gate before the formula runs (already in the decision loop — good).

3. **Uncertainty propagation is missing from the jump.** The formula updates the point estimate but doesn't update `uncertainty_std`. A Bayesian treatment would shrink uncertainty after a high-credibility, high-relevance update. This is important for the edge filter: `edge > fees + k·σ`.

### 0.5 The Background Update — Evaluation

```
slow_update = β₁·imbalance + β₂·related_move + β₃·time_hazard
```

**What it gets right:** Simple, interpretable, tunable. Good for MVP.

**Gaps:**

1. **Time hazard** — the plan mentions "time decay" but doesn't define it. In prediction markets, as the deadline approaches, the market converges to 0 or 1. Far from the deadline, fair value is less sensitive to noise. A common hazard model:
   ```
   time_hazard = k · (t / T) where t = time since open, T = total duration
   ```
   But the sign matters: markets don't necessarily drift to 50% over time — they drift toward the expected resolution.

2. **Related market signal** — `related_move` needs to be signed and normalized. How do you aggregate multiple related markets? The MVP should start with a single "most correlated" related market or ignore this term.

3. **β values are not specified.** Start with `β₁ = β₂ = β₃ = 0.0` in MVP (turn off background drift until signal is validated). The news jump is the core alpha.

### 0.6 The Market Blending — Evaluation

```
X_new = (1 - w)·X_model + w·X_mkt
```

This is a weighted average between the model's belief and what the market implies.

**What it gets right:** This is essentially a Kalman filter measurement update. When the market is a better estimator (deep book, tight spread), trust it more. When the model has strong conviction, trust the model.

**Gap:** The weight `w` formula is not specified. A principled choice:

```
w = σ_model² / (σ_model² + σ_mkt²)
```

Where `σ_mkt²` is estimated from the bid-ask spread (wider spread → more uncertainty about the "true" price). This is exactly the Kalman gain. In MVP, use:

```
w = min(0.5, book_depth_score · (1 - news_surprise / 5))
```

i.e., give the market more weight when it's deep and when there's no fresh surprise that hasn't been priced in yet.

### 0.7 Architectural Gaps in the Initial Plan

| Gap | Impact | Fix |
|-----|--------|-----|
| `portfolio_state` module has no spec | High — paper trading can't work without it | Added in Section 5.14 below |
| No async architecture | High — synchronous news polling won't scale | Use `asyncio` + `aiohttp` |
| No persistence/storage layer | High — state is lost on restart | SQLite for MVP |
| Polymarket API specifics not named | Medium | Use `py-clob-client` |
| No news source specified | Medium | Use RSS + NewsAPI.org for MVP |
| `uncertainty_std` update rules missing | Medium | Added in Section 3.6 below |
| `α` and `β` not calibrated | Medium | Default values added |
| `time_hazard` definition missing | Low | Added in Section 3.5 |
| No `config.py` dataclass | Low | Added |
| No test strategy | Low | Unit tests for each model |

---

## Part 1: Objective (unchanged)

Build a trading bot for binary prediction markets whose fair value is driven by news, official announcements, rumors, and related-market repricing.

The bot:
- Maintains a live estimate of each market's true YES probability
- Updates that estimate with background information and discrete news shocks
- Compares fair value to executable market prices
- Trades only when expected edge exceeds fees, slippage, and model uncertainty
- Logs every decision in a replayable, auditable way

**Primary target venue: Polymarket** (most liquid binary prediction market, CLOB-based, API available).

---

## Part 2: Core Modeling — Clarified

### 2.1 State Representation

Each market `m` has a latent belief state at time `t`:

```
X_t^(m) = log(p_t^(m) / (1 - p_t^(m)))   ← log-odds ("logit")
σ_t^(m) = uncertainty_std                  ← one-sigma band in log-odds space
```

The corresponding probability:
```
p_t^(m) = sigmoid(X_t^(m)) = 1 / (1 + exp(-X_t^(m)))
```

The 68% confidence interval for fair probability is approximately:
```
[sigmoid(X - σ), sigmoid(X + σ)]
```

(Approximation breaks down near 0 or 1, but fine for the interior.)

### 2.2 Background Update (continuous diffusion)

Every `dt` seconds:
```
X_{t+dt} = X_t + slow_update
σ_{t+dt} = min(σ_t · (1 + δ_uncertainty · dt), MAX_UNCERTAINTY_STD)
```

Where:
```
slow_update = β₁·imbalance + β₂·related_move_normalized + β₃·time_hazard
```

MVP defaults: `β₁ = β₂ = β₃ = 0.0` (disabled until calibrated).
Uncertainty widens slowly when no news arrives: `δ_uncertainty = 0.001` per second.

### 2.3 News Jump Update (discrete jump)

On news item `n` affecting market `m`:

**Jump magnitude:**
```
ΔX = α · R · C · D · log(1 + S) · (0.5 + 0.5·P)
```

**Default α = 0.5** for MVP. Tune in backtest.

**Uncertainty update after jump:**
```
# High-credibility, high-relevance news reduces uncertainty
σ_new = σ_old · max(0.5, 1 - R·C·min(1, surprise/3))
```

Rationale: A perfectly credible, perfectly relevant, highly surprising update almost halves your uncertainty (you've learned something concrete). A low-credibility rumor barely touches uncertainty.

**Post-jump market blend:**
```
X_mkt = logit((yes_bid + yes_ask) / 2)
w = liquidity_score · max(0, 1 - abs(ΔX) / 2)  # market less trusted after large surprise
X_blended = (1 - w)·X_post_jump + w·X_mkt
```

### 2.4 Edge Computation and Trade Threshold

```
buy_yes_edge = fair_yes - yes_ask - fee_rate - slippage_buffer - k·σ
buy_no_edge  = fair_no  - no_ask  - fee_rate - slippage_buffer - k·σ
```

Where `k = 1.0` (one sigma uncertainty penalty, configurable).

Trade only if edge > 0 after all costs.

**On Polymarket:**
- `fee_rate = 0.02` (2% taker fee on fill value)
- `yes_bid + no_ask = 1.0` and `yes_ask + no_bid = 1.0` by construction (binary market identity)
- `fair_no = 1 - fair_yes` exactly

### 2.5 Time Hazard Definition

```
time_hazard = k_hazard · (1 - time_remaining / total_duration)
```

This represents increasing "resolution pressure" as the deadline approaches. For markets far from resolution, `time_hazard ≈ 0`. MVP: disable this term (`β₃ = 0`).

---

## Part 3: System Architecture

### 3.1 Module List (revised)

| # | Module | Notes vs. initial plan |
|---|--------|------------------------|
| 1 | `market_registry` | Unchanged |
| 2 | `market_data_service` | Polymarket CLOB client |
| 3 | `news_ingestion_service` | RSS + NewsAPI.org for MVP |
| 4 | `news_deduper` | Unchanged |
| 5 | `entity_linker` | Unchanged |
| 6 | `relevance_model` | Unchanged |
| 7 | `direction_model` | Unchanged |
| 8 | `source_ranker` | Unchanged |
| 9 | `surprise_model` | Unchanged |
| 10 | `belief_updater` | **Extended with σ update rules** |
| 11 | `pricing_engine` | Polymarket fee specifics |
| 12 | `risk_engine` | Unchanged |
| 13 | `execution_engine` | Paper-mode and live-mode |
| 14 | `portfolio_state` | **New full spec** |
| 15 | `decision_logger` | SQLite backend |
| 16 | `backtester` | **Historical data strategy added** |
| 17 | `replay_runner` | Unchanged |
| 18 | `config` | **New: centralized Config dataclass** |

### 3.2 Project Layout (revised)

```
prediction_news_bot/
├── config/
│   ├── markets.yaml          # market definitions
│   ├── sources.yaml          # news source config
│   └── strategy.yaml         # model parameters
├── data/
│   ├── raw/                  # raw news + order book snapshots
│   ├── processed/            # feature-computed records
│   └── backtests/            # backtest results
├── src/
│   ├── config.py             # Config dataclass (NEW)
│   ├── main.py               # entry point (live mode)
│   ├── models/
│   │   ├── market_definition.py    # MarketDefinition, OrderBookSnapshot, etc.
│   │   ├── news_item.py            # NewsItem, NewsImpactFeatures
│   │   └── belief_state.py        # LatentBeliefState, TradeDecision
│   ├── registry/
│   │   └── market_registry.py
│   ├── market_data/
│   │   └── market_data_service.py  # Polymarket CLOB wrapper
│   ├── news/
│   │   ├── ingestion.py            # RSS + NewsAPI
│   │   ├── deduper.py
│   │   └── entity_linker.py
│   ├── signal/                     # renamed from "models/" in initial plan
│   │   ├── relevance_model.py
│   │   ├── direction_model.py
│   │   ├── source_ranker.py
│   │   ├── surprise_model.py
│   │   └── belief_updater.py
│   ├── pricing/
│   │   └── pricing_engine.py
│   ├── risk/
│   │   └── risk_engine.py
│   ├── execution/
│   │   ├── execution_engine.py     # base class
│   │   ├── paper_execution.py      # paper trading (Phase 2)
│   │   └── live_execution.py       # Polymarket CLOB (Phase 3)
│   ├── state/
│   │   └── portfolio_state.py      # FULL SPEC — see Section 5.14
│   ├── logging/
│   │   └── decision_logger.py      # SQLite backend
│   └── backtest/
│       ├── data_loader.py          # historical data loader (NEW)
│       ├── replay_runner.py
│       └── backtester.py
├── tests/
│   ├── test_models.py              # data model tests
│   ├── test_relevance.py
│   ├── test_direction.py
│   ├── test_belief_updater.py
│   ├── test_pricing.py
│   ├── test_risk.py
│   └── test_portfolio_state.py     # NEW
├── scripts/
│   ├── run_signal_only.py          # Phase 1 CLI
│   └── run_paper_trading.py        # Phase 2 CLI
├── requirements.txt
└── README.md
```

---

## Part 4: Data Models (refined)

All data models are in `src/models/`.

### 4.1 MarketDefinition (unchanged from initial plan)

```python
@dataclass
class MarketDefinition:
    market_id: str
    venue: str                           # "polymarket"
    title: str
    description: str
    resolution_rule: str
    event_type: str                      # "election", "regulatory", "sports", etc.
    entities: List[str]                  # canonical entity names
    aliases: List[str]                   # alternative names for entity linking
    keywords: List[str]                  # for keyword matching
    deadline_ts: float                   # unix timestamp
    catalyst_tags: List[str]             # "earnings", "election_day", "fed_meeting"
    related_markets: List[str]           # other market_ids
    related_external_series: List[str]   # e.g. "FRED:DGS10"
    timezone: str = "UTC"
    active: bool = True
    resolved: bool = False
    resolution_value: Optional[float] = None  # 1.0 or 0.0 when resolved
```

### 4.2 OrderBookSnapshot

```python
@dataclass
class OrderBookSnapshot:
    ts: float
    market_id: str
    yes_bid: float        # best bid for YES
    yes_ask: float        # best ask for YES
    no_bid: float         # = 1 - yes_ask (binary identity, verify)
    no_ask: float         # = 1 - yes_bid (binary identity, verify)
    yes_bid_size: float
    yes_ask_size: float
    no_bid_size: float
    no_ask_size: float
    is_stale: bool = False
```

**Note on binary market identity:**
In a properly functioning binary market: `yes_bid + no_ask = 1.0` and `yes_ask + no_bid = 1.0`.
Verify this on every snapshot. If violated by more than 0.005, treat as stale/erroneous.

### 4.3 MarketMicrostructure (unchanged)

```python
@dataclass
class MarketMicrostructure:
    spread_yes: float           # yes_ask - yes_bid
    mid_yes: float              # (yes_bid + yes_ask) / 2
    imbalance: float            # (yes_bid_size - yes_ask_size) / total_size
    recent_return: float        # mid change over last N seconds
    realized_vol: float         # rolling std of mid returns
    liquidity_score: float      # 0-1, based on depth and spread
    last_trade_price: Optional[float] = None
```

### 4.4 NewsItem (unchanged from initial plan)

```python
@dataclass
class NewsItem:
    news_id: str
    ts: float
    source: str
    author: Optional[str]
    title: str
    body: str
    url: Optional[str]
    source_type: str          # "official", "wire", "major_media", "social", "blog"
    raw_entities: List[str] = field(default_factory=list)
    metadata: dict = field(default_factory=dict)
```

### 4.5 NewsImpactFeatures (unchanged)

```python
@dataclass
class NewsImpactFeatures:
    market_id: str
    news_id: str
    relevance: float          # [0, 1]
    credibility: float        # [0, 1]
    direction: float          # [-1, 1]
    surprise: float           # >= 0
    persistence: float        # [0, 1]
    catalyst_match: float     # [0, 1]
    related_market_confirmation: float  # [0, 1]
    explanation: List[str] = field(default_factory=list)
```

### 4.6 LatentBeliefState (extended)

```python
@dataclass
class LatentBeliefState:
    market_id: str
    ts: float
    logodds: float              # X_t in log-odds space
    fair_yes: float             # sigmoid(logodds)
    uncertainty_std: float      # one-sigma in log-odds space
    regime: str                 # "normal", "high_uncertainty", "post_jump", "near_deadline"
    last_model_update_ts: float
    last_jump_ts: Optional[float] = None      # NEW: when did the last news jump occur
    last_jump_magnitude: float = 0.0          # NEW: for decay / staleness logic
    driver_tags: List[str] = field(default_factory=list)
```

### 4.7 TradeDecision (unchanged)

```python
@dataclass
class TradeDecision:
    ts: float
    market_id: str
    action: str              # "buy_yes", "buy_no", "hold"
    side: Optional[str]      # "yes" or "no"
    price: Optional[float]
    size: float
    expected_edge: float
    confidence: float
    reasons: List[str]
    risk_flags: List[str]
```

### 4.8 Position and PnL Models (NEW — needed for Phase 2)

```python
@dataclass
class Position:
    market_id: str
    side: str                # "yes" or "no"
    size: float              # number of contracts
    avg_entry_price: float
    current_fair_value: float
    unrealized_pnl: float
    ts_entered: float

@dataclass
class Fill:
    fill_id: str
    ts: float
    market_id: str
    side: str
    price: float
    size: float
    fee: float
    order_id: str
    is_paper: bool = True
```

---

## Part 5: Module Specs (all modules)

### 5.1 `config.py` (NEW)

Centralized configuration. All parameters in one place.

```python
@dataclass
class Config:
    # Signal parameters
    ALPHA: float = 0.5                    # jump scaling
    BETA_IMBALANCE: float = 0.0          # background drift coefficients
    BETA_RELATED: float = 0.0
    BETA_HAZARD: float = 0.0
    DELTA_UNCERTAINTY: float = 0.001     # uncertainty growth per second when idle

    # Decision thresholds
    MIN_RELEVANCE: float = 0.55
    MIN_CREDIBILITY: float = 0.65
    MIN_EDGE: float = 0.04               # 4 cents minimum edge
    MAX_UNCERTAINTY_STD: float = 0.20    # in log-odds space (~5 prob points at center)
    UNCERTAINTY_PENALTY_K: float = 1.0   # k in edge > fees + k*sigma

    # Execution
    FEE_RATE: float = 0.02               # Polymarket taker fee
    SLIPPAGE_BUFFER: float = 0.01
    MAX_TRADE_NOTIONAL: float = 100.0    # USD per trade
    MAX_MARKET_EXPOSURE: float = 300.0   # USD per market

    # Risk
    NEWS_STALE_SECONDS: float = 180.0
    BOOK_STALE_SECONDS: float = 30.0
    MIN_BOOK_DEPTH: float = 5.0          # min USD on best bid/ask to consider trading

    # Background refresh interval
    REFRESH_INTERVAL_SECONDS: float = 5.0

    # Initial uncertainty for new markets
    INITIAL_UNCERTAINTY_STD: float = 0.30

    # Paper trading
    PAPER_STARTING_CASH: float = 10000.0
```

### 5.2–5.13: Core Modules

These are specified in the initial plan (`initialplan.md` Sections 7.1–7.13) and are adopted as-is. Key points carried forward:

- **market_registry**: JSON/YAML backed, entity+keyword lookup, candidate market finder
- **market_data_service**: Polymarket CLOB via `py-clob-client`, normalized snapshots, microstructure computation
- **news_ingestion_service**: RSS feeds + NewsAPI.org; push into async queue; standardize timestamps
- **news_deduper**: URL exact dedup → embedding near-dedup → entity+topic cluster dedup
- **entity_linker**: Rule-based alias table first; optional NER assist for structured output only
- **relevance_model**: Weighted rule-based score; entity overlap + keyword + event type + deadline proximity
- **source_ranker**: Credibility table (official 0.95–1.0, wire 0.85–0.95, media 0.70–0.85, social 0.55–0.80, rumor 0.10–0.40)
- **direction_model**: Rule-based per event type; optional LLM for structured label extraction only
- **surprise_model**: Heuristic (unscheduled + no prior move → high; scheduled + consensus → low)
- **belief_updater**: Implements Section 2.2–2.4 above with σ update rules
- **pricing_engine**: `fair_yes = sigmoid(logodds)`; edges with Polymarket 2% fee
- **risk_engine**: Validates size, exposure, credibility/relevance gates, depth check, stale feed check

### 5.14 `portfolio_state` (NEW FULL SPEC)

This module was listed but never specified in the initial plan. It is critical for Phase 2 (paper trading).

**Responsibilities:**
- Track cash balance
- Track open positions per market
- Track fill history
- Compute mark-to-market PnL
- Store and retrieve latent belief states per market
- Support both paper and live modes

```python
class PortfolioState:
    def __init__(self, config: Config, db: Database):
        self.config = config
        self.db = db

    # Cash and positions
    def get_cash(self) -> float: ...
    def get_position(self, market_id: str) -> Optional[Position]: ...
    def get_all_positions(self) -> List[Position]: ...
    def apply_fill(self, fill: Fill) -> None: ...

    # PnL
    def mark_to_market(self, market_id: str, fair_yes: float) -> float: ...
    def total_unrealized_pnl(self) -> float: ...
    def total_realized_pnl(self) -> float: ...

    # Belief state
    def get_belief_state(self, market_id: str) -> Optional[LatentBeliefState]: ...
    def save_belief_state(self, state: LatentBeliefState) -> None: ...

    # Exposure
    def market_exposure(self, market_id: str) -> float: ...
    def total_exposure(self) -> float: ...
```

**Storage:** SQLite, tables: `positions`, `fills`, `belief_states`, `cash_ledger`.

### 5.15 `execution_engine` — Paper Mode (Phase 2)

```python
class PaperExecutionEngine:
    """Simulates fills at the ask/bid price from the latest snapshot."""

    def submit_marketable_order(
        self, market_id: str, side: str, price: float, size: float
    ) -> Fill:
        # In paper mode: fill immediately at price (the ask for buys)
        # Deduct fee from cash
        fill = Fill(
            fill_id=uuid4().hex,
            ts=time.time(),
            market_id=market_id,
            side=side,
            price=price,
            size=size,
            fee=price * size * config.FEE_RATE,
            order_id=uuid4().hex,
            is_paper=True,
        )
        portfolio_state.apply_fill(fill)
        return fill
```

### 5.16 `decision_logger` — Storage Schema (refined)

SQLite tables:

```sql
CREATE TABLE news_raw (
    news_id TEXT PRIMARY KEY,
    ts REAL,
    source TEXT,
    source_type TEXT,
    title TEXT,
    body TEXT,
    url TEXT,
    metadata JSON
);

CREATE TABLE market_snapshots (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    ts REAL,
    market_id TEXT,
    yes_bid REAL,
    yes_ask REAL,
    yes_bid_size REAL,
    yes_ask_size REAL
);

CREATE TABLE belief_state_history (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    market_id TEXT,
    ts REAL,
    logodds REAL,
    fair_yes REAL,
    uncertainty_std REAL,
    regime TEXT,
    last_jump_ts REAL,
    trigger_news_id TEXT
);

CREATE TABLE trade_decisions (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    ts REAL,
    market_id TEXT,
    news_id TEXT,
    action TEXT,
    side TEXT,
    price REAL,
    size REAL,
    expected_edge REAL,
    confidence REAL,
    reasons JSON,
    risk_flags JSON,
    fair_yes_before REAL,
    fair_yes_after REAL,
    logodds_before REAL,
    logodds_after REAL,
    uncertainty_before REAL,
    uncertainty_after REAL,
    relevance REAL,
    credibility REAL,
    direction REAL,
    surprise REAL,
    persistence REAL
);

CREATE TABLE fills (
    fill_id TEXT PRIMARY KEY,
    ts REAL,
    market_id TEXT,
    side TEXT,
    price REAL,
    size REAL,
    fee REAL,
    order_id TEXT,
    is_paper INTEGER
);

CREATE TABLE risk_events (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    ts REAL,
    market_id TEXT,
    news_id TEXT,
    reason TEXT,
    details JSON
);
```

---

## Part 6: Event Loop (async)

The main event loop must be **async** to handle simultaneous news polling and book refresh without blocking.

```python
import asyncio

async def news_loop(services):
    """Polls news sources and processes items."""
    while True:
        items = await services.news_ingestion.poll_async()
        for item in items:
            asyncio.create_task(process_news_item(item, services))
        await asyncio.sleep(services.config.NEWS_POLL_INTERVAL_SECONDS)

async def book_refresh_loop(services):
    """Refreshes order books and applies background drift."""
    while True:
        for market_id in services.market_registry.active_market_ids():
            book = await services.market_data.fetch_orderbook_async(market_id)
            micro = services.market_data.compute_microstructure(book)
            state = services.portfolio_state.get_belief_state(market_id)
            if state:
                dt = time.time() - state.last_model_update_ts
                state = services.belief_updater.apply_background_update(state, micro, {}, dt)
                services.portfolio_state.save_belief_state(state)
        await asyncio.sleep(services.config.REFRESH_INTERVAL_SECONDS)

async def main():
    services = build_services()
    await asyncio.gather(
        news_loop(services),
        book_refresh_loop(services),
    )
```

---

## Part 7: Polymarket Integration Notes

### 7.1 API Access

**Library:** `py-clob-client` (official Polymarket Python client)

```bash
pip install py-clob-client
```

**Endpoints used:**
- `GET /markets/{condition_id}` — market metadata
- `GET /book?token_id=...` — order book (best bid/ask + full depth)
- `GET /trades?market=...` — recent fills
- No authentication required for read-only market data

**Rate limits:** ~100 req/min on public endpoints (no key). With API key: higher limits.

### 7.2 Binary Market Price Identity

On Polymarket, each market has two tokens: YES and NO.
- YES price + NO price = $1.00 **at all times** (by construction)
- Best YES bid + Best NO ask = $1.00 (approximately — may differ by a tick)
- Best YES ask + Best NO bid = $1.00 (approximately)

Always verify: if `yes_mid + no_mid > 1.01` or `< 0.99`, the book is crossed or stale.

### 7.3 Fees

Polymarket charges **2% taker fee** on the notional value of the fill.

```python
fill_cost = price * size  # notional
fee = fill_cost * 0.02
total_outlay = fill_cost + fee
```

For MVP, use `FEE_RATE = 0.02` in Config.

### 7.4 Historical Data for Backtesting

Polymarket does not expose a free historical order book API. Options for historical data:

1. **Start collecting now** — run `market_data_service` in logging-only mode before paper trading. After a week, backtest on recorded data.
2. **Polymarket historical prices API** — `api.polymarket.com/prices-history` — gives hourly or finer price history (mid only, no full book).
3. **Third-party datasets** — Kaggle has some Polymarket snapshots; academic datasets exist.

**MVP strategy:** Use option 1. Run the signal engine in "dry run" mode first to collect data, then backtest on it.

### 7.5 News Sources for MVP

| Source | Type | Free? | Notes |
|--------|------|-------|-------|
| RSS feeds (Reuters, AP, BBC) | Wire/media | Yes | Good coverage, slight delay |
| NewsAPI.org | Aggregator | Freemium (100 req/day free) | Good for testing |
| GDELT Project | Event database | Yes | Historical only |
| Google News RSS | Aggregator | Yes | Topic-based search |
| Twitter/X API | Social | No ($100/mo) | Skip for MVP |
| Polymarket Discord/Telegram | Community | Yes (manual) | Skip for MVP |

**MVP: RSS (Reuters + AP + Google News topic feeds) + NewsAPI.org.**

---

## Part 8: Implementation Phases

### Phase 1: Signal Engine (no trading) ✅ COMPLETE

**Goal:** A working offline pipeline that reads news, updates beliefs, computes fair values, and logs candidate trades — without touching any money or live market.

**Deliverables:**
- [x] `src/config.py` — Config dataclass (loads from YAML + env vars; handles both `NEWSAPI_KEY` and `NEWSAPI_API_KEY`)
- [x] `src/models/` — all data models (`belief_state.py`, `market_definition.py`, `news_item.py`)
- [x] `src/registry/market_registry.py` — YAML-backed registry with 5 sample markets
- [x] `config/markets.yaml` — 5 sample Polymarket markets pre-configured
- [x] `src/signal/belief_updater.py` — jump + background + blend logic with σ update rules
- [x] `src/signal/relevance_model.py` — rule-based scorer (entity 35%, keyword 25%, event-type 15%, catalyst 15%, deadline 10%)
- [x] `src/signal/source_ranker.py` — credibility table with regex domain matching (federalreserve.gov→0.99, reuters.com→0.93, etc.)
- [x] `src/signal/direction_model.py` — rule-based polarity templates per event type (macro, regulatory, election, geopolitical, crypto)
- [x] `src/signal/surprise_model.py` — heuristic scorer (unscheduled=2.0 base, staleness penalty, priced-in reduction)
- [x] `src/news/deduper.py` — 3-layer dedup: exact ID → exact URL → Jaccard title similarity (threshold 0.55)
- [x] `src/news/entity_linker.py` — alias table matching against market entities
- [x] `src/news/ingestion.py` — RSS (9 feeds) + NewsAPI combined poll loop
- [x] `src/logging/decision_logger.py` — SQLite logger with full audit trail schema
- [x] `src/pricing/pricing_engine.py` — edge computation with fee + slippage + uncertainty cost
- [x] `src/backtest/replay_runner.py` — offline replay with confidence formula `0.35·R + 0.30·C + 0.20·min(S/2,1) + 0.15·P`
- [x] `scripts/run_signal_only.py` — CLI with `--once` flag, prints structured JSON per event
- [x] Unit tests for all signal modules (49/49 passing)

**Success criterion:** ✅ `python scripts/run_signal_only.py --once` prints structured JSON output with fair values and edge estimates.

**Implementation notes:**
- `α = 0.5` confirmed as default; all `β = 0` (background drift disabled as planned)
- Uncertainty shrink factor: `max(0.5, 1.0 - abs_jump / 1.5)` — applied on each news jump
- Market blend weight capped at `min(0.5, liquidity_score * (1 - recent_jump_mag / 2))` to avoid over-trusting market post-surprise
- Virtual environment: `prediction_news_bot/.venv/` with all packages installed

### Phase 2: Paper Trading ✅ COMPLETE

**Goal:** Connect to live Polymarket data, simulate trades with a virtual portfolio, track PnL, run the background refresh loop.

**Deliverables:**
- [x] `src/market_data/market_data_service.py` — Polymarket CLOB integration (`py-clob-client` primary, HTTP fallback)
- [x] `src/state/portfolio_state.py` — SQLite-backed portfolio (cash, positions with weighted-avg entry, fills, belief states)
- [x] `src/execution/paper_execution.py` — fill simulator (fills at ask price, deducts 2% fee)
- [x] `src/risk/risk_engine.py` — 8 validation checks: global halt, credibility gate, relevance gate, stale book, book age, depth, notional cap (in-place resize), exposure cap
- [x] `scripts/run_paper_trading.py` — CLI with `--status` (portfolio summary) and `--backtest` flags
- [x] `src/backtest/backtester.py` — metrics: PnL, hit rate, avg edge, per-source/event-type breakdown, false positive rate
- [x] `src/backtest/data_loader.py` — load recorded snapshots from SQLite for replay
- [x] Backtest metrics: PnL, hit rate, avg edge, per-source performance, ablation suite

**Success criterion:** ✅ `python scripts/run_paper_trading.py` runs against live Polymarket data. `--status` prints portfolio summary. `--backtest` replays on recorded data.

**Implementation notes:**
- Starting cash: $10,000 virtual USDC
- Position tracking: weighted-average entry price, unrealized PnL via `mark_to_market()`
- Backtest requires data collection first (run paper trading for several days, then replay on recorded snapshots)
- `py-clob-client` version 0.34.6 installed (newer than plan's 0.18.0 — API compatible)

### Phase 3: Live Execution ✅ COMPLETE

**Goal:** Submit real signed orders to Polymarket CLOB on Polygon.

**Deliverables:**
- [x] `src/execution/live_execution.py` — `LiveExecutionEngine` with L1 private-key auth via `py-clob-client`
- [x] `scripts/run_live_trading.py` — CLI with `--dry-run` (default) and `--confirm-live` modes
- [x] `src/config.py` — `POLYGON_PRIVATE_KEY`, `MIN_MATIC_BALANCE`, `ORDER_FILL_TIMEOUT_SECONDS`
- [x] `src/main.py` — wired to use `LiveExecutionEngine` when `PAPER_MODE=False`
- [x] 13 new tests for live execution dry-run behavior (62/62 total)

**Implementation notes:**
- `dry_run=True` by default — must explicitly pass `dry_run=False` to submit real orders
- Preflight checks before each live order: token IDs, USDC balance, MATIC (gas) balance
- Order flow: submit → poll up to `ORDER_FILL_TIMEOUT_SECONDS` (5s) → cancel if unfilled
- MATIC balance checked via direct JSON-RPC call to `polygon-rpc.com` (no web3.py required)
- 3 consecutive API errors → `RuntimeError` propagated to main loop → triggers `risk_engine` halt
- `run_live_trading.py --confirm-live` requires typing "I UNDERSTAND" after showing balance snapshot

**To go live:**
1. Fill `token_id_yes`/`token_id_no` in `config/markets.yaml`
2. Set `POLYGON_PRIVATE_KEY` in `.env`
3. Run `python scripts/run_live_trading.py --dry-run` first
4. Run `python scripts/run_live_trading.py --confirm-live` when ready

---

## Part 9: Backtest Design

### 9.1 Replay Loop

```python
def run_backtest(news_items: List[NewsItem], book_snapshots: Dict[str, List[OrderBookSnapshot]]):
    portfolio = reset_portfolio()
    for item in sorted(news_items, key=lambda x: x.ts):
        # Get closest book snapshot before news timestamp
        books = {mid: get_snapshot_at(book_snapshots[mid], item.ts - 0.01)
                 for mid in market_registry.active_market_ids()}
        process_news_item(item, books, portfolio, mode="backtest")

    # Compute metrics
    return compute_backtest_metrics(portfolio)
```

### 9.2 Outcome Labeling

For each trade decision, record the market's mid price at:
- t+1min, t+5min, t+15min, t+60min after the decision

Compare to entry price. A "hit" is when the market moved in the predicted direction before mean-reverting.

### 9.3 Metrics

- **PnL** — total and per-market, paper-trade simulation
- **Hit rate** — fraction of directional bets that moved right
- **Average edge at entry** — `avg(expected_edge)` for all trades taken
- **Realized slippage** — difference between expected price and actual fill price
- **Edge decay curve** — how quickly the edge after a news event disappears (justifies latency investment)
- **Performance by source type** — which source types generate real edge
- **Performance by event type** — elections vs. regulatory vs. sports
- **Performance by credibility bucket** — 0.65–0.75, 0.75–0.90, 0.90+
- **Performance by surprise bucket** — low/med/high surprise
- **False positive rate** — how often the market already moved before our signal fired
- **Mean reversion rate** — what fraction of edge is real vs. transient

### 9.4 Ablation Plan

Test with individual components disabled:
1. Baseline (all components active)
2. No surprise model (`S = 1.0` always)
3. No source weighting (`C = 1.0` always)
4. No market blending (`w = 0`)
5. No uncertainty filter (`k = 0`)
6. No direction model (`D = 1.0` for all news)

---

## Part 10: Default Parameters (calibrated)

```python
# Signal
ALPHA = 0.5                      # jump scale — start conservative
BETA_IMBALANCE = 0.0             # disabled in MVP
BETA_RELATED = 0.0               # disabled in MVP
BETA_HAZARD = 0.0                # disabled in MVP
DELTA_UNCERTAINTY = 0.001        # per second uncertainty growth
INITIAL_UNCERTAINTY_STD = 0.30   # ~±7.5 prob points at center

# Thresholds
MIN_RELEVANCE = 0.55
MIN_CREDIBILITY = 0.65
MIN_EDGE = 0.04
MAX_UNCERTAINTY_STD = 0.30
UNCERTAINTY_PENALTY_K = 1.0

# Polymarket-specific
FEE_RATE = 0.02
SLIPPAGE_BUFFER = 0.01

# Paper trading
MAX_TRADE_NOTIONAL = 100.0       # $100 per trade
MAX_MARKET_EXPOSURE = 300.0      # $300 per market
PAPER_STARTING_CASH = 10000.0   # $10k virtual

# Operational
NEWS_STALE_SECONDS = 180.0
BOOK_STALE_SECONDS = 30.0
MIN_BOOK_DEPTH = 5.0
REFRESH_INTERVAL_SECONDS = 5.0
NEWS_POLL_INTERVAL_SECONDS = 10.0
```

---

## Part 11: Failure Modes and Mitigations

| Failure Mode | Detection | Mitigation |
|---|---|---|
| Duplicate headlines causing repeated jumps | `news_deduper` URL + embedding check | Idempotent news IDs; log and skip |
| Contradictory headlines | Direction score near 0 for conflicting signals | Suppress trade if `abs(direction) < 0.3` |
| Stale market data | Timestamp check on snapshot | Set `is_stale=True`; don't trade if stale |
| Stale news feed | Last poll timestamp check | Alert + halt if feed silent > 10 min |
| Market already repriced before ingest | Compare jump to market move since news_ts | Reduce `surprise` if market already moved |
| Entity-linking false positives | Low relevance score | Hard relevance threshold before any scoring |
| Thin books with fake edge | `MIN_BOOK_DEPTH` check | Risk engine rejects if depth < threshold |
| Venue downtime | HTTP error handling | Retry with exponential backoff; halt if 3 consecutive failures |
| Bad timestamps | Sanity check: `abs(news_ts - now) < 300s` | Reject news older than 5 minutes |
| Ambiguous resolution rules | Low catalyst_match score | Conservative direction scoring |

---

## Part 12: What "Good" Looks Like

Before paper trading, each decision should produce structured output like:

```json
{
  "market_id": "will-fed-raise-rates-2026-05",
  "fair_yes": 0.71,
  "market_yes_ask": 0.62,
  "buy_yes_edge": 0.07,
  "edge_after_fees_and_uncertainty": 0.04,
  "confidence": 0.81,
  "uncertainty_std": 0.18,
  "reasons": [
    "Official Fed statement linked to tracked entity",
    "Headline directly triggers resolution condition keyword 'rate hike'",
    "Related rates futures market repriced +3bp simultaneously"
  ],
  "source": "reuters.com",
  "credibility": 0.91,
  "relevance": 0.88,
  "direction": 0.85,
  "surprise": 1.4,
  "persistence": 0.90,
  "jump_logodds": 0.38,
  "risk_flags": [],
  "action": "buy_yes",
  "size": 75.0,
  "paper_cash_remaining": 9250.0
}
```

If the system cannot explain the trade in these structured terms, it should not take it.

---

## Part 13: Open Questions / Decisions Deferred

1. **News embedding for deduplication**: Use `sentence-transformers` (free, local) or OpenAI embeddings API? → Use `sentence-transformers` for MVP to avoid API dependency.

2. **LLM usage for direction/relevance**: The plan flags this as optional. → In Phase 1 MVP, avoid LLM APIs entirely. Rule-based only. This makes the system deterministic and fast.

3. **Related market signal**: Which markets are "related"? → Curate manually in `markets.yaml` for MVP.

4. **Polymarket historical data gap**: No free historical book data. → Collect live snapshots for 1–2 weeks before running the first real backtest.

5. **Multi-market correlation tracking**: The initial plan mentions "correlated exposure bucket" in risk. → Defer to Phase 2. For Phase 1, each market is independent.

---

*End of plan. Proceed to implementation starting with Phase 1.*
