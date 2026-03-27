# News-Driven Prediction Markets Bot

## Strategy write-up for implementation

## 1. Objective

Build a trading bot for binary prediction markets whose fair value is driven by news, official announcements, rumors, and related-market repricing.

The bot should:

* maintain a live estimate of each market’s true YES probability
* update that estimate with both slow background information and discrete news shocks
* compare fair value to executable market prices
* trade only when expected edge exceeds fees, slippage, and model uncertainty
* log every decision in a replayable, auditable way

This is not a pure “sentiment bot.” It is a **belief-updating system** over market probabilities.

---

## 2. Core modeling idea

For each binary market (m), define latent fair probability (p_t^{(m)}).

Represent it in log-odds:

[
X_t^{(m)} = \log\frac{p_t^{(m)}}{1-p_t^{(m)}}
]

Map back to probability with:

[
p_t^{(m)} = \frac{1}{1+e^{-X_t^{(m)}}}
]

The state update has two parts:

### Background update

Captures slow drift from order flow, related markets, and time decay.

[
X_{t+\Delta t} = X_t + \text{slow_update}
]

### News jump update

Each relevant news item causes a discrete signed jump:

[
X \leftarrow X + \Delta X_{\text{news}}
]

The bot’s job is to estimate these jumps better and faster than the market.

---

## 3. Non-goals for MVP

Do not build these first:

* fully automated LLM-only trading decisions
* advanced RL execution
* high-frequency market making across many venues
* full Hawkes-process calibration
* broad unsupervised discovery of market relationships

Start with a conservative, interpretable system.

---

## 4. System architecture

Implement these modules:

1. `market_registry`
2. `market_data_service`
3. `news_ingestion_service`
4. `news_deduper`
5. `entity_linker`
6. `relevance_model`
7. `direction_model`
8. `source_ranker`
9. `surprise_model`
10. `belief_updater`
11. `pricing_engine`
12. `risk_engine`
13. `execution_engine`
14. `portfolio_state`
15. `decision_logger`
16. `backtester`
17. `replay_runner`

---

## 5. Market universe and ontology

Each market needs structured metadata.

### Market schema

```python
from dataclasses import dataclass, field
from typing import List, Optional

@dataclass
class MarketDefinition:
    market_id: str
    venue: str
    title: str
    description: str
    resolution_rule: str
    event_type: str
    entities: List[str]
    aliases: List[str]
    keywords: List[str]
    deadline_ts: str
    catalyst_tags: List[str]
    related_markets: List[str]
    related_external_series: List[str]
    timezone: str = "UTC"
```

### Notes

Each market should include:

* what the contract resolves on
* who/what entities matter
* what scheduled catalysts matter
* what linked markets or external proxies matter

This ontology is critical. Do not skip it.

---

## 6. Data models

## 6.1 Order book and market state

```python
@dataclass
class OrderBookSnapshot:
    ts: float
    yes_bid: float
    yes_ask: float
    no_bid: float
    no_ask: float
    yes_bid_size: float
    yes_ask_size: float
    no_bid_size: float
    no_ask_size: float

@dataclass
class MarketMicrostructure:
    spread_yes: float
    spread_no: float
    mid_yes: float
    mid_no: float
    imbalance: float
    recent_return: float
    realized_vol: float
    last_trade_price: Optional[float] = None
```

## 6.2 News item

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
    source_type: str          # official, wire, major_media, social, blog, etc.
    raw_entities: List[str] = field(default_factory=list)
    metadata: dict = field(default_factory=dict)
```

## 6.3 Processed news features

```python
@dataclass
class NewsImpactFeatures:
    market_id: str
    news_id: str
    relevance: float          # [0,1]
    credibility: float        # [0,1]
    direction: float          # [-1,1]
    surprise: float           # >= 0
    persistence: float        # [0,1]
    catalyst_match: float     # [0,1]
    related_market_confirmation: float  # [0,1]
    explanation: List[str] = field(default_factory=list)
```

## 6.4 Latent state

```python
@dataclass
class LatentBeliefState:
    market_id: str
    ts: float
    logodds: float
    fair_yes: float
    uncertainty_std: float
    regime: str
    last_model_update_ts: float
    driver_tags: List[str] = field(default_factory=list)
```

## 6.5 Trade decision

```python
@dataclass
class TradeDecision:
    ts: float
    market_id: str
    action: str              # buy_yes, buy_no, sell_yes, sell_no, quote, hold
    side: Optional[str]
    price: Optional[float]
    size: float
    expected_edge: float
    confidence: float
    reasons: List[str]
    risk_flags: List[str]
```

---

## 7. Module specs

## 7.1 `market_registry`

Responsibilities:

* store all tracked markets
* expose lookup by entity, keyword, event type, and venue
* return candidate markets for a news item

Methods:

```python
class MarketRegistry:
    def load_markets(self) -> list[MarketDefinition]: ...
    def get_market(self, market_id: str) -> MarketDefinition: ...
    def find_candidate_markets(self, entities: list[str], text: str) -> list[MarketDefinition]: ...
```

Implementation notes:

* start with manually curated JSON/YAML
* allow later enrichment from platform APIs
* include inactive and resolved flags

---

## 7.2 `market_data_service`

Responsibilities:

* poll or subscribe to venue market data
* normalize order books across venues
* compute microstructure features
* maintain latest snapshot per market

Methods:

```python
class MarketDataService:
    def fetch_orderbook(self, market_id: str) -> OrderBookSnapshot: ...
    def fetch_recent_trades(self, market_id: str) -> list[dict]: ...
    def compute_microstructure(self, snapshot: OrderBookSnapshot) -> MarketMicrostructure: ...
```

MVP:

* best bid/ask only
* recent trades optional
* one venue at first

---

## 7.3 `news_ingestion_service`

Responsibilities:

* ingest raw news from feeds
* standardize timestamps and fields
* push items into processing queue

Methods:

```python
class NewsIngestionService:
    def poll(self) -> list[NewsItem]: ...
```

MVP source classes:

* official statements / filings
* major wire / reputable media
* trusted social/account list
* manually defined scheduled-event calendar

---

## 7.4 `news_deduper`

Responsibilities:

* cluster repeated headlines
* mark follow-ups as confirmation vs duplicate
* avoid double-counting the same shock

Methods:

```python
class NewsDeduper:
    def dedupe(self, items: list[NewsItem]) -> list[NewsItem]: ...
    def is_duplicate(self, item: NewsItem) -> bool: ...
```

Logic:

* exact URL dedupe
* near-duplicate title/body embedding similarity
* cluster by entity + topic + short time window

---

## 7.5 `entity_linker`

Responsibilities:

* extract entities from text
* map aliases to ontology entities
* identify likely impacted markets

Methods:

```python
class EntityLinker:
    def extract_entities(self, item: NewsItem) -> list[str]: ...
    def map_to_markets(self, item: NewsItem, registry: MarketRegistry) -> list[str]: ...
```

MVP:

* rule-based alias table
* regex/keyword/entity matching
* optional LLM/NER assist only for structured output, not direct trading calls

---

## 7.6 `relevance_model`

Responsibilities:

* score how relevant a news item is to a given market

Output:

[
R_{m,n} \in [0,1]
]

Methods:

```python
class RelevanceModel:
    def score(self, market: MarketDefinition, item: NewsItem) -> tuple[float, list[str]]: ...
```

Features:

* entity overlap
* keyword overlap
* semantic similarity to resolution rule
* event-type compatibility
* deadline proximity
* catalyst match

MVP:

* weighted rule-based score
* later upgrade to trained classifier

---

## 7.7 `source_ranker`

Responsibilities:

* assign source trust / credibility score

Output:

[
C_n \in [0,1]
]

Methods:

```python
class SourceRanker:
    def credibility(self, item: NewsItem) -> tuple[float, list[str]]: ...
```

Example heuristic table:

* official filing / official statement: 0.95–1.0
* major wire with named sourcing: 0.85–0.95
* major outlet unsourced: 0.70–0.85
* known reliable social account: 0.55–0.80
* rumor account / unknown: 0.10–0.40

---

## 7.8 `direction_model`

Responsibilities:

* estimate whether the item helps YES or NO

Output:

[
D_{m,n} \in [-1,1]
]

Methods:

```python
class DirectionModel:
    def score(self, market: MarketDefinition, item: NewsItem) -> tuple[float, list[str]]: ...
```

MVP:

* rules per event type
* polarity templates
* optional LLM used only to extract structured label with explanation

Example:

* market: “Will X be approved?”
* headline: “FDA issues complete response letter”
* direction: strongly negative

---

## 7.9 `surprise_model`

Responsibilities:

* estimate how much of the news is already priced in

Output:

[
S_{m,n} \ge 0
]

Methods:

```python
class SurpriseModel:
    def score(
        self,
        market: MarketDefinition,
        item: NewsItem,
        current_state: LatentBeliefState,
        micro: MarketMicrostructure,
        related_signals: dict
    ) -> tuple[float, list[str]]: ...
```

Features:

* scheduled vs unscheduled
* recent similar rumors
* recent market move in same direction
* related-market move before item timestamp
* consensus expectation if available

MVP heuristic:

* if unscheduled and market hadn’t moved: high surprise
* if scheduled and in-line with expectations: low surprise
* if rumor repeated after prior rumor: lower incremental surprise

---

## 7.10 `belief_updater`

Responsibilities:

* apply background drift
* apply news jumps
* blend model with market-implied info
* update uncertainty

Methods:

```python
class BeliefUpdater:
    def apply_background_update(
        self,
        state: LatentBeliefState,
        micro: MarketMicrostructure,
        related_features: dict,
        dt_seconds: float
    ) -> LatentBeliefState: ...

    def compute_news_jump(
        self,
        features: NewsImpactFeatures,
        state: LatentBeliefState,
        market: MarketDefinition
    ) -> tuple[float, list[str]]: ...

    def apply_news_jump(
        self,
        state: LatentBeliefState,
        jump_logodds: float
    ) -> LatentBeliefState: ...

    def blend_with_market(
        self,
        state: LatentBeliefState,
        market_implied_yes: float,
        liquidity_score: float
    ) -> LatentBeliefState: ...
```

### MVP jump formula

Use:

[
\Delta X = \alpha \cdot R \cdot C \cdot D \cdot \log(1+S) \cdot (0.5 + 0.5P)
]

where:

* (R) = relevance
* (C) = credibility
* (D) = direction
* (S) = surprise
* (P) = persistence

Suggested interpretation:

* low relevance or low credibility suppresses jump
* surprise scales nonlinear magnitude
* persistence reduces reaction to likely noise

### Background update

Use a small linear model:

[
\text{slow_update} = \beta_1 \cdot \text{imbalance} + \beta_2 \cdot \text{related_move} + \beta_3 \cdot \text{time_hazard}
]

Keep this small in MVP.

### Market blending

Let market-implied probability be:

[
p_{\text{mkt}} = \frac{\text{yes bid} + \text{yes ask}}{2}
]

Convert to log-odds and blend:

[
X_{\text{new}} = (1-w)X_{\text{model}} + wX_{\text{mkt}}
]

where (w) increases when:

* book is deep
* spread is tight
* news confidence is low
* model uncertainty is high

---

## 7.11 `pricing_engine`

Responsibilities:

* convert latent state into fair executable value
* compute expected edge for yes/no actions

Methods:

```python
class PricingEngine:
    def fair_yes(self, state: LatentBeliefState) -> float: ...
    def fair_no(self, state: LatentBeliefState) -> float: ...
    def compute_edges(
        self,
        state: LatentBeliefState,
        book: OrderBookSnapshot,
        fee_rate: float,
        slippage_buffer: float
    ) -> dict: ...
```

Edge formulas:

* buy YES edge = fair_yes - yes_ask - costs
* buy NO edge = fair_no - no_ask - costs

For passive quotes, estimate fill-adjusted expected value only after taker logic works.

---

## 7.12 `risk_engine`

Responsibilities:

* approve or reject candidate trades
* determine max allowed size
* enforce portfolio caps and kill switches

Methods:

```python
class RiskEngine:
    def max_size(self, market_id: str, confidence: float, liquidity: float) -> float: ...
    def validate(self, decision: TradeDecision, portfolio_state) -> tuple[bool, list[str]]: ...
    def should_halt(self, system_state: dict) -> tuple[bool, list[str]]: ...
```

Risk rules for MVP:

* max notional per trade
* max exposure per market
* max correlated exposure bucket
* do not trade if source credibility < threshold
* do not trade if relevance < threshold
* do not trade if book depth below threshold
* do not trade if feed stale
* reduce size when time since headline exceeds threshold

---

## 7.13 `execution_engine`

Responsibilities:

* place orders
* choose aggressive vs passive execution
* manage order lifecycle
* record fills

Methods:

```python
class ExecutionEngine:
    def submit_marketable_order(self, market_id: str, side: str, price: float, size: float) -> dict: ...
    def submit_limit_order(self, market_id: str, side: str, price: float, size: float) -> dict: ...
    def cancel_order(self, order_id: str) -> None: ...
```

MVP:

* aggressive taker only
* optional post-only later
* no complex quoting until core signal works

---

## 7.14 `decision_logger`

Responsibilities:

* store every intermediate score and decision
* support replay and debugging

Log:

* raw news item
* candidate markets
* relevance score
* credibility score
* direction score
* surprise score
* jump size
* before/after state
* book at decision time
* chosen action
* risk checks
* order result
* later outcome labels

Do not skip this.

---

## 8. Main event loop

Use an event-driven design.

### Pseudocode

```python
def process_news_item(item: NewsItem):
    item = deduper.normalize_and_check(item)
    if item is None:
        return

    candidate_markets = entity_linker.map_to_markets(item, market_registry)

    for market_id in candidate_markets:
        market = market_registry.get_market(market_id)
        book = market_data_service.fetch_orderbook(market_id)
        micro = market_data_service.compute_microstructure(book)

        state = portfolio_state.get_belief_state(market_id)

        rel, rel_expl = relevance_model.score(market, item)
        if rel < CONFIG.MIN_RELEVANCE:
            logger.log_skip(item, market_id, "low_relevance", rel_expl)
            continue

        cred, cred_expl = source_ranker.credibility(item)
        if cred < CONFIG.MIN_CREDIBILITY:
            logger.log_skip(item, market_id, "low_credibility", cred_expl)
            continue

        direction, dir_expl = direction_model.score(market, item)
        surprise, surp_expl = surprise_model.score(
            market, item, state, micro, related_signals={}
        )

        persistence = estimate_persistence(item, market, micro)

        features = NewsImpactFeatures(
            market_id=market_id,
            news_id=item.news_id,
            relevance=rel,
            credibility=cred,
            direction=direction,
            surprise=surprise,
            persistence=persistence,
            catalyst_match=compute_catalyst_match(item, market),
            related_market_confirmation=0.0,
            explanation=rel_expl + cred_expl + dir_expl + surp_expl,
        )

        jump, jump_expl = belief_updater.compute_news_jump(features, state, market)
        pre_state = copy_state(state)
        state = belief_updater.apply_news_jump(state, jump)
        state = belief_updater.blend_with_market(
            state,
            market_implied_yes=(book.yes_bid + book.yes_ask) / 2.0,
            liquidity_score=liquidity_score(book),
        )

        edges = pricing_engine.compute_edges(
            state, book, fee_rate=CONFIG.FEE_RATE, slippage_buffer=CONFIG.SLIPPAGE_BUFFER
        )

        decision = decide_trade(market_id, state, book, edges, features)
        ok, risk_flags = risk_engine.validate(decision, portfolio_state)

        decision.risk_flags.extend(risk_flags)
        logger.log_decision(item, market, pre_state, state, features, jump, decision)

        if ok and decision.action != "hold":
            execution_engine.submit_marketable_order(
                market_id=decision.market_id,
                side=decision.action,
                price=decision.price,
                size=decision.size,
            )
```

---

## 9. Decision policy

Start simple.

### Buy YES if all are true:

* relevance >= threshold
* credibility >= threshold
* direction > 0
* buy_yes_edge > min_edge
* uncertainty <= max allowed
* size passes risk checks

### Buy NO if all are true:

* relevance >= threshold
* credibility >= threshold
* direction < 0
* buy_no_edge > min_edge
* uncertainty <= max allowed
* size passes risk checks

Otherwise:

* hold

### Suggested decision function

```python
def decide_trade(market_id, state, book, edges, features) -> TradeDecision:
    confidence = min(
        1.0,
        0.35 * features.relevance
        + 0.30 * features.credibility
        + 0.20 * min(features.surprise / 2.0, 1.0)
        + 0.15 * features.persistence
    )

    if edges["buy_yes"] > CONFIG.MIN_EDGE and features.direction > 0:
        return TradeDecision(
            ts=time.time(),
            market_id=market_id,
            action="buy_yes",
            side="yes",
            price=book.yes_ask,
            size=size_from_confidence(confidence),
            expected_edge=edges["buy_yes"],
            confidence=confidence,
            reasons=features.explanation,
            risk_flags=[],
        )

    if edges["buy_no"] > CONFIG.MIN_EDGE and features.direction < 0:
        return TradeDecision(
            ts=time.time(),
            market_id=market_id,
            action="buy_no",
            side="no",
            price=book.no_ask,
            size=size_from_confidence(confidence),
            expected_edge=edges["buy_no"],
            confidence=confidence,
            reasons=features.explanation,
            risk_flags=[],
        )

    return TradeDecision(
        ts=time.time(),
        market_id=market_id,
        action="hold",
        side=None,
        price=None,
        size=0.0,
        expected_edge=max(edges["buy_yes"], edges["buy_no"]),
        confidence=confidence,
        reasons=features.explanation,
        risk_flags=[],
    )
```

---

## 10. Background scheduler

In addition to news-triggered updates, run periodic background updates.

Every few seconds:

* refresh order book
* update microstructure features
* compute slow drift
* update latent belief slightly
* optionally decay stale rumor effects

### Pseudocode

```python
def periodic_market_refresh():
    for market_id in tracked_markets():
        book = market_data_service.fetch_orderbook(market_id)
        micro = market_data_service.compute_microstructure(book)
        state = portfolio_state.get_belief_state(market_id)

        dt = time.time() - state.last_model_update_ts
        related = compute_related_features(market_id)

        state = belief_updater.apply_background_update(state, micro, related, dt)
        portfolio_state.save_belief_state(state)
```

---

## 11. Uncertainty model

Do not trade off point estimate only.

Maintain `uncertainty_std` in the latent state.

Increase uncertainty when:

* source is weak
* event type is ambiguous
* market ontology mapping is weak
* headline is contradictory
* related markets disagree
* liquidity is thin

Decrease uncertainty when:

* official confirmation arrives
* multiple trusted sources agree
* related markets confirm move
* venue book is deep and responsive

### Trade threshold

Require:

[
\text{edge} > \text{fees} + \text{slippage} + k \cdot \text{uncertainty_std}
]

with (k) configurable.

---

## 12. Persistence model

Some shocks fade; some do not.

For MVP, use a heuristic:

* official action / formal filing: persistence high
* named-sources major report: medium-high
* vague rumor: low
* repeated rumor without confirmation: low
* scheduled announcement in line with expectations: medium or low

Use persistence in jump sizing and in decay rules.

### Optional decay rule

If a low-persistence shock has not been confirmed after N minutes, decay a portion of its jump.

---

## 13. Backtesting requirements

Build the backtester early.

### Required replay inputs

* historical order book snapshots or executable market prices
* timestamped news feed
* all model configs
* venue fee assumptions
* slippage assumptions

### Replay loop

For each historical news item:

* reconstruct pre-news state
* run candidate market mapping
* score relevance / direction / surprise
* update belief
* compute executable edge
* simulate trade
* mark forward outcome at several horizons

### Metrics

Track:

* PnL
* hit rate
* average edge at entry
* realized slippage
* performance by source type
* performance by event type
* performance by credibility bucket
* performance by surprise bucket
* false positive rate
* mean reversion after entry
* latency sensitivity

### Ablations

Test:

* no surprise model
* no source weighting
* no market blending
* no uncertainty filter
* no ontology/catalyst features

You want to know which components actually matter.

---

## 14. Logging and audit schema

Every model decision should be reconstructible.

Recommended DB tables or files:

* `news_raw`
* `news_processed`
* `market_snapshots`
* `belief_state_history`
* `trade_decisions`
* `orders`
* `fills`
* `risk_events`
* `replay_runs`

Each `trade_decision` should store:

* market_id
* news_id
* state before and after
* all feature scores
* edge
* chosen action
* risk approval
* fill results

---

## 15. Suggested project layout

```text
prediction_news_bot/
├── config/
│   ├── markets.yaml
│   ├── sources.yaml
│   └── strategy.yaml
├── data/
│   ├── raw/
│   ├── processed/
│   └── backtests/
├── src/
│   ├── main.py
│   ├── registry/
│   │   └── market_registry.py
│   ├── market_data/
│   │   └── market_data_service.py
│   ├── news/
│   │   ├── ingestion.py
│   │   ├── deduper.py
│   │   └── entity_linker.py
│   ├── models/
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
│   │   └── execution_engine.py
│   ├── state/
│   │   └── portfolio_state.py
│   ├── logging/
│   │   └── decision_logger.py
│   ├── backtest/
│   │   ├── replay_runner.py
│   │   └── backtester.py
│   └── utils/
│       └── math_utils.py
└── tests/
    ├── test_relevance.py
    ├── test_direction.py
    ├── test_belief_updater.py
    ├── test_pricing.py
    └── test_risk.py
```

---

## 16. MVP implementation plan

## Phase 1

Ship a non-trading replayable signal engine.

Build:

* market registry
* news ingestion
* deduper
* entity linker
* rule-based relevance model
* source ranker
* rule-based direction model
* heuristic surprise model
* belief updater
* pricing engine
* logger
* replay runner

Output:

* fair probability stream
* candidate trades
* no live execution yet

## Phase 2

Add paper trading.

Build:

* market data integration
* risk engine
* execution simulator
* portfolio state
* PnL accounting

Output:

* paper-traded decisions against live or delayed data

## Phase 3

Add live execution with strict limits.

Build:

* venue auth/order placement
* kill switches
* exposure caps
* feed staleness monitoring

Output:

* small-size live bot

---

## 17. Recommended default parameters

Start conservative.

```python
MIN_RELEVANCE = 0.55
MIN_CREDIBILITY = 0.65
MIN_EDGE = 0.04              # 4 cents, tune per venue/cost
SLIPPAGE_BUFFER = 0.01
FEE_RATE = 0.00              # set venue-specific
MAX_UNCERTAINTY_STD = 0.20
MAX_TRADE_NOTIONAL = 100.0
MAX_MARKET_EXPOSURE = 300.0
NEWS_STALE_SECONDS = 180
```

These are placeholders; tune in backtest.

---

## 18. Failure modes to design for

The coding agent should explicitly handle:

* duplicate headlines causing repeated jumps
* contradictory headlines from different sources
* stale market data
* stale news feed
* market already repriced before ingest
* entity-linking false positives
* ambiguous resolution rules
* thin books with fake edge
* venue downtime / rejected orders
* bad timestamps

Every one of these needs logging and safe fallback.

---

## 19. What “good” looks like

Before live trading, the system should be able to produce, for each trade candidate:

* current fair YES
* current market YES ask
* computed edge
* top 3 reasons for revaluation
* source credibility
* surprise estimate
* uncertainty estimate
* final risk-adjusted action

Example internal output:

```json
{
  "market_id": "candidate-withdrawal",
  "fair_yes": 0.71,
  "market_yes_ask": 0.62,
  "buy_yes_edge": 0.07,
  "confidence": 0.81,
  "reasons": [
    "Official campaign statement linked to tracked entity",
    "Headline directly affects resolution condition",
    "Related party nominee market repriced higher"
  ],
  "risk_flags": [],
  "action": "buy_yes",
  "size": 75.0
}
```

If the system cannot explain the trade in structured terms, it should probably not take it.

---

## 20. Final instruction to coding agent

Build the MVP as an interpretable, replayable system first.

Prioritize:

* correctness
* auditability
* conservative risk
* clean abstractions
* deterministic backtests

Do not optimize for sophistication early. A simple system with:

* curated ontology
* solid relevance filtering
* source weighting
* surprise estimation
* disciplined execution

is much more valuable than a complex black box that cannot be debugged.

The key deliverable is not just trades. It is a system that can answer:

* why did we think this market was mispriced?
* what news caused the update?
* how much did each model component contribute?
* was the trade good in hindsight?
* which source and event types generate real edge?
