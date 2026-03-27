"""
Centralized configuration for the prediction markets news bot.
All tunable parameters live here.
"""
from dataclasses import dataclass, field
import os
import yaml
from pathlib import Path


@dataclass
class Config:
    # ── Signal parameters ──────────────────────────────────────────────────
    ALPHA: float = 0.5                    # jump magnitude scaling factor
    BETA_IMBALANCE: float = 0.0           # background drift: order book imbalance
    BETA_RELATED: float = 0.0             # background drift: related market move
    BETA_HAZARD: float = 0.0             # background drift: time-to-deadline hazard
    DELTA_UNCERTAINTY: float = 0.001      # uncertainty growth per idle second (log-odds)

    # ── Belief state ───────────────────────────────────────────────────────
    INITIAL_UNCERTAINTY_STD: float = 0.30  # one-sigma in log-odds (≈±7.5 prob pts at center)
    MAX_UNCERTAINTY_STD: float = 0.40

    # ── Decision thresholds ────────────────────────────────────────────────
    MIN_RELEVANCE: float = 0.55
    MIN_CREDIBILITY: float = 0.65
    MIN_EDGE: float = 0.04               # minimum net edge after all costs to trade
    UNCERTAINTY_PENALTY_K: float = 1.0   # k in: edge > fees + slippage + k·σ

    # ── Polymarket execution costs ─────────────────────────────────────────
    FEE_RATE: float = 0.02               # 2% taker fee on fill notional
    SLIPPAGE_BUFFER: float = 0.01        # conservative slippage estimate

    # ── Risk limits ────────────────────────────────────────────────────────
    MAX_TRADE_NOTIONAL: float = 100.0    # max USD per single trade
    MAX_MARKET_EXPOSURE: float = 300.0   # max total USD exposure per market
    MIN_BOOK_DEPTH: float = 5.0          # min USD on best bid/ask to consider trading
    MIN_DIRECTION_ABS: float = 0.30      # suppress trade if abs(direction) < this

    # ── Staleness guards ───────────────────────────────────────────────────
    NEWS_STALE_SECONDS: float = 180.0    # ignore news older than this
    BOOK_STALE_SECONDS: float = 30.0     # treat book as stale after this

    # ── Event loop timing ──────────────────────────────────────────────────
    REFRESH_INTERVAL_SECONDS: float = 5.0
    NEWS_POLL_INTERVAL_SECONDS: float = 10.0

    # ── Paper trading ──────────────────────────────────────────────────────
    PAPER_STARTING_CASH: float = 10_000.0
    PAPER_MODE: bool = True

    # ── Storage ────────────────────────────────────────────────────────────
    DB_PATH: str = "data/bot.db"

    # ── News API ───────────────────────────────────────────────────────────
    NEWSAPI_KEY: str = field(default_factory=lambda: os.getenv("NEWSAPI_KEY", ""))

    # ── Polymarket CLOB ────────────────────────────────────────────────────
    POLYMARKET_API_KEY: str = field(default_factory=lambda: os.getenv("POLYMARKET_API_KEY", ""))
    POLYMARKET_HOST: str = "https://clob.polymarket.com"

    # ── Live execution (Phase 3) ────────────────────────────────────────────
    POLYGON_PRIVATE_KEY: str = field(default_factory=lambda: os.getenv("POLYGON_PRIVATE_KEY", ""))
    MIN_MATIC_BALANCE: float = 0.10        # halt if MATIC drops below this (gas reserve)
    ORDER_FILL_TIMEOUT_SECONDS: float = 5.0  # poll up to this long for fill confirmation

    @classmethod
    def from_yaml(cls, path: str) -> "Config":
        """Load config from a YAML file, falling back to defaults for missing keys."""
        with open(path) as f:
            data = yaml.safe_load(f) or {}
        return cls(**{k: v for k, v in data.items() if k in cls.__dataclass_fields__})

    @classmethod
    def from_env_and_yaml(cls, yaml_path: str = "config/strategy.yaml") -> "Config":
        """Load from YAML if present, then override with environment variables."""
        if Path(yaml_path).exists():
            cfg = cls.from_yaml(yaml_path)
        else:
            cfg = cls()
        # Override from env
        if key := os.getenv("NEWSAPI_KEY") or os.getenv("NEWSAPI_API_KEY"):
            cfg.NEWSAPI_KEY = key
        if key := os.getenv("POLYMARKET_API_KEY"):
            cfg.POLYMARKET_API_KEY = key
        if key := os.getenv("POLYGON_PRIVATE_KEY"):
            cfg.POLYGON_PRIVATE_KEY = key
        if db := os.getenv("DB_PATH"):
            cfg.DB_PATH = db
        return cfg
