"""
Live execution engine — submits real orders to Polymarket CLOB via py-clob-client.

Safety gates (all enforced before any order is sent):
  1. dry_run=True by default — must explicitly pass dry_run=False to go live
  2. POLYGON_PRIVATE_KEY must be set in env / config
  3. USDC balance must cover order cost + fee
  4. MATIC balance must be >= config.MIN_MATIC_BALANCE (gas reserve)
  5. Token IDs must be configured for the market (not null in markets.yaml)
  6. 3 consecutive API errors → raise RuntimeError (triggers halt in main loop)

Order flow:
  submit → poll up to ORDER_FILL_TIMEOUT_SECONDS → if filled: record Fill
                                                   → if not:   cancel + return None
"""
from __future__ import annotations

import json
import os
import time
import urllib.request
import uuid
from typing import Optional

from src.config import Config
from src.models.belief_state import Fill, TradeDecision
from src.models.market_definition import MarketDefinition, OrderBookSnapshot
from src.state.portfolio_state import PortfolioState


_POLYGON_RPC = "https://polygon-rpc.com"
_POLYGON_CHAIN_ID = 137


class LiveExecutionEngine:
    """
    Submits taker limit orders to Polymarket CLOB.

    Parameters
    ----------
    config     : Config with POLYGON_PRIVATE_KEY, POLYMARKET_HOST, FEE_RATE, etc.
    portfolio  : PortfolioState — updated on confirmed fills.
    registry   : MarketRegistry — used to look up token IDs by market_id.
    dry_run    : When True (default), logs what *would* be submitted but sends nothing.
                 Set to False only for real live trading.
    """

    def __init__(
        self,
        config: Config,
        portfolio: PortfolioState,
        registry,
        dry_run: bool = True,
    ) -> None:
        self.config = config
        self.portfolio = portfolio
        self.registry = registry
        self.dry_run = dry_run
        self._client = None
        self._fill_history: list[Fill] = []
        self._consecutive_errors: int = 0
        self._MAX_CONSECUTIVE_ERRORS = 3

    # ── Client initialization ───────────────────────────────────────────────

    def _get_client(self):
        """Lazily initialize the Polymarket CLOB client with L1 private-key auth."""
        if self._client is not None:
            return self._client

        pk = self.config.POLYGON_PRIVATE_KEY or os.getenv("POLYGON_PRIVATE_KEY", "")
        if not pk:
            raise RuntimeError(
                "POLYGON_PRIVATE_KEY is not set. "
                "Add it to your .env file or environment before running live."
            )

        from py_clob_client.client import ClobClient

        self._client = ClobClient(
            host=self.config.POLYMARKET_HOST,
            key=pk,
            chain_id=_POLYGON_CHAIN_ID,
        )
        return self._client

    # ── Balance checks ──────────────────────────────────────────────────────

    def check_usdc_balance(self) -> float:
        """Returns available USDC collateral on Polymarket (not on-chain balance)."""
        client = self._get_client()
        return float(client.get_balance())

    def check_matic_balance(self) -> float:
        """
        Returns MATIC balance on Polygon via public RPC (no web3.py required).
        Used to verify there's enough gas before submitting orders.
        """
        pk = self.config.POLYGON_PRIVATE_KEY or os.getenv("POLYGON_PRIVATE_KEY", "")
        if not pk:
            return 0.0

        from eth_account import Account
        address = Account.from_key(pk).address

        payload = json.dumps({
            "jsonrpc": "2.0",
            "method": "eth_getBalance",
            "params": [address, "latest"],
            "id": 1,
        }).encode()

        req = urllib.request.Request(
            _POLYGON_RPC,
            data=payload,
            headers={"Content-Type": "application/json"},
        )
        try:
            with urllib.request.urlopen(req, timeout=5) as resp:
                result = json.loads(resp.read())
            return int(result["result"], 16) / 1e18  # wei → MATIC
        except Exception:
            return 0.0  # treat as unknown; let MIN_MATIC_BALANCE check surface it

    # ── Pre-flight checks ───────────────────────────────────────────────────

    def preflight_check(self, decision: TradeDecision, market: MarketDefinition) -> list[str]:
        """
        Run all safety checks before submitting a live order.
        Returns a list of failure reasons (empty = safe to proceed).
        """
        reasons: list[str] = []

        # Token IDs must be configured
        token_id = market.token_id_yes if decision.side == "yes" else market.token_id_no
        if not token_id:
            reasons.append(
                f"NO_TOKEN_ID: {market.market_id} side={decision.side} — "
                "fill in token_id_yes/token_id_no in markets.yaml"
            )

        # USDC balance
        try:
            usdc = self.check_usdc_balance()
            price = decision.price or 0.0
            cost = price * decision.size * (1 + self.config.FEE_RATE)
            if usdc < cost:
                reasons.append(f"INSUFFICIENT_USDC: need ${cost:.2f}, have ${usdc:.2f}")
        except Exception as e:
            reasons.append(f"USDC_CHECK_FAILED: {e}")

        # MATIC balance (gas)
        try:
            matic = self.check_matic_balance()
            if matic < self.config.MIN_MATIC_BALANCE:
                reasons.append(
                    f"LOW_MATIC: {matic:.4f} < {self.config.MIN_MATIC_BALANCE} "
                    "(need gas for order submission)"
                )
        except Exception as e:
            reasons.append(f"MATIC_CHECK_FAILED: {e}")

        return reasons

    # ── Order submission ────────────────────────────────────────────────────

    def submit_marketable_order(
        self,
        decision: TradeDecision,
        book: OrderBookSnapshot,
    ) -> Optional[Fill]:
        """
        Submit a marketable limit order (taker fill at best ask).

        In dry_run mode: logs the would-be order, updates portfolio, returns a Fill
        tagged with order_id="DRY_<uuid>" so it's distinguishable in the DB.

        In live mode: submits to Polymarket CLOB, polls for fill confirmation,
        cancels if unfilled within ORDER_FILL_TIMEOUT_SECONDS.

        Returns None if the order was not filled (cancelled or error after retry).
        Raises RuntimeError after 3 consecutive errors (triggers system halt).
        """
        side = decision.side
        market = self.registry.get_market(decision.market_id)
        if market is None:
            raise ValueError(f"Unknown market: {decision.market_id}")

        if side == "yes":
            token_id = market.token_id_yes
            fill_price = book.yes_ask
            available_depth = book.yes_ask_size
        else:
            token_id = market.token_id_no
            fill_price = book.no_ask
            available_depth = book.no_ask_size

        fill_size = min(decision.size, available_depth if available_depth > 0 else decision.size)
        fee = fill_price * fill_size * self.config.FEE_RATE

        # ── Dry-run path ─────────────────────────────────────────────────
        if self.dry_run:
            fill = Fill(
                fill_id=uuid.uuid4().hex,
                ts=time.time(),
                market_id=decision.market_id,
                side=side,
                price=fill_price,
                size=fill_size,
                fee=fee,
                order_id=f"DRY_{uuid.uuid4().hex[:8]}",
                is_paper=False,
            )
            self.portfolio.apply_fill(fill)
            self._fill_history.append(fill)
            print(
                f"[dry_run] Would submit BUY {side.upper()} {decision.market_id} "
                f"token={token_id or 'NOT_SET'} price={fill_price:.3f} "
                f"size={fill_size:.2f} fee=${fee:.3f}"
            )
            return fill

        # ── Live path ────────────────────────────────────────────────────
        # Validate token IDs and balances before going further
        preflight = self.preflight_check(decision, market)
        if preflight:
            for reason in preflight:
                print(f"[live] PREFLIGHT_FAIL: {reason}")
            return None

        from py_clob_client.clob_types import OrderArgs

        client = self._get_client()
        order_args = OrderArgs(
            token_id=token_id,
            price=fill_price,
            size=fill_size,
            side="BUY",
        )

        try:
            resp = client.create_and_post_order(order_args)
            self._consecutive_errors = 0
        except Exception as e:
            self._consecutive_errors += 1
            print(f"[live] Order submission error ({self._consecutive_errors}/{self._MAX_CONSECUTIVE_ERRORS}): {e}")
            if self._consecutive_errors >= self._MAX_CONSECUTIVE_ERRORS:
                raise RuntimeError(
                    f"{self._MAX_CONSECUTIVE_ERRORS} consecutive order failures — triggering halt. "
                    f"Last error: {e}"
                ) from e
            return None

        order_id = resp.get("orderID") or resp.get("order_id") or uuid.uuid4().hex

        # ── Poll for fill confirmation ─────────────────────────────────
        confirmed_fill = self._wait_for_fill(order_id, fill_price, fill_size, fee, decision, side)
        if confirmed_fill is None:
            # Order didn't fill within timeout — cancel it
            try:
                client.cancel(order_id=order_id)
                print(f"[live] Order {order_id[:12]}… cancelled (unfilled within timeout)")
            except Exception as e:
                print(f"[live] Cancel failed for {order_id[:12]}: {e}")
        return confirmed_fill

    def _wait_for_fill(
        self,
        order_id: str,
        price: float,
        size: float,
        fee: float,
        decision: TradeDecision,
        side: str,
    ) -> Optional[Fill]:
        """Poll the order status until filled or timeout."""
        client = self._get_client()
        deadline = time.time() + self.config.ORDER_FILL_TIMEOUT_SECONDS
        poll_interval = 1.0

        while time.time() < deadline:
            try:
                order = client.get_order(order_id)
                status = (order.get("status") or "").lower()

                if status in ("matched", "filled"):
                    # Use actual fill details if available
                    actual_price = float(order.get("price", price))
                    actual_size = float(order.get("size_matched", size))
                    actual_fee = actual_price * actual_size * self.config.FEE_RATE

                    fill = Fill(
                        fill_id=uuid.uuid4().hex,
                        ts=time.time(),
                        market_id=decision.market_id,
                        side=side,
                        price=actual_price,
                        size=actual_size,
                        fee=actual_fee,
                        order_id=order_id,
                        is_paper=False,
                    )
                    self.portfolio.apply_fill(fill)
                    self._fill_history.append(fill)
                    print(
                        f"[live] FILL {side.upper()} {decision.market_id} "
                        f"@ {actual_price:.3f} × {actual_size:.2f} "
                        f"fee=${actual_fee:.3f} order={order_id[:12]}…"
                    )
                    return fill

                if status in ("cancelled", "expired"):
                    print(f"[live] Order {order_id[:12]}… {status}")
                    return None

            except Exception as e:
                print(f"[live] Status poll error for {order_id[:12]}: {e}")

            time.sleep(poll_interval)

        return None  # Timeout — caller will cancel

    # ── Accessors ───────────────────────────────────────────────────────────

    def get_fills(self) -> list[Fill]:
        return list(self._fill_history)

    def fill_count(self) -> int:
        return len(self._fill_history)

    def consecutive_errors(self) -> int:
        return self._consecutive_errors

    def reset_error_count(self) -> None:
        self._consecutive_errors = 0
