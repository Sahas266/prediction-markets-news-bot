"""
Belief updater — applies news jumps, background drift, and market blending
to the latent belief state.
"""
from __future__ import annotations

import math
import time
from typing import Optional

from src.config import Config
from src.models.belief_state import LatentBeliefState, logit, sigmoid
from src.models.market_definition import MarketMicrostructure, MarketDefinition
from src.models.news_item import NewsImpactFeatures


class BeliefUpdater:
    def __init__(self, config: Config) -> None:
        self.config = config

    # ── Background drift ───────────────────────────────────────────────────

    def apply_background_update(
        self,
        state: LatentBeliefState,
        micro: MarketMicrostructure,
        related_features: dict,
        dt_seconds: float,
    ) -> LatentBeliefState:
        """
        Apply the continuous-diffusion (background) update.
        slow_update = β1·imbalance + β2·related_move + β3·time_hazard
        """
        cfg = self.config
        slow_update = (
            cfg.BETA_IMBALANCE * micro.imbalance
            + cfg.BETA_RELATED * related_features.get("related_move", 0.0)
            + cfg.BETA_HAZARD * related_features.get("time_hazard", 0.0)
        )

        new_logodds = state.logodds + slow_update

        # Uncertainty widens slightly when idle
        new_sigma = min(
            cfg.MAX_UNCERTAINTY_STD,
            state.uncertainty_std + cfg.DELTA_UNCERTAINTY * dt_seconds,
        )

        # Determine regime
        regime = self._compute_regime(new_logodds, new_sigma, state)

        return LatentBeliefState(
            market_id=state.market_id,
            ts=state.ts + dt_seconds,
            logodds=new_logodds,
            uncertainty_std=new_sigma,
            last_model_update_ts=time.time(),
            regime=regime,
            last_jump_ts=state.last_jump_ts,
            last_jump_magnitude=state.last_jump_magnitude,
            driver_tags=list(state.driver_tags),
        )

    # ── News jump ──────────────────────────────────────────────────────────

    def compute_news_jump(
        self,
        features: NewsImpactFeatures,
        state: LatentBeliefState,
        market: MarketDefinition,
    ) -> tuple[float, list[str]]:
        """
        Compute ΔX = α · R · C · D · log(1 + S) · (0.5 + 0.5·P).
        Returns (jump_logodds, explanation).
        """
        explanation: list[str] = []
        jump = features.jump_logodds(self.config.ALPHA)
        explanation.append(
            f"Jump: α={self.config.ALPHA} · R={features.relevance:.2f} · "
            f"C={features.credibility:.2f} · D={features.direction:+.2f} · "
            f"log(1+{features.surprise:.2f}) · (0.5+0.5·{features.persistence:.2f}) "
            f"= {jump:+.4f}"
        )
        return jump, explanation

    def apply_news_jump(
        self,
        state: LatentBeliefState,
        jump_logodds: float,
    ) -> LatentBeliefState:
        """Apply a signed log-odds jump to the state and update uncertainty."""
        new_logodds = state.logodds + jump_logodds

        # Uncertainty shrinks after high-conviction news
        # σ_new = σ_old · max(0.5, 1 - R·C·min(1, S/3))
        # We use the jump magnitude as a proxy for conviction
        abs_jump = abs(jump_logodds)
        shrink_factor = max(0.5, 1.0 - min(1.0, abs_jump / 1.5))
        new_sigma = max(0.05, state.uncertainty_std * shrink_factor)

        now = time.time()
        return LatentBeliefState(
            market_id=state.market_id,
            ts=now,
            logodds=new_logodds,
            uncertainty_std=new_sigma,
            last_model_update_ts=now,
            regime="post_jump",
            last_jump_ts=now,
            last_jump_magnitude=jump_logodds,
            driver_tags=list(state.driver_tags),
        )

    # ── Market blending ────────────────────────────────────────────────────

    def blend_with_market(
        self,
        state: LatentBeliefState,
        market_implied_yes: float,
        liquidity_score: float,
    ) -> LatentBeliefState:
        """
        Blend model estimate with market-implied probability.
        X_new = (1-w)·X_model + w·X_mkt
        w increases with liquidity and decreases when we've just received strong news.
        """
        # Weight: trust market more when it's liquid and our last jump was small
        recent_jump_mag = abs(state.last_jump_magnitude) if state.last_jump_magnitude else 0.0
        w = liquidity_score * max(0.0, 1.0 - recent_jump_mag / 2.0)
        w = min(0.5, w)   # Never trust market more than 50% when we have a model

        x_mkt = logit(market_implied_yes)
        x_blended = (1.0 - w) * state.logodds + w * x_mkt

        return LatentBeliefState(
            market_id=state.market_id,
            ts=state.ts,
            logodds=x_blended,
            uncertainty_std=state.uncertainty_std,
            last_model_update_ts=state.last_model_update_ts,
            regime=state.regime,
            last_jump_ts=state.last_jump_ts,
            last_jump_magnitude=state.last_jump_magnitude,
            driver_tags=list(state.driver_tags),
        )

    # ── Helpers ────────────────────────────────────────────────────────────

    def _compute_regime(
        self,
        logodds: float,
        sigma: float,
        prev_state: LatentBeliefState,
    ) -> str:
        if sigma >= self.config.MAX_UNCERTAINTY_STD * 0.9:
            return "high_uncertainty"
        if prev_state.regime == "post_jump":
            # Stay in post_jump for ~5 minutes after a jump
            now = time.time()
            if prev_state.last_jump_ts and (now - prev_state.last_jump_ts) < 300:
                return "post_jump"
        return "normal"
