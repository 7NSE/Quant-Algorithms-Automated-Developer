"""
Adaptive Regime Ensemble

Meta-strategy that soft-allocates capital across the four advanced sleeves
according to the current market regime.

Design principles
-----------------
1. Soft weighting (not hard switch) → avoids regime-chop whipsaw.
2. Uses only the existing regime functions already in qaad.core.regime.
3. Each sleeve still runs its own internal vol-targeting; the ensemble
   applies a final portfolio-level vol target + gross exposure cap.
4. Explicit cash / risk-off gate when regimes are hostile.
5. Fully vectorized affinity + weighting logic.
"""

from __future__ import annotations

from typing import Dict, Optional
import numpy as np
import pandas as pd

from .base import Strategy
from .advanced import (
    TrendFollowingVolTarget,
    MultiFactorMomentum,
    BreakoutWithFilter,
    ResidualMeanReversion,
)
from qaad.core.regime import (
    trend_regime,
    volatility_regime,
    risk_on_off,
    combine_regimes,
)
from qaad.core.position_sizing import vol_target_weights, apply_exposure_cap


class AdaptiveRegimeEnsemble(Strategy):
    """
    Regime-aware soft ensemble of the four advanced strategies.
    """

    name = "adaptive_regime_ensemble"

    def __init__(
        self,
        target_vol: float = 0.11,
        max_leverage: float = 1.8,
        min_weight: float = 0.05,
        cash_gate: float = 0.15,
        trend_kwargs: Optional[Dict] = None,
        mom_kwargs: Optional[Dict] = None,
        breakout_kwargs: Optional[Dict] = None,
        residual_kwargs: Optional[Dict] = None,
        **kwargs,
    ):
        super().__init__(**kwargs)
        self.target_vol = target_vol
        self.max_leverage = max_leverage
        self.min_weight = min_weight
        self.cash_gate = cash_gate

        self.trend = TrendFollowingVolTarget(
            **(trend_kwargs or {"fast": 20, "slow": 100, "target_vol": 0.14, "max_leverage": 2.0})
        )
        self.mom = MultiFactorMomentum(
            **(mom_kwargs or {"target_vol": 0.12})
        )
        self.breakout = BreakoutWithFilter(
            **(breakout_kwargs or {"channel": 55, "exit_channel": 20, "target_vol": 0.16})
        )
        self.residual = ResidualMeanReversion(
            **(residual_kwargs or {"trend_window": 100, "entry_z": 1.5, "target_vol": 0.09})
        )

    def _sleeve_affinities(
        self,
        close: pd.Series,
        trend: pd.Series,
        vol: pd.Series,
        risk: pd.Series,
    ) -> Dict[str, pd.Series]:
        trend_strength = trend.abs()
        high_vol = (vol > 0).astype(float)
        low_vol = (vol < 0).astype(float)
        normal_vol = (vol == 0).astype(float)
        risk_on = (risk > 0).astype(float)
        risk_off = (risk < 0).astype(float)

        aff_trend = (
            0.55 * trend_strength
            + 0.25 * normal_vol
            + 0.15 * low_vol
            + 0.20 * risk_on
            - 0.40 * high_vol
            - 0.30 * risk_off
        )
        aff_mom = (
            0.35 * trend_strength
            + 0.30 * normal_vol
            + 0.20 * risk_on
            + 0.15 * (1.0 - trend_strength)
            - 0.35 * high_vol
        )
        aff_breakout = (
            0.45 * high_vol
            + 0.30 * trend_strength
            + 0.15 * risk_on
            - 0.40 * low_vol
            - 0.25 * risk_off
        )
        aff_residual = (
            0.45 * (1.0 - trend_strength)
            + 0.30 * low_vol
            + 0.20 * normal_vol
            - 0.50 * high_vol
            - 0.20 * trend_strength
        )

        return {
            "trend": aff_trend.clip(lower=0.0),
            "mom": aff_mom.clip(lower=0.0),
            "breakout": aff_breakout.clip(lower=0.0),
            "residual": aff_residual.clip(lower=0.0),
        }

    def _normalize_weights(self, affinities: Dict[str, pd.Series]) -> Dict[str, pd.Series]:
        stack = pd.concat(affinities, axis=1)
        total = stack.sum(axis=1)
        active = total > 1e-6
        weights = stack.div(total.where(active, np.nan), axis=0).fillna(0.0)

        for col in weights.columns:
            mask = (affinities[col] > 0) & active
            weights.loc[mask, col] = weights.loc[mask, col].clip(lower=self.min_weight)

        row_sum = weights.sum(axis=1)
        weights = weights.div(row_sum.where(row_sum > 0, np.nan), axis=0).fillna(0.0)
        return {name: weights[name] for name in affinities}

    def generate_signals(self, data: pd.DataFrame) -> pd.Series:
        close = data["close"]

        trend = trend_regime(close, slow=100, fast=20)
        vol = volatility_regime(close)
        risk = risk_on_off(close)
        regime_exposure = combine_regimes(trend, vol, risk)

        affinities = self._sleeve_affinities(close, trend, vol, risk)
        weights = self._normalize_weights(affinities)

        sig_trend = self.trend.generate_signals(data)
        sig_mom = self.mom.generate_signals(data)
        sig_breakout = self.breakout.generate_signals(data)
        sig_residual = self.residual.generate_signals(data)

        combined = (
            weights["trend"] * sig_trend
            + weights["mom"] * sig_mom
            + weights["breakout"] * sig_breakout
            + weights["residual"] * sig_residual
        )

        gate = regime_exposure.clip(lower=0.0)
        gate = gate.where(gate >= self.cash_gate, 0.0)
        combined = combined * gate

        final = vol_target_weights(
            combined,
            close,
            target_vol=self.target_vol,
            vol_window=20,
            max_leverage=self.max_leverage,
        )
        final = apply_exposure_cap(final, max_gross=self.max_leverage)
        return final

    def diagnose(self, data: pd.DataFrame) -> pd.DataFrame:
        close = data["close"]
        trend = trend_regime(close)
        vol = volatility_regime(close)
        risk = risk_on_off(close)
        affinities = self._sleeve_affinities(close, trend, vol, risk)
        weights = self._normalize_weights(affinities)

        return pd.DataFrame(
            {
                "trend_regime": trend,
                "vol_regime": vol,
                "risk_regime": risk,
                "w_trend": weights["trend"],
                "w_mom": weights["mom"],
                "w_breakout": weights["breakout"],
                "w_residual": weights["residual"],
            },
            index=data.index,
        )
