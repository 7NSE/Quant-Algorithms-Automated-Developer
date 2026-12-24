"""
Adaptive Regime Ensemble v2

Meta-strategy that soft-allocates capital across a diversified set of
high-quality sleeves according to the current market regime.

Upgrades over v1
----------------
- Includes new high-conviction edges (Kalman trend, VRP, meta-label, residual hybrid)
- Asymmetric vol targeting at portfolio level
- Explicit crash-protection sleeve that activates under stress
- Soft cash gate + gross exposure cap
- Fully vectorized affinity + weighting
"""

from __future__ import annotations

from typing import Dict, Optional, List
import numpy as np
import pandas as pd

from .base import Strategy
from .advanced import (
    TrendFollowingVolTarget,
    MultiFactorMomentum,
    BreakoutWithFilter,
    ResidualMeanReversion,
)
from .crazy_edge import (
    AdaptiveKalmanTrend,
    VolatilityRiskPremium,
    MetaLabelledTrend,
    ResidualMomentumHybrid,
    CrashProtectionOverlay,
    OrderFlowImbalance,
    FundingCarry,
)
from qaad.core.regime import (
    trend_regime,
    volatility_regime,
    risk_on_off,
    combine_regimes,
)
from qaad.core.position_sizing import (
    vol_target_weights,
    asymmetric_vol_target,
    apply_exposure_cap,
)


class AdaptiveRegimeEnsemble(Strategy):
    """
    Regime-aware soft ensemble of advanced + high-conviction strategies.
    """

    _soph_features = 8
    _has_regime = True
    _has_adaptive_sizing = True
    _has_meta_label = True
    _multi_horizon = True
    _has_stops = True

    name = "adaptive_regime_ensemble"

    def __init__(
        self,
        target_vol: float = 0.11,
        max_leverage: float = 1.8,
        min_weight: float = 0.03,
        cash_gate: float = 0.12,
        use_crazy: bool = True,
        **kwargs,
    ):
        super().__init__(**kwargs)
        self.target_vol = target_vol
        self.max_leverage = max_leverage
        self.min_weight = min_weight
        self.cash_gate = cash_gate
        self.use_crazy = use_crazy

        self.sleeves: Dict[str, Strategy] = {
            "trend": TrendFollowingVolTarget(fast=20, slow=100, target_vol=0.14, max_leverage=2.0),
            "mom": MultiFactorMomentum(target_vol=0.12),
            "breakout": BreakoutWithFilter(channel=55, exit_channel=20, target_vol=0.15),
            "residual": ResidualMeanReversion(trend_window=100, entry_z=1.5, target_vol=0.09),
        }

        if use_crazy:
            self.sleeves.update({
                "kalman": AdaptiveKalmanTrend(target_vol=0.13, max_leverage=1.8),
                "vrp": VolatilityRiskPremium(target_vol=0.10, max_leverage=1.4),
                "meta": MetaLabelledTrend(target_vol=0.11, max_leverage=1.6),
                "hybrid": ResidualMomentumHybrid(target_vol=0.09, max_leverage=1.3),
                "flow": OrderFlowImbalance(target_vol=0.10, max_leverage=1.5),
                "funding": FundingCarry(target_vol=0.08, max_leverage=1.2),
            })

        self.crash = CrashProtectionOverlay(target_vol=0.07, max_leverage=1.0)

    def _affinities(
        self,
        close: pd.Series,
        trend: pd.Series,
        vol: pd.Series,
        risk: pd.Series,
    ) -> Dict[str, pd.Series]:
        t_abs = trend.abs()
        high_vol = (vol > 0).astype(float)
        low_vol = (vol < 0).astype(float)
        normal_vol = (vol == 0).astype(float)
        risk_on = (risk > 0).astype(float)
        risk_off = (risk < 0).astype(float)
        uptrend = (trend > 0).astype(float)

        aff = {}
        aff["trend"] = (
            0.50 * t_abs + 0.25 * normal_vol + 0.20 * low_vol
            + 0.25 * risk_on - 0.45 * high_vol - 0.30 * risk_off
        )
        aff["mom"] = (
            0.40 * t_abs + 0.20 * normal_vol + 0.15 * low_vol
            + 0.20 * risk_on - 0.30 * high_vol - 0.25 * risk_off
        )
        aff["breakout"] = (
            0.35 * t_abs + 0.30 * high_vol + 0.20 * uptrend
            - 0.20 * low_vol - 0.25 * risk_off
        )
        aff["residual"] = (
            0.45 * low_vol + 0.25 * normal_vol + 0.20 * (1 - t_abs)
            - 0.40 * high_vol - 0.15 * risk_off
        )

        if self.use_crazy:
            aff["kalman"] = (
                0.45 * t_abs + 0.25 * normal_vol + 0.20 * risk_on
                - 0.35 * high_vol - 0.25 * risk_off
            )
            aff["vrp"] = (
                0.40 * low_vol + 0.25 * normal_vol + 0.20 * risk_on
                - 0.50 * high_vol - 0.40 * risk_off
            )
            aff["meta"] = (
                0.40 * t_abs + 0.25 * normal_vol + 0.20 * risk_on
                - 0.30 * high_vol - 0.20 * risk_off
            )
            aff["hybrid"] = (
                0.35 * low_vol + 0.25 * normal_vol + 0.20 * (1 - t_abs)
                - 0.35 * high_vol
            )
            aff["flow"] = (
                0.30 * normal_vol + 0.25 * high_vol + 0.15 * t_abs
                - 0.20 * risk_off
            )
            aff["funding"] = (
                0.35 * high_vol + 0.25 * normal_vol + 0.15 * risk_on
                - 0.30 * low_vol
            )

        return aff

    def generate_signals(self, data: pd.DataFrame) -> pd.Series:
        close = data["close"]
        trend = trend_regime(close)
        vol = volatility_regime(close)
        risk = risk_on_off(close)

        sleeve_signals = {}
        for name, strat in self.sleeves.items():
            try:
                sleeve_signals[name] = strat.generate_signals(data).fillna(0.0)
            except Exception:
                sleeve_signals[name] = pd.Series(0.0, index=data.index)

        crash_sig = self.crash.generate_signals(data).fillna(0.0)

        aff = self._affinities(close, trend, vol, risk)
        names = list(sleeve_signals.keys())
        aff_df = pd.DataFrame({n: aff.get(n, 0.0) for n in names}, index=data.index)
        aff_pos = (aff_df - aff_df.min().min() + 0.05).clip(lower=0.05)
        weights = aff_pos.div(aff_pos.sum(axis=1), axis=0)
        weights = weights.clip(lower=self.min_weight)
        weights = weights.div(weights.sum(axis=1), axis=0)

        combined = pd.Series(0.0, index=data.index)
        for n in names:
            combined = combined + weights[n] * sleeve_signals[n]

        stress = ((vol > 0) & (risk < 0)).astype(float)
        crash_w = 0.08 + 0.12 * stress
        combined = combined * (1.0 - crash_w) + crash_sig * crash_w

        exposure = combine_regimes(trend, vol, risk)
        combined = combined * exposure

        sized = asymmetric_vol_target(
            combined, close,
            target_vol=self.target_vol,
            max_leverage=self.max_leverage,
        )
        sized = apply_exposure_cap(sized, max_gross=self.max_leverage)
        sized = sized.where(sized.abs() >= self.cash_gate, 0.0)

        return sized
