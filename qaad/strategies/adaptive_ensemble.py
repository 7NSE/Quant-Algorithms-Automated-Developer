"""
Adaptive Regime Ensemble v2

Meta-strategy that soft-allocates capital across advanced + high-conviction
sleeves according to the current market regime, with a dedicated crash
protection overlay and asymmetric volatility targeting.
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
from .crazy_edge import (
    AdaptiveKalmanTrend,
    VolatilityRiskPremium,
    MetaLabelledTrend,
    OrderFlowImbalance,
    FundingCarry,
    ResidualMomentumHybrid,
    CrashProtectionOverlay,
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
    drawdown_scaler,
)


class AdaptiveRegimeEnsemble(Strategy):
    """
    Regime-aware soft ensemble of advanced + high-conviction edges
    with crash overlay and asymmetric vol targeting.
    """

    name = "adaptive_regime_ensemble_v2"
    _soph_features = 9
    _has_regime = True
    _has_adaptive_sizing = True
    _has_stops = True
    _has_meta_label = True
    _multi_horizon = True

    def __init__(
        self,
        target_vol: float = 0.11,
        max_leverage: float = 1.8,
        min_weight: float = 0.04,
        cash_gate: float = 0.12,
        use_crazy: bool = True,
        crash_weight: float = 0.18,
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
        self.use_crazy = use_crazy
        self.crash_weight = crash_weight

        self.trend = TrendFollowingVolTarget(
            **(trend_kwargs or {"fast": 20, "slow": 100, "target_vol": 0.13, "max_leverage": 2.0})
        )
        self.mom = MultiFactorMomentum(
            **(mom_kwargs or {"target_vol": 0.11})
        )
        self.breakout = BreakoutWithFilter(
            **(breakout_kwargs or {"channel": 55, "exit_channel": 20, "target_vol": 0.14})
        )
        self.residual = ResidualMeanReversion(
            **(residual_kwargs or {"trend_window": 100, "entry_z": 1.4, "target_vol": 0.09})
        )

        self.kalman = AdaptiveKalmanTrend(target_vol=0.12, max_leverage=1.9)
        self.vrp = VolatilityRiskPremium(target_vol=0.09, max_leverage=1.4)
        self.meta = MetaLabelledTrend(target_vol=0.11, max_leverage=1.7)
        self.flow = OrderFlowImbalance(target_vol=0.10, max_leverage=1.6)
        self.funding = FundingCarry(target_vol=0.08, max_leverage=1.3)
        self.hybrid = ResidualMomentumHybrid(target_vol=0.10, max_leverage=1.5)
        self.crash = CrashProtectionOverlay(target_vol=0.07, max_leverage=1.0)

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

        aff = {}

        aff["trend"] = (
            0.50 * trend_strength
            + 0.25 * normal_vol
            + 0.15 * low_vol
            + 0.20 * risk_on
            - 0.35 * high_vol
            - 0.25 * risk_off
        ).clip(lower=0.0)

        aff["mom"] = (
            0.35 * trend_strength
            + 0.25 * normal_vol
            + 0.20 * risk_on
            + 0.15 * (1.0 - trend_strength)
            - 0.30 * high_vol
        ).clip(lower=0.0)

        aff["breakout"] = (
            0.40 * high_vol
            + 0.30 * trend_strength
            + 0.15 * risk_on
            - 0.35 * low_vol
            - 0.20 * risk_off
        ).clip(lower=0.0)

        aff["residual"] = (
            0.40 * (1.0 - trend_strength)
            + 0.30 * low_vol
            + 0.20 * normal_vol
            - 0.45 * high_vol
            - 0.15 * trend_strength
        ).clip(lower=0.0)

        if self.use_crazy:
            aff["kalman"] = (
                0.45 * trend_strength
                + 0.20 * normal_vol
                + 0.15 * low_vol
                + 0.15 * risk_on
                - 0.25 * high_vol
            ).clip(lower=0.0)

            aff["vrp"] = (
                0.40 * high_vol
                + 0.25 * (1.0 - trend_strength)
                + 0.15 * normal_vol
                - 0.20 * risk_off
            ).clip(lower=0.0)

            aff["meta"] = (
                0.40 * trend_strength
                + 0.25 * normal_vol
                + 0.20 * risk_on
                - 0.25 * high_vol
            ).clip(lower=0.0)

            aff["flow"] = (
                0.35 * high_vol
                + 0.25 * normal_vol
                + 0.15 * risk_on
                + 0.15 * (1.0 - trend_strength)
            ).clip(lower=0.0)

            aff["funding"] = (
                0.30 * high_vol
                + 0.25 * (1.0 - trend_strength)
                + 0.20 * risk_on
                - 0.15 * low_vol
            ).clip(lower=0.0)

            aff["hybrid"] = (
                0.35 * (1.0 - trend_strength)
                + 0.25 * low_vol
                + 0.20 * normal_vol
                + 0.10 * trend_strength
                - 0.30 * high_vol
            ).clip(lower=0.0)

        return aff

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

        sigs = {
            "trend": self.trend.generate_signals(data),
            "mom": self.mom.generate_signals(data),
            "breakout": self.breakout.generate_signals(data),
            "residual": self.residual.generate_signals(data),
        }

        if self.use_crazy:
            sigs["kalman"] = self.kalman.generate_signals(data)
            sigs["vrp"] = self.vrp.generate_signals(data)
            sigs["meta"] = self.meta.generate_signals(data)
            sigs["flow"] = self.flow.generate_signals(data)
            sigs["funding"] = self.funding.generate_signals(data)
            sigs["hybrid"] = self.hybrid.generate_signals(data)

        combined = pd.Series(0.0, index=data.index)
        for name, sig in sigs.items():
            if name in weights:
                combined = combined + weights[name] * sig

        crash_sig = self.crash.generate_signals(data)
        combined = combined * (1.0 - self.crash_weight) + crash_sig * self.crash_weight

        gate = regime_exposure.clip(lower=0.0)
        gate = gate.where(gate >= self.cash_gate, gate * 0.35)
        combined = combined * gate

        final = asymmetric_vol_target(
            combined,
            close,
            target_vol=self.target_vol,
            vol_window=20,
            max_leverage=self.max_leverage,
            calm_boost=1.30,
            stress_cut=0.50,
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

        cols = {
            "trend_regime": trend,
            "vol_regime": vol,
            "risk_regime": risk,
        }
        for k, w in weights.items():
            cols[f"w_{k}"] = w
        return pd.DataFrame(cols, index=data.index)

    def _default_sophistication(self) -> Dict[str, float]:
        return {
            "num_features": float(self._soph_features),
            "has_regime_filter": 1.0,
            "adaptive_sizing": 1.0,
            "multi_timeframe": 1.0,
            "ml_component": 1.0 if self.use_crazy else 0.0,
            "risk_parity_or_vol_target": 1.0,
            "has_stops": 1.0,
            "meta_label": 1.0 if self.use_crazy else 0.0,
            "multi_horizon": 1.0,
        }
