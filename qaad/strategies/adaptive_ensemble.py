"""
Adaptive Regime Ensemble

Meta-strategy that soft-allocates capital across the four advanced sleeves
according to the current market regime.

Hand-crafted affinities by default; optional online logistic affinities.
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
    trend_strength,
    volatility_score,
    risk_score,
    panic_gate,
)
from qaad.core.position_sizing import vol_target_weights, apply_exposure_cap
from qaad.core.features import realised_vol_close, momentum


class AdaptiveRegimeEnsemble(Strategy):
    name = "adaptive_regime_ensemble"

    def __init__(
        self,
        target_vol: float = 0.11,
        max_leverage: float = 1.8,
        min_weight: float = 0.05,
        cash_gate: float = 0.15,
        use_online_affinities: bool = False,
        online_min_train: int = 150,
        online_refit_every: int = 25,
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
        self.use_online_affinities = use_online_affinities
        self.online_min_train = online_min_train
        self.online_refit_every = online_refit_every

        self.trend = TrendFollowingVolTarget(
            **(trend_kwargs or {"fast": 20, "slow": 100, "target_vol": 0.14, "max_leverage": 2.0})
        )
        self.mom = MultiFactorMomentum(**(mom_kwargs or {"target_vol": 0.12}))
        self.breakout = BreakoutWithFilter(
            **(breakout_kwargs or {"channel": 55, "exit_channel": 20, "target_vol": 0.16})
        )
        self.residual = ResidualMeanReversion(
            **(residual_kwargs or {"trend_window": 100, "entry_z": 1.5, "target_vol": 0.09})
        )

    def _sleeve_affinities(self, close, trend, vol, risk):
        ones = pd.Series(1.0, index=close.index)
        a_trend = ones.copy()
        a_trend[trend == 0] *= 0.45
        a_trend[trend < 0] *= 0.55
        a_trend[vol > 0] *= 0.50
        a_trend[risk < 0] *= 0.60
        a_mom = ones.copy()
        a_mom[risk < 0] *= 0.40
        a_mom[trend == 0] *= 0.70
        a_mom[vol > 0] *= 0.65
        a_break = ones.copy()
        a_break[vol <= 0] *= 0.40
        a_break[trend == 0] *= 0.55
        a_break[risk < 0] *= 0.50
        a_resid = ones.copy()
        a_resid[vol > 0] *= 0.25
        a_resid[trend != 0] *= 0.45
        a_resid[risk < 0] *= 0.70
        return {
            "trend": a_trend.clip(0.0, 1.0),
            "mom": a_mom.clip(0.0, 1.0),
            "breakout": a_break.clip(0.0, 1.0),
            "residual": a_resid.clip(0.0, 1.0),
        }

    def _regime_feature_matrix(self, close):
        feats = pd.DataFrame(index=close.index)
        feats["trend_str"] = trend_strength(close)
        feats["vol_score"] = volatility_score(close)
        feats["risk_score"] = risk_score(close)
        feats["vol_20"] = realised_vol_close(close, 20)
        feats["mom_20"] = momentum(close, 20)
        feats["mom_60"] = momentum(close, 60)
        feats["panic"] = panic_gate(close)
        return feats.fillna(0.0)

    def _online_affinities(self, data, sleeve_signals):
        close = data["close"]
        try:
            from sklearn.linear_model import LogisticRegression
        except ImportError:
            return self._sleeve_affinities(
                close, trend_regime(close), volatility_regime(close), risk_on_off(close)
            )

        feats = self._regime_feature_matrix(close)
        ret = close.pct_change().shift(-1).fillna(0.0)
        sleeve_names = list(sleeve_signals.keys())
        pnl = pd.DataFrame(
            {n: sleeve_signals[n].fillna(0.0) * ret for n in sleeve_names}, index=close.index
        )
        labels = pnl.values.argmax(axis=1)
        active = (pnl.abs().sum(axis=1) > 1e-12).values
        X = feats.values
        n = len(close)
        proba = np.full((n, len(sleeve_names)), 1.0 / len(sleeve_names))
        model = None
        last_fit = -self.online_refit_every

        for i in range(self.online_min_train, n):
            if i - last_fit >= self.online_refit_every or model is None:
                mask = active[:i]
                if mask.sum() < 40:
                    continue
                y_train = labels[:i][mask]
                if len(np.unique(y_train)) < 2:
                    continue
                model = LogisticRegression(max_iter=250, C=0.8, solver="lbfgs", multi_class="auto")
                try:
                    model.fit(X[:i][mask], y_train)
                    last_fit = i
                except Exception:
                    continue
            if model is None:
                continue
            try:
                p = model.predict_proba(X[i : i + 1])[0]
                row = np.full(len(sleeve_names), 1e-3)
                for cls_idx, cls in enumerate(model.classes_):
                    row[int(cls)] = p[cls_idx]
                proba[i] = row / row.sum()
            except Exception:
                continue

        return {
            name: pd.Series(proba[:, j], index=close.index)
            for j, name in enumerate(sleeve_names)
        }

    def _normalize_weights(self, affinities):
        stack = pd.DataFrame(affinities)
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

        sig_trend = self.trend.generate_signals(data)
        sig_mom = self.mom.generate_signals(data)
        sig_breakout = self.breakout.generate_signals(data)
        sig_residual = self.residual.generate_signals(data)
        sleeve_signals = {
            "trend": sig_trend, "mom": sig_mom,
            "breakout": sig_breakout, "residual": sig_residual,
        }

        if self.use_online_affinities:
            affinities = self._online_affinities(data, sleeve_signals)
        else:
            affinities = self._sleeve_affinities(close, trend, vol, risk)

        weights = self._normalize_weights(affinities)
        combined = (
            weights["trend"] * sig_trend
            + weights["mom"] * sig_mom
            + weights["breakout"] * sig_breakout
            + weights["residual"] * sig_residual
        )

        gate = regime_exposure.clip(lower=0.0)
        gate = gate.where(gate >= self.cash_gate, 0.0)
        gate = gate * panic_gate(close)
        combined = combined * gate

        final = vol_target_weights(
            combined, close,
            target_vol=self.target_vol, vol_window=20, max_leverage=self.max_leverage,
        )
        return apply_exposure_cap(final, max_gross=self.max_leverage)

    def diagnose(self, data: pd.DataFrame) -> pd.DataFrame:
        close = data["close"]
        trend = trend_regime(close)
        vol = volatility_regime(close)
        risk = risk_on_off(close)
        sig_trend = self.trend.generate_signals(data)
        sig_mom = self.mom.generate_signals(data)
        sig_breakout = self.breakout.generate_signals(data)
        sig_residual = self.residual.generate_signals(data)
        sleeve_signals = {
            "trend": sig_trend, "mom": sig_mom,
            "breakout": sig_breakout, "residual": sig_residual,
        }
        if self.use_online_affinities:
            affinities = self._online_affinities(data, sleeve_signals)
        else:
            affinities = self._sleeve_affinities(close, trend, vol, risk)
        weights = self._normalize_weights(affinities)
        return pd.DataFrame(
            {
                "trend_regime": trend, "vol_regime": vol, "risk_regime": risk,
                "w_trend": weights["trend"], "w_mom": weights["mom"],
                "w_breakout": weights["breakout"], "w_residual": weights["residual"],
            },
            index=data.index,
        )
