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
    trend_strength,
    volatility_score,
    risk_score,
    panic_gate,
)
from qaad.core.position_sizing import (
    vol_target_weights,
    apply_exposure_cap,
    smooth_signal,
    apply_rebalance_deadband,
)
from qaad.core.features import realised_vol_close, momentum, efficiency_ratio


class AdaptiveRegimeEnsemble(Strategy):
    name = "adaptive_regime_ensemble"

    def __init__(
        self,
        target_vol: float = 0.12,
        max_leverage: float = 1.8,
        min_weight: float = 0.05,
        cash_gate: float = 0.15,
        use_online_affinities: bool = False,
        use_adaptive_weights: bool = True,
        adaptive_window: int = 126,
        smooth_span: int = 3,
        rebalance_deadband: float = 0.05,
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
        self.use_adaptive_weights = use_adaptive_weights
        self.adaptive_window = adaptive_window
        self.smooth_span = smooth_span
        self.rebalance_deadband = rebalance_deadband
        self.online_min_train = online_min_train
        self.online_refit_every = online_refit_every

        self.trend = TrendFollowingVolTarget(
            **(trend_kwargs or {"fast": 16, "slow": 72, "target_vol": 0.12, "max_leverage": 1.8, "rebalance_deadband": 0.0})
        )
        self.mom = MultiFactorMomentum(
            **(mom_kwargs or {"horizons": (15, 45, 90), "target_vol": 0.12, "rebalance_deadband": 0.0})
        )
        self.breakout = BreakoutWithFilter(
            **(breakout_kwargs or {"channel": 40, "exit_channel": 16, "target_vol": 0.12, "rebalance_deadband": 0.0})
        )
        self.residual = ResidualMeanReversion(
            **(residual_kwargs or {"trend_window": 80, "z_window": 40, "entry_z": 1.75, "target_vol": 0.10, "rebalance_deadband": 0.0})
        )

    def _sleeve_affinities(self, close, trend, vol, risk):
        er = efficiency_ratio(close, window=20)
        trending = (er > 0.30).astype(float)
        choppy = (1.0 - er).clip(0.0, 1.0)

        a_trend = (0.55 + 0.45 * er).clip(0.25, 1.0)
        a_trend = a_trend * np.where(trend == 0, 0.70, 1.0)
        a_trend = a_trend * np.where(vol > 0, 0.75, 1.0)

        a_mom = (0.65 + 0.35 * er).clip(0.35, 1.0)
        a_mom = a_mom * np.where(vol > 0, 0.80, 1.0)

        a_break = (0.40 + 0.60 * trending).clip(0.25, 1.0)
        a_break = a_break * np.where(trend == 0, 0.65, 1.0)

        # Residual mean reversion receives weight primarily in low-efficiency calm chop.
        a_resid = (0.15 + 0.55 * choppy).clip(0.10, 0.75)
        a_resid = a_resid * np.where(vol > 0, 0.25, 1.0)
        a_resid = a_resid * np.where(trend != 0, 0.50, 1.0)

        return {
            "trend": pd.Series(a_trend, index=close.index, dtype=float).clip(0.0, 1.0),
            "mom": pd.Series(a_mom, index=close.index, dtype=float).clip(0.0, 1.0),
            "breakout": pd.Series(a_break, index=close.index, dtype=float).clip(0.0, 1.0),
            "residual": pd.Series(a_resid, index=close.index, dtype=float).clip(0.0, 1.0),
        }

    def _causal_performance_tilts(
        self,
        close: pd.Series,
        sleeve_signals: Dict[str, pd.Series],
    ) -> Dict[str, pd.Series]:
        """Strictly causal trailing risk-adjusted tilt per sleeve."""
        asset_ret = close.pct_change().replace([np.inf, -np.inf], np.nan).fillna(0.0)
        tilts: Dict[str, pd.Series] = {}
        w = max(40, int(self.adaptive_window))
        for name, sig in sleeve_signals.items():
            # Lagged position realized on bar t uses only signal through t-1.
            pos = sig.shift(1).fillna(0.0)
            strat_ret = pos * asset_ret
            mu = strat_ret.rolling(w, min_periods=max(20, w // 3)).mean()
            sd = strat_ret.rolling(w, min_periods=max(20, w // 3)).std().replace(0, np.nan)
            roll_sh = ((mu / sd) * np.sqrt(252.0)).replace([np.inf, -np.inf], np.nan).fillna(0.0).clip(-2.0, 2.5)
            # Soft positive multiplier in [0.4, 1.6] shifted smoothly by sigmoid.
            tilt = 0.4 + 1.2 / (1.0 + np.exp(-1.1 * roll_sh))
            tilts[name] = tilt.ewm(span=10, adjust=False).mean().clip(0.4, 1.6)
        return tilts

    def _regime_feature_matrix(self, close):
        feats = pd.DataFrame(index=close.index)
        feats["trend_str"] = trend_strength(close)
        feats["vol_score"] = volatility_score(close)
        feats["risk_score"] = risk_score(close)
        feats["vol_20"] = realised_vol_close(close, 20)
        feats["mom_20"] = momentum(close, 20)
        feats["mom_60"] = momentum(close, 60)
        feats["er_20"] = efficiency_ratio(close, 20)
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
            train_end = max(0, i - 1)
            if i - last_fit >= self.online_refit_every or model is None:
                mask = active[:train_end]
                if mask.sum() < 40:
                    continue
                y_train = labels[:train_end][mask]
                if len(np.unique(y_train)) < 2:
                    continue
                model = LogisticRegression(max_iter=250, C=0.8, solver="lbfgs")
                try:
                    model.fit(X[:train_end][mask], y_train)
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

    def _compute_sleeve_data(self, data: pd.DataFrame):
        close = data["close"].astype(float)
        trend = trend_regime(close, slow=72, fast=16)
        vol = volatility_regime(close)
        risk = risk_on_off(close)
        sleeve_signals = {
            "trend": self.trend.generate_signals(data),
            "mom": self.mom.generate_signals(data),
            "breakout": self.breakout.generate_signals(data),
            "residual": self.residual.generate_signals(data),
        }

        if self.use_online_affinities:
            affinities = self._online_affinities(data, sleeve_signals)
        else:
            affinities = self._sleeve_affinities(close, trend, vol, risk)

        if self.use_adaptive_weights:
            tilts = self._causal_performance_tilts(close, sleeve_signals)
            affinities = {k: affinities[k] * tilts[k] for k in affinities}

        weights = self._normalize_weights(affinities)
        # Smooth sleeve weights gently to prevent daily allocation churn.
        weights = {k: w.ewm(span=5, adjust=False).mean() for k, w in weights.items()}
        w_sum = sum(weights.values()).replace(0, np.nan)
        weights = {k: (w / w_sum).fillna(0.0) for k, w in weights.items()}
        return trend, vol, risk, sleeve_signals, weights

    def generate_signals(self, data: pd.DataFrame) -> pd.Series:
        close = data["close"].astype(float)
        _, _, _, sleeve_signals, weights = self._compute_sleeve_data(data)

        # Convert sleeves to unit-conviction directional views before portfolio-level vol targeting.
        sleeve_tvols = {
            "trend": max(getattr(self.trend, "target_vol", 0.12), 0.04),
            "mom": max(getattr(self.mom, "target_vol", 0.12), 0.04),
            "breakout": max(getattr(self.breakout, "target_vol", 0.12), 0.04),
            "residual": max(getattr(self.residual, "target_vol", 0.10), 0.04),
        }
        scale_unit = 0.12
        combined_unit = sum(
            weights[name] * (sleeve_signals[name] * (scale_unit / sleeve_tvols[name]))
            for name in ("trend", "mom", "breakout", "residual")
        )
        # Convert combined leveraged view back to directional conviction [-1, 1] using realized vol.
        r_vol = (close.pct_change().ewm(span=20, adjust=False, min_periods=10).std() * np.sqrt(252.0)).clip(lower=0.04)
        combined_dir = (combined_unit * (r_vol / scale_unit)).clip(-1.25, 1.25)

        er = efficiency_ratio(close, window=20)
        gate = (0.55 + 0.45 * er).clip(0.0, 1.0) * panic_gate(close)
        gate = gate.where(gate >= self.cash_gate, 0.0)
        gated_dir = combined_dir * gate

        final = vol_target_weights(
            gated_dir,
            close,
            target_vol=self.target_vol,
            vol_window=20,
            max_leverage=self.max_leverage,
            use_ewma=True,
        )
        capped = apply_exposure_cap(final, max_gross=self.max_leverage)
        return apply_rebalance_deadband(
            smooth_signal(capped, self.smooth_span),
            min_change=self.rebalance_deadband,
        )

    def diagnose(self, data: pd.DataFrame) -> pd.DataFrame:
        trend, vol, risk, _, weights = self._compute_sleeve_data(data)
        return pd.DataFrame(
            {
                "trend_regime": trend, "vol_regime": vol, "risk_regime": risk,
                "w_trend": weights["trend"], "w_mom": weights["mom"],
                "w_breakout": weights["breakout"], "w_residual": weights["residual"],
            },
            index=data.index,
        )
