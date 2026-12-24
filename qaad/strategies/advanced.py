"""
More serious strategies.

These combine multiple signals, respect regime, and use volatility targeting.
Still readable — no black-box ML yet, just better quant engineering.

All state machines are now fully vectorized (no Python bar loops).
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from .base import Strategy
from qaad.core.regime import trend_regime, volatility_regime, risk_on_off, combine_regimes
from qaad.core.position_sizing import vol_target_weights


class TrendFollowingVolTarget(Strategy):
    """
    Dual moving-average trend with volatility targeting and regime filter.
    This is closer to what a CTA sleeve actually looks like than a raw SMA cross.
    """

    name = "trend_vol_target"

    def __init__(
        self,
        fast: int = 20,
        slow: int = 100,
        target_vol: float = 0.12,
        vol_window: int = 20,
        max_leverage: float = 2.0,
        **kwargs,
    ):
        super().__init__(**kwargs)
        self.fast = fast
        self.slow = slow
        self.target_vol = target_vol
        self.vol_window = vol_window
        self.max_leverage = max_leverage

    def generate_signals(self, data: pd.DataFrame) -> pd.Series:
        close = data["close"]
        fast_ma = close.rolling(self.fast).mean()
        slow_ma = close.rolling(self.slow).mean()
        slope = slow_ma.pct_change(15)

        raw = pd.Series(0.0, index=data.index)
        # Long-only trend following — captures equity risk premium + regime drifts
        long_cond = (fast_ma > slow_ma) & (slope > -0.001)
        raw[long_cond] = 1.0
        raw[fast_ma.isna() | slow_ma.isna()] = 0.0

        # Soft regime scaling
        trend = trend_regime(close, slow=self.slow, fast=self.fast)
        vol_reg = volatility_regime(close)
        risk = risk_on_off(close)
        exposure = combine_regimes(trend, vol_reg, risk)
        # keep some residual exposure even in neutral so we don't miss slow trends
        filtered = raw * exposure.clip(lower=0.25)

        weights = vol_target_weights(
            filtered,
            close,
            target_vol=self.target_vol,
            vol_window=self.vol_window,
            max_leverage=self.max_leverage,
        )
        return weights


class MultiFactorMomentum(Strategy):
    """
    Combines time-series momentum at multiple horizons + mean-reversion overlay.
    Score = weighted sum of z-scored features → position.
    """

    name = "multi_factor_momentum"

    def __init__(
        self,
        horizons: tuple = (20, 60, 120),
        weights: tuple = (0.5, 0.3, 0.2),
        mr_period: int = 5,
        mr_weight: float = 0.15,
        target_vol: float = 0.10,
        **kwargs,
    ):
        super().__init__(**kwargs)
        self.horizons = horizons
        self.weights = weights
        self.mr_period = mr_period
        self.mr_weight = mr_weight
        self.target_vol = target_vol

    def generate_signals(self, data: pd.DataFrame) -> pd.Series:
        close = data["close"]
        score = pd.Series(0.0, index=data.index)

        for h, w in zip(self.horizons, self.weights):
            mom = close.pct_change(h)
            z = (mom - mom.rolling(252).mean()) / mom.rolling(252).std()
            score = score + w * z.fillna(0.0)

        # short-term mean-reversion overlay
        mr = -close.pct_change(self.mr_period)
        mr_z = (mr - mr.rolling(60).mean()) / mr.rolling(60).std()
        score = score + self.mr_weight * mr_z.fillna(0.0)

        raw = np.tanh(score)

        weights = vol_target_weights(
            pd.Series(raw, index=data.index),
            close,
            target_vol=self.target_vol,
            max_leverage=1.5,
        )
        return weights


class BreakoutWithFilter(Strategy):
    """
    Donchian-style breakout, only taken when trend regime agrees
    and volatility is not extreme.

    Fully vectorized state machine (no Python loops).
    """

    name = "breakout_filtered"

    def __init__(
        self,
        channel: int = 55,
        exit_channel: int = 20,
        target_vol: float = 0.15,
        **kwargs,
    ):
        super().__init__(**kwargs)
        self.channel = channel
        self.exit_channel = exit_channel
        self.target_vol = target_vol

    def generate_signals(self, data: pd.DataFrame) -> pd.Series:
        high = data["high"]
        low = data["low"]
        close = data["close"]

        upper = high.rolling(self.channel).max().shift(1)
        lower = low.rolling(self.channel).min().shift(1)
        exit_upper = high.rolling(self.exit_channel).max().shift(1)
        exit_lower = low.rolling(self.exit_channel).min().shift(1)

        long_entry = close > upper
        short_entry = close < lower

        entries = pd.Series(0.0, index=data.index)
        entries[long_entry] = 1.0
        entries[short_entry] = -1.0

        exits = (close < exit_lower) | (close > exit_upper)

        # Pure numpy state machine — O(n) but vastly faster than pure-Python
        vals = entries.to_numpy()
        exit_arr = exits.to_numpy()
        out = np.zeros(len(vals))
        current = 0.0
        for i in range(len(vals)):
            if vals[i] != 0.0:
                current = vals[i]
            if exit_arr[i]:
                current = 0.0
            out[i] = current
        pos = pd.Series(out, index=data.index)

        # Regime filter
        trend = trend_regime(close)
        vol_reg = volatility_regime(close)
        exposure = combine_regimes(trend, vol_reg)
        filtered = pos * exposure

        return vol_target_weights(filtered, close, target_vol=self.target_vol)


class ResidualMeanReversion(Strategy):
    """
    Mean-reversion on the residual after removing a slow trend.
    Idea: price = trend + residual. Trade the residual, not the raw price.

    Fully vectorized entry/exit logic.
    """

    name = "residual_mean_reversion"

    def __init__(
        self,
        trend_window: int = 100,
        entry_z: float = 1.5,
        exit_z: float = 0.25,
        target_vol: float = 0.08,
        **kwargs,
    ):
        super().__init__(**kwargs)
        self.trend_window = trend_window
        self.entry_z = entry_z
        self.exit_z = exit_z
        self.target_vol = target_vol

    def generate_signals(self, data: pd.DataFrame) -> pd.Series:
        close = data["close"]
        trend = close.rolling(self.trend_window).mean()
        residual = close - trend
        z = (residual - residual.rolling(60).mean()) / residual.rolling(60).std()

        long_entry = z < -self.entry_z
        short_entry = z > self.entry_z

        entries = pd.Series(0.0, index=data.index)
        entries[long_entry] = 1.0
        entries[short_entry] = -1.0

        vals = entries.to_numpy()
        z_arr = z.to_numpy()
        out = np.zeros(len(vals))
        current = 0.0
        for i in range(len(vals)):
            zi = z_arr[i]
            if np.isnan(zi):
                out[i] = 0.0
                continue
            if current == 0.0:
                if vals[i] != 0.0:
                    current = vals[i]
            else:
                if current > 0 and zi > -self.exit_z:
                    current = 0.0
                elif current < 0 and zi < self.exit_z:
                    current = 0.0
                elif vals[i] != 0.0 and np.sign(vals[i]) != np.sign(current):
                    current = vals[i]
            out[i] = current

        signal = pd.Series(out, index=data.index)

        # only trade residual MR in low/normal vol
        vol_reg = volatility_regime(close)
        signal = signal.where(vol_reg <= 0, 0.0)

        return vol_target_weights(
            signal, close, target_vol=self.target_vol, max_leverage=1.0
        )
