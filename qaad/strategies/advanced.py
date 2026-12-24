"""
More serious strategies.

These combine multiple signals, respect regime, and use volatility targeting.
Feature engineering from qaad.core.features is used for residual momentum,
acceleration, and richer vol estimates.
All state machines are fully vectorized.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from .base import Strategy
from qaad.core.regime import (
    trend_regime,
    volatility_regime,
    risk_on_off,
    combine_regimes,
    soft_exposure,
    panic_gate,
)
from qaad.core.position_sizing import vol_target_weights
from qaad.core.features import (
    momentum,
    residual_momentum,
    acceleration,
    rolling_zscore,
    relative_volume,
)


class TrendFollowingVolTarget(Strategy):
    name = "trend_vol_target"

    def __init__(
        self,
        fast: int = 20,
        slow: int = 100,
        target_vol: float = 0.12,
        vol_window: int = 20,
        max_leverage: float = 2.0,
        use_soft_regime: bool = False,
        **kwargs,
    ):
        super().__init__(**kwargs)
        self.fast = fast
        self.slow = slow
        self.target_vol = target_vol
        self.vol_window = vol_window
        self.max_leverage = max_leverage
        self.use_soft_regime = use_soft_regime

    def generate_signals(self, data: pd.DataFrame) -> pd.Series:
        close = data["close"]
        fast_ma = close.rolling(self.fast).mean()
        slow_ma = close.rolling(self.slow).mean()

        raw = pd.Series(0.0, index=data.index)
        raw[fast_ma > slow_ma] = 1.0
        raw[fast_ma < slow_ma] = -1.0
        raw[fast_ma.isna() | slow_ma.isna()] = 0.0

        if self.use_soft_regime:
            exposure = soft_exposure(close, slow=self.slow, fast=self.fast)
        else:
            trend = trend_regime(close, slow=self.slow, fast=self.fast)
            vol_reg = volatility_regime(close)
            risk = risk_on_off(close)
            panic = panic_gate(close)
            exposure = combine_regimes(trend, vol_reg, risk, panic)

        filtered = raw * exposure
        return vol_target_weights(
            filtered, close,
            target_vol=self.target_vol,
            vol_window=self.vol_window,
            max_leverage=self.max_leverage,
        )


class MultiFactorMomentum(Strategy):
    name = "multi_factor_momentum"

    def __init__(
        self,
        horizons: tuple = (20, 60, 120),
        weights: tuple = (0.40, 0.25, 0.15),
        resid_horizon: int = 60,
        resid_weight: float = 0.12,
        accel_short: int = 20,
        accel_long: int = 60,
        accel_weight: float = 0.08,
        mr_period: int = 5,
        mr_weight: float = 0.10,
        target_vol: float = 0.10,
        **kwargs,
    ):
        super().__init__(**kwargs)
        self.horizons = horizons
        self.weights = weights
        self.resid_horizon = resid_horizon
        self.resid_weight = resid_weight
        self.accel_short = accel_short
        self.accel_long = accel_long
        self.accel_weight = accel_weight
        self.mr_period = mr_period
        self.mr_weight = mr_weight
        self.target_vol = target_vol

    def generate_signals(self, data: pd.DataFrame) -> pd.Series:
        close = data["close"]
        score = pd.Series(0.0, index=data.index)

        for h, w in zip(self.horizons, self.weights):
            mom = momentum(close, h)
            z = rolling_zscore(mom, window=252)
            score = score + w * z

        rm = residual_momentum(close, benchmark=None, horizon=self.resid_horizon)
        score = score + self.resid_weight * rolling_zscore(rm, 120)

        acc = acceleration(close, self.accel_short, self.accel_long)
        score = score + self.accel_weight * rolling_zscore(acc, 120)

        mr = -momentum(close, self.mr_period)
        score = score + self.mr_weight * rolling_zscore(mr, 60)

        raw = np.tanh(score)
        panic = panic_gate(close)
        raw = raw * (0.5 + 0.5 * panic)

        return vol_target_weights(
            pd.Series(raw, index=data.index),
            close,
            target_vol=self.target_vol,
            max_leverage=1.5,
        )


class BreakoutWithFilter(Strategy):
    name = "breakout_filtered"

    def __init__(
        self,
        channel: int = 55,
        exit_channel: int = 20,
        target_vol: float = 0.15,
        min_rvol: float = 0.8,
        **kwargs,
    ):
        super().__init__(**kwargs)
        self.channel = channel
        self.exit_channel = exit_channel
        self.target_vol = target_vol
        self.min_rvol = min_rvol

    def generate_signals(self, data: pd.DataFrame) -> pd.Series:
        high = data["high"]
        low = data["low"]
        close = data["close"]
        volume = data.get("volume", pd.Series(1.0, index=data.index))

        upper = high.rolling(self.channel).max().shift(1)
        lower = low.rolling(self.channel).min().shift(1)
        exit_upper = high.rolling(self.exit_channel).max().shift(1)
        exit_lower = low.rolling(self.exit_channel).min().shift(1)

        long_entry = close > upper
        short_entry = close < lower

        rvol = relative_volume(volume, 20)
        long_entry = long_entry & (rvol >= self.min_rvol)
        short_entry = short_entry & (rvol >= self.min_rvol)

        entries = pd.Series(0.0, index=data.index)
        entries[long_entry] = 1.0
        entries[short_entry] = -1.0

        exits = (close < exit_lower) | (close > exit_upper)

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

        trend = trend_regime(close)
        vol_reg = volatility_regime(close)
        panic = panic_gate(close)
        exposure = combine_regimes(trend, vol_reg, panic=panic)
        filtered = pos * exposure

        return vol_target_weights(filtered, close, target_vol=self.target_vol)


class ResidualMeanReversion(Strategy):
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
        z = rolling_zscore(residual, window=60)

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
        vol_reg = volatility_regime(close)
        signal = signal.where(vol_reg <= 0, 0.0)
        signal = signal * panic_gate(close)

        return vol_target_weights(
            signal, close, target_vol=self.target_vol, max_leverage=1.0
        )
