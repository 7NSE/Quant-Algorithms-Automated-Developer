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
from qaad.core.position_sizing import (
    vol_target_weights,
    smooth_signal,
    apply_rebalance_deadband,
)
from qaad.core.features import (
    momentum,
    residual_momentum,
    acceleration,
    rolling_zscore,
    relative_volume,
    ewma_vol,
    efficiency_ratio,
)


def _direction_aware_exposure(
    close: pd.Series,
    direction: pd.Series,
    er_window: int = 20,
) -> pd.Series:
    """
    Scale exposure by regime alignment, chop efficiency, and vol-of-vol panic.

    Unlike symmetric cash gates that shut down shorts in bear markets, this
    preserves directional exposure when a trend/breakout position is aligned
    with the prevailing macro move while reducing risk in chop and panic.
    """
    er = efficiency_ratio(close, window=er_window)
    chop_mult = (0.45 + 0.55 * er).clip(0.35, 1.0)
    panic = panic_gate(close)
    # Mildly dampen when aligned signal goes against the broader 100-bar trend.
    macro_slope = close.pct_change(60).fillna(0.0)
    aligned = (direction * macro_slope) >= 0.0
    align_mult = pd.Series(np.where(aligned, 1.0, 0.55), index=close.index, dtype=float)
    align_mult = align_mult.where(direction.abs() > 1e-6, 1.0)
    return (chop_mult * panic * align_mult).clip(0.0, 1.0)


class TrendFollowingVolTarget(Strategy):
    name = "trend_vol_target"

    def __init__(
        self,
        fast: int = 20,
        slow: int = 100,
        target_vol: float = 0.12,
        vol_window: int = 20,
        max_leverage: float = 2.0,
        use_soft_regime: bool = True,
        smooth_span: int = 3,
        rebalance_deadband: float = 0.05,
        **kwargs,
    ):
        super().__init__(**kwargs)
        self.fast = fast
        self.slow = slow
        self.target_vol = target_vol
        self.vol_window = vol_window
        self.max_leverage = max_leverage
        self.use_soft_regime = use_soft_regime
        self.smooth_span = smooth_span
        self.rebalance_deadband = rebalance_deadband

    def generate_signals(self, data: pd.DataFrame) -> pd.Series:
        close = data["close"].astype(float)
        fast_ema = close.ewm(span=self.fast, adjust=False, min_periods=max(2, self.fast // 2)).mean()
        slow_ema = close.ewm(span=self.slow, adjust=False, min_periods=max(2, self.slow // 2)).mean()

        # Volatility-normalized EMA spread avoids brittle binary whipsaws.
        daily_vol = (ewma_vol(close, span=self.vol_window) / np.sqrt(252.0)).clip(lower=1e-4)
        spread = ((fast_ema - slow_ema) / (close * daily_vol)).replace([np.inf, -np.inf], np.nan).fillna(0.0)
        raw = np.tanh(spread / 2.5)
        raw.iloc[: min(len(raw), max(2, self.slow // 2))] = 0.0

        if self.use_soft_regime:
            exposure = _direction_aware_exposure(close, raw, er_window=max(10, self.fast))
        else:
            trend = trend_regime(close, slow=self.slow, fast=self.fast)
            vol_reg = volatility_regime(close)
            risk = risk_on_off(close)
            panic = panic_gate(close)
            exposure = combine_regimes(trend, vol_reg, risk, panic)

        filtered = raw * exposure
        weights = vol_target_weights(
            filtered,
            close,
            target_vol=self.target_vol,
            vol_window=self.vol_window,
            max_leverage=self.max_leverage,
            use_ewma=True,
        )
        return apply_rebalance_deadband(
            smooth_signal(weights, self.smooth_span),
            min_change=self.rebalance_deadband,
        )


class MultiFactorMomentum(Strategy):
    name = "multi_factor_momentum"

    def __init__(
        self,
        horizons: tuple = (15, 45, 90),
        weights: tuple = (0.35, 0.40, 0.25),
        resid_horizon: int = 60,
        resid_weight: float = 0.15,
        accel_short: int = 20,
        accel_long: int = 60,
        accel_weight: float = 0.10,
        mr_period: int = 5,
        mr_weight: float = 0.0,
        target_vol: float = 0.10,
        smooth_span: int = 3,
        rebalance_deadband: float = 0.05,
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
        self.smooth_span = smooth_span
        self.rebalance_deadband = rebalance_deadband

    def generate_signals(self, data: pd.DataFrame) -> pd.Series:
        close = data["close"].astype(float)
        ann_vol = ewma_vol(close, span=30).clip(lower=0.04)

        score = pd.Series(0.0, index=data.index, dtype=float)
        for h, w in zip(self.horizons, self.weights):
            mom = momentum(close, h).fillna(0.0)
            vol_h = ann_vol * np.sqrt(h / 252.0)
            tsmom = (mom / vol_h.replace(0, np.nan)).replace([np.inf, -np.inf], np.nan).fillna(0.0).clip(-3.0, 3.0)
            score = score + w * np.tanh(tsmom)

        if self.resid_weight != 0.0:
            rm = residual_momentum(close, benchmark=None, horizon=self.resid_horizon)
            score = score + self.resid_weight * np.tanh(rolling_zscore(rm, 120) / 1.5)

        if self.accel_weight != 0.0:
            acc = acceleration(close, self.accel_short, self.accel_long)
            score = score + self.accel_weight * np.tanh(rolling_zscore(acc, 120) / 1.5)

        if self.mr_weight != 0.0:
            mr = -momentum(close, self.mr_period).fillna(0.0)
            score = score + self.mr_weight * np.tanh(rolling_zscore(mr, 60) / 1.5)

        total_w = sum(abs(x) for x in self.weights) + abs(self.resid_weight) + abs(self.accel_weight) + abs(self.mr_weight)
        norm_score = score / max(total_w, 1e-6)
        raw = np.tanh(norm_score * 1.4)

        exposure = _direction_aware_exposure(close, raw, er_window=20)
        weights = vol_target_weights(
            pd.Series(raw * exposure, index=data.index),
            close,
            target_vol=self.target_vol,
            vol_window=20,
            max_leverage=1.5,
            use_ewma=True,
        )
        return apply_rebalance_deadband(
            smooth_signal(weights, self.smooth_span),
            min_change=self.rebalance_deadband,
        )


class BreakoutWithFilter(Strategy):
    name = "breakout_filtered"

    def __init__(
        self,
        channel: int = 55,
        exit_channel: int = 20,
        target_vol: float = 0.14,
        min_rvol: float = 0.7,
        smooth_span: int = 2,
        rebalance_deadband: float = 0.05,
        **kwargs,
    ):
        super().__init__(**kwargs)
        self.channel = channel
        self.exit_channel = exit_channel
        self.target_vol = target_vol
        self.min_rvol = min_rvol
        self.smooth_span = smooth_span
        self.rebalance_deadband = rebalance_deadband

    def generate_signals(self, data: pd.DataFrame) -> pd.Series:
        high = data["high"].astype(float)
        low = data["low"].astype(float)
        close = data["close"].astype(float)
        volume = data.get("volume", pd.Series(1.0, index=data.index)).astype(float)

        upper = high.rolling(self.channel).max().shift(1)
        lower = low.rolling(self.channel).min().shift(1)
        exit_upper = high.rolling(self.exit_channel).max().shift(1)
        exit_lower = low.rolling(self.exit_channel).min().shift(1)

        rvol = relative_volume(volume, 20)
        long_entry = (close > upper) & (rvol >= self.min_rvol)
        short_entry = (close < lower) & (rvol >= self.min_rvol)

        entries = pd.Series(0.0, index=data.index)
        entries[long_entry] = 1.0
        entries[short_entry] = -1.0

        exit_long = (close < exit_lower).fillna(False).to_numpy()
        exit_short = (close > exit_upper).fillna(False).to_numpy()

        vals = entries.to_numpy()
        out = np.zeros(len(vals), dtype=float)
        current = 0.0
        for i in range(len(vals)):
            if current > 0.0 and exit_long[i]:
                current = 0.0
            elif current < 0.0 and exit_short[i]:
                current = 0.0
            if vals[i] != 0.0:
                current = vals[i]
            out[i] = current
        pos = pd.Series(out, index=data.index, dtype=float)

        exposure = _direction_aware_exposure(close, pos, er_window=max(10, self.exit_channel))
        filtered = pos * exposure

        weights = vol_target_weights(
            filtered,
            close,
            target_vol=self.target_vol,
            vol_window=20,
            max_leverage=1.8,
            use_ewma=True,
        )
        return apply_rebalance_deadband(
            smooth_signal(weights, self.smooth_span),
            min_change=self.rebalance_deadband,
        )


class ResidualMeanReversion(Strategy):
    name = "residual_mean_reversion"

    def __init__(
        self,
        trend_window: int = 80,
        z_window: int = 40,
        entry_z: float = 1.75,
        exit_z: float = 0.30,
        stop_z: float = 3.5,
        target_vol: float = 0.08,
        max_er: float = 0.45,
        rebalance_deadband: float = 0.04,
        **kwargs,
    ):
        super().__init__(**kwargs)
        self.trend_window = trend_window
        self.z_window = z_window
        self.entry_z = entry_z
        self.exit_z = exit_z
        self.stop_z = stop_z
        self.target_vol = target_vol
        self.max_er = max_er
        self.rebalance_deadband = rebalance_deadband

    def generate_signals(self, data: pd.DataFrame) -> pd.Series:
        close = data["close"].astype(float)
        trend = close.rolling(self.trend_window).mean()
        residual = close - trend
        z = rolling_zscore(residual, window=self.z_window, clip=5.0)
        er = efficiency_ratio(close, window=20)
        valid_chop = (er <= self.max_er).to_numpy()

        long_entry = z < -self.entry_z
        short_entry = z > self.entry_z

        entries = pd.Series(0.0, index=data.index)
        entries[long_entry] = 1.0
        entries[short_entry] = -1.0

        vals = entries.to_numpy()
        z_arr = z.to_numpy()
        out = np.zeros(len(vals), dtype=float)
        current = 0.0
        warmup = self.trend_window + self.z_window
        for i in range(len(vals)):
            zi = z_arr[i]
            if i < warmup or np.isnan(zi):
                out[i] = 0.0
                continue
            if current == 0.0:
                if vals[i] != 0.0 and valid_chop[i] and abs(zi) < self.stop_z:
                    current = vals[i]
            else:
                if abs(zi) >= self.stop_z:
                    current = 0.0
                elif current > 0 and zi > -self.exit_z:
                    current = 0.0
                elif current < 0 and zi < self.exit_z:
                    current = 0.0
                elif vals[i] != 0.0 and np.sign(vals[i]) != np.sign(current) and valid_chop[i]:
                    current = vals[i]
            out[i] = current

        signal = pd.Series(out, index=data.index, dtype=float)
        vol_reg = volatility_regime(close)
        signal = signal.where(vol_reg <= 0, 0.0)
        signal = signal * panic_gate(close)

        weights = vol_target_weights(
            signal,
            close,
            target_vol=self.target_vol,
            max_leverage=1.0,
            use_ewma=True,
        )
        return apply_rebalance_deadband(weights, min_change=self.rebalance_deadband)
