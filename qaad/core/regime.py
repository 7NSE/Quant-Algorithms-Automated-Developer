"""
Market regime detection.

Hard regimes (−1 / 0 / +1) plus soft continuous scores and vol-of-vol panic gate.
Strategies can use these filters to stay out of hostile environments
instead of blindly firing signals all the time.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from qaad.core.features import vol_of_vol


def trend_regime(close: pd.Series, slow: int = 100, fast: int = 20) -> pd.Series:
    ma_slow = close.rolling(slow).mean()
    ma_fast = close.rolling(fast).mean()
    dist = (close - ma_slow) / ma_slow
    regime = pd.Series(0.0, index=close.index, dtype=float)
    regime[(ma_fast > ma_slow) & (dist > 0.01)] = 1.0
    regime[(ma_fast < ma_slow) & (dist < -0.01)] = -1.0
    return regime


def trend_strength(close: pd.Series, slow: int = 100, fast: int = 20) -> pd.Series:
    ma_slow = close.rolling(slow).mean()
    ma_fast = close.rolling(fast).mean()
    dist = ((close - ma_slow) / ma_slow).fillna(0.0)
    direction = np.sign(ma_fast - ma_slow)
    return (direction * np.tanh(dist * 20.0)).fillna(0.0)


def volatility_regime(
    close: pd.Series,
    short_window: int = 20,
    long_window: int = 100,
    high_mult: float = 1.25,
    low_mult: float = 0.75,
) -> pd.Series:
    ret = close.pct_change()
    short_vol = ret.rolling(short_window).std()
    long_vol = ret.rolling(long_window).std()
    ratio = short_vol / long_vol.replace(0, np.nan)
    regime = pd.Series(0.0, index=close.index)
    regime[ratio > high_mult] = 1.0
    regime[ratio < low_mult] = -1.0
    return regime


def volatility_score(
    close: pd.Series,
    short_window: int = 20,
    long_window: int = 100,
) -> pd.Series:
    ret = close.pct_change()
    short_vol = ret.rolling(short_window).std()
    long_vol = ret.rolling(long_window).std()
    ratio = short_vol / long_vol.replace(0, np.nan)
    return np.log(ratio.replace(0, np.nan)).fillna(0.0)


def risk_on_off(close: pd.Series, lookback: int = 60) -> pd.Series:
    mom = close.pct_change(lookback)
    roll_max = close.rolling(lookback).max()
    dd = close / roll_max - 1.0
    state = pd.Series(0.0, index=close.index)
    state[(mom > 0) & (dd > -0.08)] = 1.0
    state[(mom < 0) | (dd < -0.15)] = -1.0
    return state


def risk_score(close: pd.Series, lookback: int = 60) -> pd.Series:
    mom = close.pct_change(lookback).fillna(0.0)
    roll_max = close.rolling(lookback).max()
    dd = (close / roll_max - 1.0).fillna(0.0)
    mom_part = np.tanh(mom * 8.0)
    dd_part = np.tanh(dd * 6.0)
    return (0.6 * mom_part + 0.4 * dd_part).fillna(0.0)


def panic_gate(
    close: pd.Series,
    vov_window: int = 20,
    vol_window: int = 20,
    threshold: float = 1.5,
) -> pd.Series:
    vov = vol_of_vol(close, vol_window=vol_window, vov_window=vov_window)
    med = vov.rolling(60).median().replace(0, np.nan)
    ratio = (vov / med).fillna(1.0)
    gate = 1.0 - np.clip((ratio - threshold) / threshold, 0.0, 1.0)
    return gate.clip(0.0, 1.0)


def combine_regimes(
    trend: pd.Series,
    vol: pd.Series,
    risk: pd.Series | None = None,
    panic: pd.Series | None = None,
) -> pd.Series:
    exposure = pd.Series(1.0, index=trend.index)
    exposure[trend < 0] *= 0.25
    exposure[trend == 0] *= 0.5
    exposure[vol > 0] *= 0.4
    if risk is not None:
        exposure[risk < 0] *= 0.3
    if panic is not None:
        exposure = exposure * panic
    return exposure.clip(0.0, 1.0)


def soft_exposure(
    close: pd.Series,
    slow: int = 100,
    fast: int = 20,
) -> pd.Series:
    t = trend_strength(close, slow=slow, fast=fast)
    v = volatility_score(close)
    r = risk_score(close)
    p = panic_gate(close)
    trend_mult = (0.5 + 0.4 * t).clip(0.15, 1.0)
    vol_mult = (1.0 - 0.5 * np.clip(v, 0.0, 2.0) / 2.0).clip(0.25, 1.0)
    risk_mult = (0.55 + 0.45 * r).clip(0.2, 1.0)
    return (trend_mult * vol_mult * risk_mult * p).clip(0.0, 1.0)
