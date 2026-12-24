"""
Position sizing.

Volatility targeting is the single most useful upgrade most retail
strategies never bother with. Same signal, much more stable equity curve.
"""

from __future__ import annotations

import numpy as np
import pandas as pd


def realised_vol(
    returns: pd.Series,
    window: int = 20,
    periods: int = 252,
    use_ewma: bool = False,
) -> pd.Series:
    r = returns.replace([np.inf, -np.inf], np.nan)
    if use_ewma:
        return r.ewm(span=window, adjust=False, min_periods=max(2, window // 2)).std() * np.sqrt(periods)
    return r.rolling(window).std() * np.sqrt(periods)


def vol_target_weights(
    signal: pd.Series,
    close: pd.Series,
    target_vol: float = 0.12,
    vol_window: int = 20,
    periods: int = 252,
    max_leverage: float = 2.0,
    use_ewma: bool = False,
    vol_floor: float = 0.04,
) -> pd.Series:
    """
    Scale a raw signal so the portfolio aims for a constant volatility.

    weight = signal * (target_vol / max(realised_vol, vol_floor))
    clipped to max_leverage.
    """
    ret = close.pct_change().replace([np.inf, -np.inf], np.nan)
    vol = realised_vol(ret, window=vol_window, periods=periods, use_ewma=use_ewma)
    safe_vol = vol.clip(lower=vol_floor) if vol_floor and vol_floor > 0 else vol.replace(0, np.nan)
    scale = (target_vol / safe_vol).replace([np.inf, -np.inf], np.nan)
    scale = scale.clip(upper=max_leverage).fillna(0.0)

    raw = signal.reindex(close.index).replace([np.inf, -np.inf], np.nan).fillna(0.0)
    return (raw * scale).clip(-max_leverage, max_leverage)


def smooth_signal(signal: pd.Series, span: int = 3) -> pd.Series:
    """Causal exponential smoothing to reduce noise-driven whipsaw turnover."""
    if span <= 1:
        return signal.fillna(0.0)
    return signal.fillna(0.0).ewm(span=span, adjust=False).mean()


def apply_rebalance_deadband(weights: pd.Series, min_change: float = 0.05) -> pd.Series:
    """Only adjust position when the target weight shifts by at least ``min_change``."""
    if min_change <= 0.0 or weights.empty:
        return weights.fillna(0.0)
    arr = weights.fillna(0.0).to_numpy(dtype=float)
    out = np.empty_like(arr)
    current = 0.0
    for i, target in enumerate(arr):
        if target == 0.0 and current != 0.0:
            current = 0.0
        elif abs(target - current) >= min_change:
            current = target
        out[i] = current
    return pd.Series(out, index=weights.index, dtype=float)


def risk_parity_weights(vols: pd.DataFrame, max_weight: float = 0.4) -> pd.DataFrame:
    """
    Inverse-vol weights across multiple assets.
    vols: DataFrame of realised volatilities (columns = assets).
    """
    inv = 1.0 / vols.replace(0, np.nan)
    w = inv.div(inv.sum(axis=1), axis=0)
    return w.clip(upper=max_weight).fillna(0.0)


def kelly_fraction(win_rate: float, avg_win: float, avg_loss: float) -> float:
    """
    Classic Kelly. Usually too aggressive — most people use half-Kelly.
    avg_loss should be positive number (magnitude).
    """
    if avg_loss <= 0:
        return 0.0
    b = avg_win / avg_loss
    q = 1.0 - win_rate
    f = win_rate - (q / b)
    return float(max(0.0, f))


def apply_exposure_cap(weights: pd.Series, max_gross: float = 1.0) -> pd.Series:
    gross = weights.abs()
    scale = (max_gross / gross).clip(upper=1.0)
    scale = scale.where(gross > 0, 1.0)
    return weights * scale
