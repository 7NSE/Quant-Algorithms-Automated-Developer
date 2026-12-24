"""
Position sizing.

Volatility targeting is the single most useful upgrade most retail
strategies never bother with. Same signal, much more stable equity curve.

Also includes fractional Kelly, drawdown-aware scaling, and asymmetric
vol targeting (higher risk budget in favourable regimes).
"""

from __future__ import annotations

import numpy as np
import pandas as pd


def realised_vol(returns: pd.Series, window: int = 20, periods: int = 252) -> pd.Series:
    return returns.rolling(window).std() * np.sqrt(periods)


def vol_target_weights(
    signal: pd.Series,
    close: pd.Series,
    target_vol: float = 0.12,
    vol_window: int = 20,
    periods: int = 252,
    max_leverage: float = 2.0,
) -> pd.Series:
    """
    Scale a raw signal so the portfolio aims for a constant volatility.

    weight = signal * (target_vol / realised_vol)
    clipped to max_leverage.
    """
    ret = close.pct_change()
    vol = realised_vol(ret, window=vol_window, periods=periods)
    scale = target_vol / vol.replace(0, np.nan)
    scale = scale.clip(upper=max_leverage).fillna(0.0)

    raw = signal.reindex(close.index).fillna(0.0)
    return (raw * scale).clip(-max_leverage, max_leverage)


def asymmetric_vol_target(
    signal: pd.Series,
    close: pd.Series,
    target_vol: float = 0.12,
    high_vol_mult: float = 0.6,
    low_vol_mult: float = 1.3,
    vol_window: int = 20,
    periods: int = 252,
    max_leverage: float = 2.0,
) -> pd.Series:
    """
    Raise risk budget in low-vol environments, cut it in high-vol.
    Empirically improves Sharpe on trend and momentum sleeves.
    """
    ret = close.pct_change()
    vol = realised_vol(ret, window=vol_window, periods=periods)
    med = vol.rolling(100).median()
    ratio = vol / med.replace(0, np.nan)

    adj_target = pd.Series(target_vol, index=close.index)
    adj_target = adj_target.where(ratio <= 1.0, target_vol * high_vol_mult)
    adj_target = adj_target.where(ratio >= 0.8, target_vol * low_vol_mult)

    scale = adj_target / vol.replace(0, np.nan)
    scale = scale.clip(upper=max_leverage).fillna(0.0)
    raw = signal.reindex(close.index).fillna(0.0)
    return (raw * scale).clip(-max_leverage, max_leverage)


def risk_parity_weights(vols: pd.DataFrame, max_weight: float = 0.4) -> pd.DataFrame:
    inv = 1.0 / vols.replace(0, np.nan)
    w = inv.div(inv.sum(axis=1), axis=0)
    return w.clip(upper=max_weight).fillna(0.0)


def kelly_fraction(win_rate: float, avg_win: float, avg_loss: float) -> float:
    """Classic Kelly. Most people use half-Kelly or less."""
    if avg_loss <= 0:
        return 0.0
    b = avg_win / avg_loss
    q = 1.0 - win_rate
    f = win_rate - (q / b)
    return float(max(0.0, f))


def fractional_kelly(
    signal: pd.Series,
    returns: pd.Series,
    fraction: float = 0.25,
    lookback: int = 60,
    max_leverage: float = 1.5,
) -> pd.Series:
    """
    Rolling fractional Kelly size based on recent win-rate & payoff.
    Conservative default (quarter-Kelly).
    """
    r = returns.reindex(signal.index).fillna(0.0)
    wins = (r > 0).astype(float)
    win_rate = wins.rolling(lookback).mean()
    avg_win = r.where(r > 0).rolling(lookback).mean().abs()
    avg_loss = r.where(r < 0).rolling(lookback).mean().abs()

    b = avg_win / avg_loss.replace(0, np.nan)
    q = 1.0 - win_rate
    f = win_rate - (q / b)
    f = (f * fraction).clip(0.0, max_leverage).fillna(0.0)

    raw = signal.reindex(signal.index).fillna(0.0)
    return (raw * f).clip(-max_leverage, max_leverage)


def drawdown_scaler(
    weights: pd.Series,
    equity: pd.Series,
    soft_dd: float = 0.08,
    hard_dd: float = 0.18,
) -> pd.Series:
    """
    Linearly reduce exposure as drawdown deepens.
    Full size until soft_dd, zero at hard_dd.
    """
    peak = equity.cummax()
    dd = (equity - peak) / peak
    scale = 1.0 - (dd.abs() - soft_dd) / (hard_dd - soft_dd)
    scale = scale.clip(0.0, 1.0)
    scale = scale.where(dd < -soft_dd, 1.0)
    return weights * scale


def apply_exposure_cap(weights: pd.Series, max_gross: float = 1.0) -> pd.Series:
    gross = weights.abs()
    scale = (max_gross / gross).clip(upper=1.0)
    scale = scale.where(gross > 0, 1.0)
    return weights * scale
