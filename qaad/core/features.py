"""
FeatureStore — reusable quant feature engineering.

Priority transforms used by advanced strategies and the Adaptive Ensemble:
- Log / residual returns
- Multi-estimator realised volatility (close, Parkinson, Garman-Klass)
- Vol-of-vol
- Rolling z-scores
- Multi-horizon momentum + residual momentum + acceleration
- RSI / %B helpers
- Relative volume + Amihud illiquidity
- Soft regime-style scores

All functions are pure (DataFrame / Series in → Series / DataFrame out)
and avoid look-ahead when used with .shift(1) at the call site if needed.
"""

from __future__ import annotations

from typing import Optional, Sequence
import numpy as np
import pandas as pd


def log_returns(close: pd.Series) -> pd.Series:
    return np.log(close / close.shift(1))


def simple_returns(close: pd.Series) -> pd.Series:
    return close.pct_change()


def residual_returns(
    close: pd.Series,
    benchmark: pd.Series,
    window: int = 60,
) -> pd.Series:
    r = close.pct_change()
    rb = benchmark.pct_change()
    cov = r.rolling(window).cov(rb)
    var = rb.rolling(window).var().replace(0, np.nan)
    beta = cov / var
    return (r - beta * rb).fillna(0.0)


def realised_vol_close(
    close: pd.Series,
    window: int = 20,
    periods: int = 252,
) -> pd.Series:
    r = close.pct_change()
    return r.rolling(window).std() * np.sqrt(periods)


def realised_vol_parkinson(
    high: pd.Series,
    low: pd.Series,
    window: int = 20,
    periods: int = 252,
) -> pd.Series:
    hl = np.log((high / low.replace(0, np.nan)).clip(lower=1e-12))
    var = (hl ** 2).rolling(window).mean() / (4.0 * np.log(2.0))
    return np.sqrt(var.clip(lower=0.0) * periods)


def realised_vol_garman_klass(
    open_: pd.Series,
    high: pd.Series,
    low: pd.Series,
    close: pd.Series,
    window: int = 20,
    periods: int = 252,
) -> pd.Series:
    log_hl = np.log((high / low.replace(0, np.nan)).clip(lower=1e-12)) ** 2
    log_co = np.log((close / open_.replace(0, np.nan)).clip(lower=1e-12)) ** 2
    var = 0.5 * log_hl - (2.0 * np.log(2.0) - 1.0) * log_co
    return np.sqrt(var.rolling(window).mean().clip(lower=0.0) * periods)


def ewma_vol(
    close: pd.Series,
    span: int = 20,
    periods: int = 252,
) -> pd.Series:
    """Exponentially weighted annualized volatility for faster stress adaptation."""
    r = close.pct_change().replace([np.inf, -np.inf], np.nan)
    return r.ewm(span=span, adjust=False, min_periods=max(2, span // 2)).std() * np.sqrt(periods)


def efficiency_ratio(close: pd.Series, window: int = 20) -> pd.Series:
    """Kaufman efficiency ratio in [0, 1]: 1 = pure trend, 0 = pure chop."""
    direction = close.diff(window).abs()
    volatility = close.diff().abs().rolling(window).sum().replace(0, np.nan)
    return (direction / volatility).clip(0.0, 1.0).fillna(0.0)


def vol_of_vol(
    close: pd.Series,
    vol_window: int = 20,
    vov_window: int = 20,
    periods: int = 252,
) -> pd.Series:
    vol = realised_vol_close(close, window=vol_window, periods=periods)
    return vol.pct_change().replace([np.inf, -np.inf], np.nan).rolling(vov_window).std() * np.sqrt(periods)


def vol_term_ratio(
    close: pd.Series,
    short: int = 10,
    long: int = 60,
    periods: int = 252,
) -> pd.Series:
    vs = realised_vol_close(close, window=short, periods=periods)
    vl = realised_vol_close(close, window=long, periods=periods)
    return (vs / vl.replace(0, np.nan)).replace([np.inf, -np.inf], np.nan).fillna(1.0)


def momentum(close: pd.Series, horizon: int) -> pd.Series:
    return close.pct_change(horizon).replace([np.inf, -np.inf], np.nan)


def residual_momentum(
    close: pd.Series,
    benchmark: Optional[pd.Series] = None,
    horizon: int = 60,
    beta_window: int = 60,
) -> pd.Series:
    if benchmark is not None:
        resid = residual_returns(close, benchmark, window=beta_window)
        return resid.rolling(horizon).sum().replace([np.inf, -np.inf], np.nan).fillna(0.0)
    trend = close.rolling(max(horizon * 2, 100)).mean()
    residual = close - trend
    denom = trend.abs().replace(0, np.nan)
    return (residual.diff(horizon) / denom).replace([np.inf, -np.inf], np.nan).fillna(0.0)


def acceleration(
    close: pd.Series,
    short: int = 20,
    long: int = 60,
) -> pd.Series:
    return momentum(close, short) - momentum(close, long)


def rolling_zscore(series: pd.Series, window: int = 60, clip: float = 5.0) -> pd.Series:
    clean = series.replace([np.inf, -np.inf], np.nan)
    mu = clean.rolling(window).mean()
    sd = clean.rolling(window).std().replace(0, np.nan)
    z = ((clean - mu) / sd).replace([np.inf, -np.inf], np.nan).fillna(0.0)
    return z.clip(-clip, clip) if clip is not None else z


def multi_horizon_momentum_z(
    close: pd.Series,
    horizons: Sequence[int] = (20, 60, 120),
    z_window: int = 252,
) -> pd.DataFrame:
    cols = {}
    for h in horizons:
        mom = momentum(close, h)
        cols[f"mom_z_{h}"] = rolling_zscore(mom, window=z_window)
    return pd.DataFrame(cols, index=close.index)


def rsi(close: pd.Series, period: int = 14) -> pd.Series:
    delta = close.diff()
    gain = delta.clip(lower=0.0)
    loss = -delta.clip(upper=0.0)
    avg_gain = gain.rolling(period).mean()
    avg_loss = loss.rolling(period).mean()
    rs = avg_gain / avg_loss.replace(0, np.nan)
    return 100.0 - (100.0 / (1.0 + rs))


def bollinger_pct_b(
    close: pd.Series,
    period: int = 20,
    num_std: float = 2.0,
) -> pd.Series:
    mid = close.rolling(period).mean()
    std = close.rolling(period).std()
    upper = mid + num_std * std
    lower = mid - num_std * std
    width = (upper - lower).replace(0, np.nan)
    return ((close - lower) / width).fillna(0.5)


def relative_volume(volume: pd.Series, window: int = 20) -> pd.Series:
    avg = volume.rolling(window).mean().replace(0, np.nan)
    return (volume / avg).fillna(1.0)


def amihud_illiquidity(
    close: pd.Series,
    volume: pd.Series,
    window: int = 20,
) -> pd.Series:
    r = close.pct_change().abs()
    dollar_vol = (close * volume).replace(0, np.nan)
    daily = r / dollar_vol
    return daily.rolling(window).mean()


def build_feature_matrix(
    data: pd.DataFrame,
    benchmark: Optional[pd.Series] = None,
    horizons: Sequence[int] = (20, 60, 120),
) -> pd.DataFrame:
    close = data["close"]
    high = data.get("high", close)
    low = data.get("low", close)
    open_ = data.get("open", close)
    volume = data.get("volume", pd.Series(1.0, index=data.index))

    feats = pd.DataFrame(index=data.index)
    feats["log_ret"] = log_returns(close)
    for h in horizons:
        feats[f"mom_{h}"] = momentum(close, h)
        feats[f"mom_z_{h}"] = rolling_zscore(momentum(close, h), 252)
    feats["accel_20_60"] = acceleration(close, 20, 60)
    feats["resid_mom_60"] = residual_momentum(close, benchmark, horizon=60)
    feats["vol_close_20"] = realised_vol_close(close, 20)
    feats["vol_park_20"] = realised_vol_parkinson(high, low, 20)
    feats["vol_gk_20"] = realised_vol_garman_klass(open_, high, low, close, 20)
    feats["vov_20"] = vol_of_vol(close, 20, 20)
    feats["vol_term"] = vol_term_ratio(close, 10, 60)
    feats["rsi_14"] = rsi(close, 14)
    feats["pct_b"] = bollinger_pct_b(close, 20)
    feats["rvol_20"] = relative_volume(volume, 20)
    feats["amihud_20"] = amihud_illiquidity(close, volume, 20)
    return feats
