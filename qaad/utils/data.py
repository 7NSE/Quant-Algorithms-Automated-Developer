"""
Data helpers — synthetic generators + real-data loaders.

Improvements over the original:
- Regime-switching synthetic (bull / bear / chop)
- GARCH-like volatility clustering
- Jump diffusion option
- Cleaner yfinance wrapper
- Multi-asset convenience loader
"""

from __future__ import annotations

from pathlib import Path
from typing import Optional, List, Dict
import numpy as np
import pandas as pd


def load_ohlcv(path: str | Path, parse_dates: bool = True) -> pd.DataFrame:
    """Load a CSV that has at least open/high/low/close. Flexible column names."""
    path = Path(path)
    df = pd.read_csv(path)
    df.columns = [c.strip().lower() for c in df.columns]

    rename_map = {}
    for col in df.columns:
        if col in ("date", "datetime", "time", "timestamp"):
            rename_map[col] = "date"
        elif col.startswith("open"):
            rename_map[col] = "open"
        elif col.startswith("high"):
            rename_map[col] = "high"
        elif col.startswith("low"):
            rename_map[col] = "low"
        elif col.startswith("close") or col == "adj close":
            rename_map[col] = "close"
        elif col.startswith("vol"):
            rename_map[col] = "volume"

    df = df.rename(columns=rename_map)
    required = {"open", "high", "low", "close"}
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"Missing columns: {missing}")

    if "date" in df.columns and parse_dates:
        df["date"] = pd.to_datetime(df["date"])
        df = df.set_index("date").sort_index()

    return df


def make_synthetic_ohlcv(
    n: int = 1000,
    start_price: float = 100.0,
    volatility: float = 0.015,
    drift: float = 0.0002,
    seed: Optional[int] = 42,
) -> pd.DataFrame:
    """Classic geometric Brownian motion (kept for backward compatibility)."""
    rng = np.random.default_rng(seed)
    returns = rng.normal(drift, volatility, size=n)
    close = start_price * np.cumprod(1.0 + returns)

    noise = rng.uniform(0.002, 0.008, size=n)
    high = close * (1.0 + noise)
    low = close * (1.0 - noise)
    open_ = np.roll(close, 1)
    open_[0] = start_price
    volume = rng.integers(1000, 50_000, size=n).astype(float)

    idx = pd.date_range("2020-01-01", periods=n, freq="B")
    return pd.DataFrame(
        {"open": open_, "high": high, "low": low, "close": close, "volume": volume},
        index=idx,
    )


def make_regime_switching_ohlcv(
    n: int = 2000,
    start_price: float = 100.0,
    seed: Optional[int] = 42,
    regime_persistence: float = 0.985,
) -> pd.DataFrame:
    """
    Three-state Markov regime model:
      0 = bull  (positive drift, moderate vol)
      1 = bear  (negative drift, higher vol)
      2 = chop  (near-zero drift, low vol)

    Produces realistic autocorrelation of volatility and trend regimes
    that the Adaptive Ensemble and advanced strategies can actually exploit.
    """
    rng = np.random.default_rng(seed)

    p = regime_persistence
    q = (1 - p) / 2
    trans = np.array([
        [p, q * 0.7, q * 1.3],
        [q * 1.2, p, q * 0.8],
        [q * 1.1, q * 0.9, p],
    ])
    trans = trans / trans.sum(axis=1, keepdims=True)

    params = {
        0: (0.00110, 0.0095),  # strong bull drift
        1: (-0.00080, 0.018),  # clearer bear
        2: (0.00003, 0.0055),  # tight chop
    }

    regimes = np.zeros(n, dtype=int)
    regimes[0] = 0
    for t in range(1, n):
        regimes[t] = rng.choice(3, p=trans[regimes[t - 1]])

    returns = np.empty(n)
    for t in range(n):
        mu, sigma = params[regimes[t]]
        returns[t] = rng.normal(mu, sigma)

    # mild GARCH-style clustering without explosion
    vol = np.full(n, 0.012)
    for t in range(1, n):
        vol[t] = 0.92 * vol[t - 1] + 0.08 * abs(returns[t - 1])
        scale = np.clip(vol[t] / 0.012, 0.6, 2.2)
        returns[t] *= scale

    close = start_price * np.cumprod(1.0 + returns)

    noise = rng.uniform(0.0015, 0.007, size=n)
    high = close * (1.0 + noise)
    low = close * (1.0 - noise)
    open_ = np.roll(close, 1)
    open_[0] = start_price
    volume = rng.integers(2_000, 80_000, size=n).astype(float)

    jump_mask = rng.random(n) < 0.008
    jump_size = rng.normal(0, 0.025, size=n)
    close = close * (1.0 + jump_mask * jump_size)
    high = np.maximum(high, close)
    low = np.minimum(low, close)

    idx = pd.date_range("2018-01-01", periods=n, freq="B")
    df = pd.DataFrame(
        {"open": open_, "high": high, "low": low, "close": close, "volume": volume},
        index=idx,
    )
    df["regime"] = regimes
    return df


def make_garch_ohlcv(
    n: int = 1500,
    start_price: float = 100.0,
    omega: float = 1e-6,
    alpha: float = 0.08,
    beta: float = 0.90,
    drift: float = 0.00015,
    seed: Optional[int] = 42,
) -> pd.DataFrame:
    """Classic GARCH(1,1) volatility process."""
    rng = np.random.default_rng(seed)
    returns = np.empty(n)
    variance = np.empty(n)
    variance[0] = omega / (1 - alpha - beta)
    returns[0] = rng.normal(drift, np.sqrt(variance[0]))

    for t in range(1, n):
        variance[t] = omega + alpha * returns[t - 1] ** 2 + beta * variance[t - 1]
        returns[t] = rng.normal(drift, np.sqrt(max(variance[t], 1e-10)))

    close = start_price * np.cumprod(1.0 + returns)
    noise = rng.uniform(0.002, 0.008, size=n)
    high = close * (1.0 + noise)
    low = close * (1.0 - noise)
    open_ = np.roll(close, 1)
    open_[0] = start_price
    volume = rng.integers(1000, 60_000, size=n).astype(float)

    idx = pd.date_range("2019-01-01", periods=n, freq="B")
    return pd.DataFrame(
        {"open": open_, "high": high, "low": low, "close": close, "volume": volume},
        index=idx,
    )


def try_yfinance(
    symbol: str,
    period: str = "5y",
    interval: str = "1d",
    auto_adjust: bool = True,
) -> pd.DataFrame:
    """Optional real-data helper. Requires yfinance."""
    try:
        import yfinance as yf
    except ImportError as e:
        raise ImportError("yfinance is not installed.  pip install yfinance") from e

    df = yf.download(
        symbol,
        period=period,
        interval=interval,
        progress=False,
        auto_adjust=auto_adjust,
        threads=False,
    )
    if df.empty:
        raise ValueError(f"No data returned for {symbol}")

    if isinstance(df.columns, pd.MultiIndex):
        df.columns = [c[0].lower() for c in df.columns]
    else:
        df.columns = [c.lower() for c in df.columns]

    keep = [c for c in ["open", "high", "low", "close", "volume"] if c in df.columns]
    df = df[keep].dropna(how="any")
    return df


def load_multi(
    symbols: List[str],
    period: str = "5y",
    interval: str = "1d",
) -> Dict[str, pd.DataFrame]:
    """Convenience wrapper for several symbols."""
    out = {}
    for sym in symbols:
        try:
            out[sym] = try_yfinance(sym, period=period, interval=interval)
        except Exception as exc:
            print(f"Warning: could not load {sym}: {exc}")
    return out
