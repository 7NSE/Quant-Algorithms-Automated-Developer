"""
Fractional differentiation (FFD) and triple-barrier labeling.

Reference ideas (Lopez de Prado style, simplified for QAAD):
- FFD: stationarise while retaining memory
- Triple barrier: profit-take / stop-loss / vertical (time) barrier → labels
- Meta-labeling helpers: primary side + secondary confidence features
"""

from __future__ import annotations

from typing import Optional, Tuple
import numpy as np
import pandas as pd


def _weights_ffd(d: float, threshold: float = 1e-5) -> np.ndarray:
    w = [1.0]
    k = 1
    while True:
        w_k = -w[-1] * (d - k + 1) / k
        if abs(w_k) < threshold:
            break
        w.append(w_k)
        k += 1
        if k > 10_000:
            break
    return np.array(w[::-1])


def fractional_diff(
    series: pd.Series,
    d: float = 0.4,
    threshold: float = 1e-5,
) -> pd.Series:
    w = _weights_ffd(d, threshold)
    width = len(w)
    values = series.astype(float).values
    out = np.full(len(values), np.nan)
    for i in range(width - 1, len(values)):
        out[i] = np.dot(w, values[i - width + 1 : i + 1])
    return pd.Series(out, index=series.index, name=f"ffd_{d}")


def find_min_d(
    series: pd.Series,
    d_values: Optional[np.ndarray] = None,
    pvalue_threshold: float = 0.05,
) -> float:
    if d_values is None:
        d_values = np.linspace(0.0, 1.0, 21)
    try:
        from statsmodels.tsa.stattools import adfuller
    except ImportError:
        return 0.4

    for d in d_values:
        diffed = fractional_diff(series, d=float(d)).dropna()
        if len(diffed) < 50:
            continue
        try:
            p = adfuller(diffed, maxlag=1, regression="c", autolag=None)[1]
            if p < pvalue_threshold:
                return float(d)
        except Exception:
            continue
    return 0.4


def triple_barrier_labels(
    close: pd.Series,
    pt_mult: float = 1.0,
    sl_mult: float = 1.0,
    max_holding: int = 20,
    vol_window: int = 20,
    min_ret: float = 0.0,
) -> pd.DataFrame:
    ret = close.pct_change()
    vol = ret.rolling(vol_window).std().bfill()

    n = len(close)
    labels = np.zeros(n)
    rets = np.zeros(n)
    holdings = np.zeros(n)
    sides = np.zeros(n)

    prices = close.values
    vols = vol.values

    for i in range(n - 1):
        if np.isnan(vols[i]) or vols[i] <= 0:
            continue
        pt = prices[i] * (1.0 + pt_mult * vols[i])
        sl = prices[i] * (1.0 - sl_mult * vols[i])
        end = min(i + max_holding, n - 1)

        label = 0
        hit_idx = end
        for j in range(i + 1, end + 1):
            if prices[j] >= pt:
                label = 1
                hit_idx = j
                break
            if prices[j] <= sl:
                label = -1
                hit_idx = j
                break

        r = prices[hit_idx] / prices[i] - 1.0
        if abs(r) < min_ret and label == 0:
            label = 0
        labels[i] = label
        rets[i] = r
        holdings[i] = hit_idx - i
        sides[i] = np.sign(r)

    return pd.DataFrame(
        {"label": labels, "ret": rets, "holding": holdings, "side_hint": sides},
        index=close.index,
    )


def meta_label_features(
    close: pd.Series,
    primary_side: pd.Series,
    pt_mult: float = 1.0,
    sl_mult: float = 1.0,
    max_holding: int = 20,
) -> pd.DataFrame:
    tb = triple_barrier_labels(
        close, pt_mult=pt_mult, sl_mult=sl_mult, max_holding=max_holding
    )
    side = primary_side.reindex(close.index).fillna(0.0)
    meta = ((side > 0) & (tb["label"] > 0)) | ((side < 0) & (tb["label"] < 0))
    meta = meta.astype(float)
    meta[side == 0] = 0.0

    feats = pd.DataFrame(index=close.index)
    feats["primary_side"] = side
    feats["vol_20"] = close.pct_change().rolling(20).std()
    feats["mom_10"] = close.pct_change(10)
    feats["mom_30"] = close.pct_change(30)
    feats["meta_label"] = meta
    feats["tb_ret"] = tb["ret"]
    feats["tb_holding"] = tb["holding"]
    return feats


def ffd_feature_pack(
    close: pd.Series,
    d: float = 0.4,
    horizons: Tuple[int, ...] = (5, 20, 60),
) -> pd.DataFrame:
    ffd = fractional_diff(close, d=d)
    out = pd.DataFrame({"ffd": ffd}, index=close.index)
    for h in horizons:
        out[f"ffd_mom_{h}"] = ffd.diff(h)
        out[f"ffd_z_{h}"] = (
            (ffd - ffd.rolling(h).mean()) / ffd.rolling(h).std().replace(0, np.nan)
        )
    return out.fillna(0.0)
