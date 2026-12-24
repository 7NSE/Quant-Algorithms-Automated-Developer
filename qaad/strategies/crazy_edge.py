"""
High-conviction / "crazy but grounded" quant edges.

These go beyond classic trend / mean-reversion into areas that
professional desks actually trade or research heavily:

1. Volatility Risk Premium (VRP) – sell vol when term structure is rich
2. Adaptive Kalman Trend – state-space filter instead of fixed MAs
3. Order-Flow Imbalance proxy – volume + range + close location
4. Crash Protection Overlay – buy "insurance" when skew/vol regime turns
5. Funding / Basis Carry (crypto-style) – collect premium when crowded
6. Meta-Labelled Trend – trend signal filtered by confidence model
7. Statistical Residual Arb – residual + momentum hybrid with hard stops

All are fully vectorized where possible and use the existing
vol-targeting + regime infrastructure.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from .base import Strategy
from qaad.core.regime import trend_regime, volatility_regime, risk_on_off, combine_regimes
from qaad.core.position_sizing import (
    vol_target_weights,
    asymmetric_vol_target,
    apply_exposure_cap,
)


class VolatilityRiskPremium(Strategy):
    _soph_features = 4
    _has_regime = True
    _has_adaptive_sizing = True
    """
    Classic VRP / "sell the vol surface" idea on single-name/index data.
    """
    name = "vol_risk_premium"

    def __init__(self, short_vol: int = 10, long_vol: int = 60, entry_z: float = 0.8,
                 target_vol: float = 0.10, max_leverage: float = 1.5, **kwargs):
        super().__init__(**kwargs)
        self.short_vol = short_vol
        self.long_vol = long_vol
        self.entry_z = entry_z
        self.target_vol = target_vol
        self.max_leverage = max_leverage

    def generate_signals(self, data: pd.DataFrame) -> pd.Series:
        close = data["close"].astype(float)
        ret = close.pct_change()
        rv_s = ret.rolling(self.short_vol).std() * np.sqrt(252)
        rv_l = ret.rolling(self.long_vol).std() * np.sqrt(252)
        # Positive spread means short-term realized vol is calm relative to long-term vol.
        spread = rv_l - rv_s
        std = spread.rolling(120).std().replace(0, np.nan)
        z = ((spread - spread.rolling(120).mean()) / std).replace([np.inf, -np.inf], np.nan).fillna(0.0)
        raw = pd.Series(0.0, index=data.index)
        raw[z > self.entry_z] = 1.0
        raw[z < -self.entry_z] = -0.5
        risk = risk_on_off(close)
        # Avoid shorting during strong risk-on rallies.
        raw = raw.where(~((raw < 0) & (risk > 0)), 0.0)
        return vol_target_weights(raw, close, target_vol=self.target_vol, max_leverage=self.max_leverage, use_ewma=True)


class AdaptiveKalmanTrend(Strategy):
    _soph_features = 5
    _has_regime = True
    _has_adaptive_sizing = True
    name = "adaptive_kalman_trend"

    def __init__(self, base_q: float = 1e-5, r: float = 1e-3, target_vol: float = 0.12,
                 max_leverage: float = 2.0, **kwargs):
        super().__init__(**kwargs)
        self.base_q = base_q
        self.r = r
        self.target_vol = target_vol
        self.max_leverage = max_leverage

    def generate_signals(self, data: pd.DataFrame) -> pd.Series:
        close = data["close"].astype(float).values
        n = len(close)
        level = np.zeros(n)
        trend = np.zeros(n)
        p_level = np.ones(n)
        p_trend = np.ones(n)
        level[0] = close[0]
        for i in range(1, n):
            level_pred = level[i - 1] + trend[i - 1]
            trend_pred = trend[i - 1]
            window = close[max(0, i - 20):i + 1]
            recent_vol = float(np.nanstd(np.diff(window))) + 1e-8 if len(window) >= 3 else 1e-4
            mean_px = float(np.nanmean(close[max(0, i - 50):i + 1])) + 1e-8
            q = self.base_q * (1.0 + 5.0 * min(recent_vol / mean_px, 0.5))
            p_level_pred = min(p_level[i - 1] + p_trend[i - 1] + q, 1e6)
            p_trend_pred = min(p_trend[i - 1] + q * 0.1, 1e6)
            innov = close[i] - level_pred
            s = p_level_pred + self.r
            if s <= 0 or not np.isfinite(s):
                level[i] = level_pred
                trend[i] = trend_pred
                p_level[i] = p_level_pred
                p_trend[i] = p_trend_pred
                continue
            k_level = np.clip(p_level_pred / s, 0.0, 1.0)
            k_trend = np.clip(p_trend_pred / s, 0.0, 1.0)
            level[i] = level_pred + k_level * innov
            trend[i] = trend_pred + k_trend * innov
            p_level[i] = max((1 - k_level) * p_level_pred, 1e-12)
            p_trend[i] = max((1 - k_trend) * p_trend_pred, 1e-12)
            if not np.isfinite(level[i]):
                level[i] = close[i]
                trend[i] = 0.0
        trend_s = pd.Series(trend, index=data.index)
        strength = (trend_s.abs() / (data["close"] * 1e-4 + 1e-8)).clip(0, 3)
        raw = np.sign(trend_s) * strength / 3.0
        exposure = combine_regimes(trend_regime(data["close"]), volatility_regime(data["close"]), risk_on_off(data["close"]))
        filtered = raw * exposure
        return asymmetric_vol_target(filtered, data["close"], target_vol=self.target_vol, max_leverage=self.max_leverage)


class OrderFlowImbalance(Strategy):
    _soph_features = 5
    _has_adaptive_sizing = True
    name = "order_flow_imbalance"

    def __init__(self, lookback: int = 20, z_entry: float = 1.2, target_vol: float = 0.11,
                 max_leverage: float = 1.8, **kwargs):
        super().__init__(**kwargs)
        self.lookback = lookback
        self.z_entry = z_entry
        self.target_vol = target_vol
        self.max_leverage = max_leverage

    def generate_signals(self, data: pd.DataFrame) -> pd.Series:
        o, h, l, c = data["open"], data["high"], data["low"], data["close"]
        vol = data.get("volume", pd.Series(1.0, index=data.index))
        rng = (h - l).replace(0, np.nan)
        clv = ((c - l) - (h - c)) / rng
        clv = clv.fillna(0.0)
        vol_z = ((vol - vol.rolling(self.lookback).mean()) / vol.rolling(self.lookback).std()).fillna(0.0)
        atr = rng.rolling(14).mean()
        range_z = ((rng - atr) / atr.replace(0, np.nan)).fillna(0.0)
        score = clv * 0.5 + np.sign(clv) * vol_z.clip(-2, 2) * 0.3 + range_z.clip(-2, 2) * 0.2
        z = (score - score.rolling(60).mean()) / score.rolling(60).std()
        raw = pd.Series(0.0, index=data.index)
        raw[z > self.z_entry] = 1.0
        raw[z < -self.z_entry] = -1.0
        raw = raw.where(z.abs() > self.z_entry * 0.6, 0.0)
        return vol_target_weights(raw, c, target_vol=self.target_vol, max_leverage=self.max_leverage)


class CrashProtectionOverlay(Strategy):
    _soph_features = 3
    _has_regime = True
    _has_adaptive_sizing = True
    name = "crash_protection"

    def __init__(self, target_vol: float = 0.08, max_leverage: float = 1.0, **kwargs):
        super().__init__(**kwargs)
        self.target_vol = target_vol
        self.max_leverage = max_leverage

    def generate_signals(self, data: pd.DataFrame) -> pd.Series:
        close = data["close"]
        vol_reg = volatility_regime(close)
        dd = close / close.rolling(60).max() - 1.0
        mom_fast = close.pct_change(5)
        mom_slow = close.pct_change(20)
        stress = pd.Series(0.0, index=data.index)
        stress += (vol_reg > 0).astype(float) * 0.4
        stress += (dd < -0.08).astype(float) * 0.3
        stress += ((mom_fast < -0.03) & (mom_slow < 0)).astype(float) * 0.3
        raw = pd.Series(0.0, index=data.index)
        raw[stress >= 0.7] = -1.0
        raw[stress >= 0.9] = -1.5
        return vol_target_weights(raw, close, target_vol=self.target_vol, max_leverage=self.max_leverage)


class FundingCarry(Strategy):
    _soph_features = 4
    _has_regime = True
    _has_adaptive_sizing = True
    name = "funding_carry"

    def __init__(self, mom_window: int = 10, vol_window: int = 20, target_vol: float = 0.09,
                 max_leverage: float = 1.2, **kwargs):
        super().__init__(**kwargs)
        self.mom_window = mom_window
        self.vol_window = vol_window
        self.target_vol = target_vol
        self.max_leverage = max_leverage

    def generate_signals(self, data: pd.DataFrame) -> pd.Series:
        close = data["close"]
        vol = data.get("volume", pd.Series(1.0, index=data.index))
        mom = close.pct_change(self.mom_window)
        rv = close.pct_change().rolling(self.vol_window).std()
        vol_z = (vol - vol.rolling(40).mean()) / vol.rolling(40).std()
        crowded = (mom > mom.rolling(60).quantile(0.8)) & (vol_z > 0.5) & (rv > rv.rolling(60).median())
        raw = pd.Series(0.0, index=data.index)
        raw[crowded] = -1.0
        dump = (mom < mom.rolling(60).quantile(0.15)) & (vol_z > 0.8)
        raw[dump] = 1.0
        vol_reg = volatility_regime(close)
        raw = raw.where(vol_reg >= 0, 0.0)
        return vol_target_weights(raw, close, target_vol=self.target_vol, max_leverage=self.max_leverage)


class MetaLabelledTrend(Strategy):
    _soph_features = 5
    _has_regime = True
    _has_adaptive_sizing = True
    _has_meta_label = True
    name = "meta_labelled_trend"

    def __init__(self, fast: int = 15, slow: int = 60, conf_window: int = 40,
                 min_hit_rate: float = 0.52, target_vol: float = 0.11, max_leverage: float = 1.8, **kwargs):
        super().__init__(**kwargs)
        self.fast = fast
        self.slow = slow
        self.conf_window = conf_window
        self.min_hit_rate = min_hit_rate
        self.target_vol = target_vol
        self.max_leverage = max_leverage

    def generate_signals(self, data: pd.DataFrame) -> pd.Series:
        close = data["close"]
        fast_ma = close.rolling(self.fast).mean()
        slow_ma = close.rolling(self.slow).mean()
        primary = pd.Series(0.0, index=data.index)
        primary[fast_ma > slow_ma] = 1.0
        primary[fast_ma < slow_ma] = -1.0
        # lag the hit-rate so we never use future returns (no look-ahead)
        ret = close.pct_change()
        correct = ((primary.shift(1) > 0) & (ret > 0)) | ((primary.shift(1) < 0) & (ret < 0))
        hit = correct.astype(float).rolling(self.conf_window).mean().shift(1)
        conf = (hit >= self.min_hit_rate).astype(float)
        filtered = primary * conf
        exposure = combine_regimes(trend_regime(close, slow=self.slow, fast=self.fast),
                                   volatility_regime(close), risk_on_off(close))
        filtered = filtered * exposure
        return asymmetric_vol_target(filtered, close, target_vol=self.target_vol, max_leverage=self.max_leverage)


class ResidualMomentumHybrid(Strategy):
    _soph_features = 5
    _has_regime = True
    _has_adaptive_sizing = True
    _has_stops = True
    name = "residual_mom_hybrid"

    def __init__(self, trend_window: int = 80, mom_window: int = 40, entry_z: float = 1.4,
                 atr_stop: float = 2.5, target_vol: float = 0.09, max_leverage: float = 1.3, **kwargs):
        super().__init__(**kwargs)
        self.trend_window = trend_window
        self.mom_window = mom_window
        self.entry_z = entry_z
        self.atr_stop = atr_stop
        self.target_vol = target_vol
        self.max_leverage = max_leverage

    def generate_signals(self, data: pd.DataFrame) -> pd.Series:
        close = data["close"]
        high = data.get("high", close)
        low = data.get("low", close)
        trend = close.rolling(self.trend_window).mean()
        residual = close - trend
        z = (residual - residual.rolling(50).mean()) / residual.rolling(50).std()
        mom = close.pct_change(self.mom_window)
        long_sig = (z < -self.entry_z) & (mom > 0)
        short_sig = (z > self.entry_z) & (mom < 0)
        raw = pd.Series(0.0, index=data.index)
        raw[long_sig] = 1.0
        raw[short_sig] = -1.0
        tr = pd.concat([(high - low), (high - close.shift(1)).abs(), (low - close.shift(1)).abs()], axis=1).max(axis=1)
        atr = tr.rolling(14).mean()
        vals = raw.to_numpy()
        z_arr = z.to_numpy()
        close_arr = close.to_numpy()
        atr_arr = atr.to_numpy()
        out = np.zeros(len(vals))
        current = 0.0
        entry_px = np.nan
        for i in range(len(vals)):
            if np.isnan(z_arr[i]) or np.isnan(atr_arr[i]):
                out[i] = 0.0
                continue
            if current == 0.0:
                if vals[i] != 0.0:
                    current = vals[i]
                    entry_px = close_arr[i]
            else:
                if current > 0 and z_arr[i] > -0.2:
                    current = 0.0
                elif current < 0 and z_arr[i] < 0.2:
                    current = 0.0
                elif current > 0 and close_arr[i] < entry_px - self.atr_stop * atr_arr[i]:
                    current = 0.0
                elif current < 0 and close_arr[i] > entry_px + self.atr_stop * atr_arr[i]:
                    current = 0.0
                elif vals[i] != 0.0 and np.sign(vals[i]) != np.sign(current):
                    current = vals[i]
                    entry_px = close_arr[i]
            out[i] = current
        signal = pd.Series(out, index=data.index)
        vol_reg = volatility_regime(close)
        signal = signal.where(vol_reg <= 0, 0.0)
        return vol_target_weights(signal, close, target_vol=self.target_vol, max_leverage=self.max_leverage)
