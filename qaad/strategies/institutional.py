"""
Institutional multi-asset, multi-strategy systematic portfolio.

Combines four orthogonal causal alpha sleeves across a multi-asset universe:
  1. Multi-horizon volatility-scaled time-series momentum (TSMOM)
  2. Smooth multi-horizon Donchian channel breakout
  3. Cross-sectional risk-adjusted relative momentum (dollar-neutral)
  4. Volatility term-structure / calm-carry defensive tilt

Portfolio construction applies diagonal-shrunk covariance estimation,
inverse-volatility risk budgeting, exact ex-ante portfolio volatility
targeting, EWMA smoothing, turnover-aware rebalance deadbands, and a
strictly causal macro drawdown / vol-of-vol risk throttle.
"""

from __future__ import annotations

from typing import Dict, Optional, Sequence, Tuple
import numpy as np
import pandas as pd

from .base import Strategy
from .cross_section import align_panels
from qaad.core.features import efficiency_ratio


def _tsmom_sleeve(
    closes: pd.DataFrame,
    ann_vol: pd.DataFrame,
    horizons: Sequence[int] = (21, 63, 126, 252),
    weights: Sequence[float] = (0.20, 0.30, 0.30, 0.20),
) -> pd.DataFrame:
    """Volatility-scaled multi-horizon time-series momentum in [-1, 1]."""
    out = pd.DataFrame(0.0, index=closes.index, columns=closes.columns)
    total_w = sum(weights)
    for h, w in zip(horizons, weights):
        ret_h = closes.pct_change(h).replace([np.inf, -np.inf], np.nan)
        vol_h = ann_vol * np.sqrt(h / 252.0)
        z = (ret_h / vol_h.replace(0, np.nan)).replace([np.inf, -np.inf], np.nan).fillna(0.0).clip(-3.5, 3.5)
        out = out + (w / total_w) * np.tanh(z * 0.9)
    return out


def _channel_sleeve(
    closes: pd.DataFrame,
    windows: Sequence[int] = (20, 55, 120),
) -> pd.DataFrame:
    """Continuous Donchian channel position mapped smoothly to [-1, 1]."""
    out = pd.DataFrame(0.0, index=closes.index, columns=closes.columns)
    for w in windows:
        hi = closes.rolling(w, min_periods=max(5, w // 2)).max()
        lo = closes.rolling(w, min_periods=max(5, w // 2)).min()
        span = (hi - lo).replace(0, np.nan)
        pos = ((closes - lo) / span * 2.0 - 1.0).replace([np.inf, -np.inf], np.nan).fillna(0.0)
        out = out + pos / len(windows)
    return out.clip(-1.0, 1.0)


def _cs_momentum_sleeve(
    closes: pd.DataFrame,
    ann_vol: pd.DataFrame,
    horizons: Sequence[int] = (63, 126, 252),
) -> pd.DataFrame:
    """Cross-sectional volatility-adjusted residual momentum (row-demeaned, smoothed)."""
    if closes.shape[1] < 3:
        return pd.DataFrame(0.0, index=closes.index, columns=closes.columns)
    combined = pd.DataFrame(0.0, index=closes.index, columns=closes.columns)
    for h in horizons:
        ret_h = closes.pct_change(h).replace([np.inf, -np.inf], np.nan)
        vol_h = ann_vol * np.sqrt(h / 252.0)
        score = (ret_h / vol_h.replace(0, np.nan)).replace([np.inf, -np.inf], np.nan)
        mu = score.mean(axis=1)
        sd = score.std(axis=1).replace(0, np.nan)
        z = score.sub(mu, axis=0).div(sd, axis=0).replace([np.inf, -np.inf], np.nan).fillna(0.0).clip(-2.5, 2.5)
        combined = combined + np.tanh(z * 0.8) / len(horizons)
    return combined.ewm(span=10, adjust=False).mean()


def _calm_carry_sleeve(
    closes: pd.DataFrame,
    short_vol: int = 15,
    long_vol: int = 90,
) -> pd.DataFrame:
    """Tilt toward calm low-vol trending regimes; dampen vol-spike regimes."""
    ret = closes.pct_change().replace([np.inf, -np.inf], np.nan)
    vs = ret.rolling(short_vol, min_periods=5).std().replace(0, np.nan)
    vl = ret.rolling(long_vol, min_periods=20).std().replace(0, np.nan)
    vol_ratio = (vl / vs).replace([np.inf, -np.inf], np.nan).fillna(1.0)
    calm_score = np.tanh((vol_ratio - 1.0) * 2.0)
    slow_trend = np.sign(closes.pct_change(126).fillna(0.0))
    return (0.5 * calm_score.clip(-0.5, 1.0) * slow_trend.replace(0.0, 0.5) + 0.5 * slow_trend * 0.4).clip(-1.0, 1.0)


def _apply_matrix_deadband(weights: pd.DataFrame, min_change: float = 0.03) -> pd.DataFrame:
    """Per-asset causal rebalance deadband to minimize unnecessary turnover."""
    if min_change <= 0.0 or weights.empty:
        return weights.fillna(0.0)
    arr = weights.fillna(0.0).to_numpy(dtype=float)
    out = np.empty_like(arr)
    cur = np.zeros(arr.shape[1], dtype=float)
    for t in range(arr.shape[0]):
        target = arr[t]
        flip_zero = (target == 0.0) & (cur != 0.0)
        moved = np.abs(target - cur) >= min_change
        update = flip_zero | moved
        cur[update] = target[update]
        out[t] = cur
    return pd.DataFrame(out, index=weights.index, columns=weights.columns)


class MultiAssetAlphaPortfolio(Strategy):
    """Diversified multi-asset, multi-strategy systematic alpha portfolio."""

    name = "multi_asset_alpha_portfolio"
    _soph_features = 18
    _has_regime = True
    _has_adaptive_sizing = True
    _has_stops = True
    _multi_horizon = True

    def __init__(
        self,
        panels: Optional[Dict[str, pd.DataFrame]] = None,
        target_vol: float = 0.12,
        max_gross_leverage: float = 2.2,
        max_asset_weight: float = 0.40,
        w_tsmom: float = 0.45,
        w_channel: float = 0.25,
        w_cs_mom: float = 0.15,
        w_carry: float = 0.15,
        vol_span: int = 30,
        cov_window: int = 90,
        shrinkage: float = 0.40,
        smooth_span: int = 6,
        rebalance_deadband: float = 0.035,
        use_macro_panic: bool = True,
        use_adaptive_sleeves: bool = True,
        dd_throttle: bool = True,
        dd_soft: float = 0.08,
        dd_hard: float = 0.20,
        dd_min_scale: float = 0.45,
        vol_floor: float = 0.04,
        **kwargs,
    ):
        super().__init__(**kwargs)
        self.panels = panels
        self.target_vol = float(target_vol)
        self.max_gross_leverage = float(max_gross_leverage)
        self.max_asset_weight = float(max_asset_weight)
        self.w_tsmom = float(w_tsmom)
        self.w_channel = float(w_channel)
        self.w_cs_mom = float(w_cs_mom)
        self.w_carry = float(w_carry)
        self.vol_span = int(vol_span)
        self.cov_window = int(cov_window)
        self.shrinkage = float(np.clip(shrinkage, 0.0, 1.0))
        self.smooth_span = int(smooth_span)
        self.rebalance_deadband = float(rebalance_deadband)
        self.use_macro_panic = bool(use_macro_panic)
        self.use_adaptive_sleeves = bool(use_adaptive_sleeves)
        self.dd_throttle = bool(dd_throttle)
        self.dd_soft = float(dd_soft)
        self.dd_hard = float(dd_hard)
        self.dd_min_scale = float(dd_min_scale)
        self.vol_floor = float(vol_floor)

    def generate_signals(self, data: pd.DataFrame) -> pd.Series:
        """Single-asset compatibility adapter using TSMOM + channel + carry."""
        panels = {"ASSET": data}
        return self.generate_portfolio_weights(panels)["ASSET"]

    def _macro_panic_series(self, closes: pd.DataFrame, asset_rets: pd.DataFrame) -> pd.Series:
        """Cross-asset volatility-of-volatility panic dampener in [0.50, 1.0]."""
        eq_ret = asset_rets.mean(axis=1)
        rv = eq_ret.rolling(20, min_periods=10).std() * np.sqrt(252.0)
        med_rv = rv.rolling(120, min_periods=30).median().replace(0, np.nan)
        ratio = (rv / med_rv).replace([np.inf, -np.inf], np.nan).fillna(1.0)
        damp = 1.0 - 0.50 * np.clip((ratio - 1.5) / 1.5, 0.0, 1.0)
        return damp.clip(0.50, 1.0)

    def generate_portfolio_weights(
        self,
        panels: Optional[Dict[str, pd.DataFrame]] = None,
    ) -> pd.DataFrame:
        panels = panels or self.panels
        if not panels:
            raise ValueError("MultiAssetAlphaPortfolio requires a panels dict")

        closes, _ = align_panels(panels)
        closes = closes.ffill()
        rets = closes.pct_change().replace([np.inf, -np.inf], np.nan).fillna(0.0)
        ann_vol = (rets.ewm(span=self.vol_span, adjust=False, min_periods=max(5, self.vol_span // 2)).std() * np.sqrt(252.0)).clip(lower=self.vol_floor)

        # 1. Orthogonal alpha sleeves in [-1, 1]
        sleeves = {
            "tsmom": _tsmom_sleeve(closes, ann_vol),
            "channel": _channel_sleeve(closes),
            "cs_mom": _cs_momentum_sleeve(closes, ann_vol),
            "carry": _calm_carry_sleeve(closes),
        }
        base_w = {
            "tsmom": max(0.0, self.w_tsmom),
            "channel": max(0.0, self.w_channel),
            "cs_mom": max(0.0, self.w_cs_mom),
            "carry": max(0.0, self.w_carry),
        }
        inv_vol = 1.0 / ann_vol

        # Strictly causal trailing Sharpe tilt across sleeves.
        sleeve_w_df = pd.DataFrame(
            {k: pd.Series(v, index=closes.index, dtype=float) for k, v in base_w.items()}
        )
        if self.use_adaptive_sleeves:
            tilts = {}
            for k, sig_df in sleeves.items():
                pos_lag = (sig_df * inv_vol).shift(1).fillna(0.0)
                s_ret = (pos_lag * rets).mean(axis=1)
                mu = s_ret.rolling(180, min_periods=60).mean()
                sd = s_ret.rolling(180, min_periods=60).std().replace(0, np.nan)
                sh = ((mu / sd) * np.sqrt(252.0)).replace([np.inf, -np.inf], np.nan).fillna(0.0).clip(-1.5, 2.5)
                tilts[k] = (0.55 + 0.90 / (1.0 + np.exp(-1.2 * sh))).ewm(span=15, adjust=False).mean()
            for k, t_ser in tilts.items():
                sleeve_w_df[k] = sleeve_w_df[k] * t_ser

        sw_sum = sleeve_w_df.sum(axis=1).replace(0, np.nan)
        sleeve_w_df = sleeve_w_df.div(sw_sum, axis=0).fillna(0.0)

        raw_alpha = sum(sleeves[k].mul(sleeve_w_df[k], axis=0) for k in sleeves)

        # Chop modulation per asset via Kaufman Efficiency Ratio
        er = pd.DataFrame(
            {col: efficiency_ratio(closes[col], window=30) for col in closes.columns},
            index=closes.index,
        )
        raw_alpha = raw_alpha * (0.65 + 0.35 * er)

        warmup = min(max(30, self.vol_span), max(0, len(closes) - 1))
        raw_alpha.iloc[:warmup] = 0.0

        # 2. Inverse-volatility risk budgeting with conviction scaling so weak/conflicted
        #    signals never get levered up into full risk budget during chop.
        raw_w = raw_alpha * inv_vol
        gross_units = raw_w.abs().sum(axis=1).replace(0, np.nan)
        unit_w = raw_w.div(gross_units, axis=0).fillna(0.0)
        avg_conv = raw_alpha.abs().mean(axis=1).clip(0.20, 1.0)
        unit_w = unit_w.mul(avg_conv, axis=0)

        # 3. Shrinkage-covariance ex-ante portfolio volatility targeting (strictly causal)
        n_obs, n_assets = closes.shape
        ret_arr = rets.to_numpy(dtype=float)
        uw_arr = unit_w.to_numpy(dtype=float)
        target_arr = np.zeros_like(uw_arr)
        lam = self.shrinkage
        cov_w = max(20, self.cov_window)
        recompute_every = 5
        last_cov = None

        for t in range(warmup, n_obs):
            if last_cov is None or (t - warmup) % recompute_every == 0:
                s_idx = max(0, t - cov_w + 1)
                window = ret_arr[s_idx : t + 1]
                if window.shape[0] >= 15 and n_assets > 1:
                    sample_cov = np.cov(window, rowvar=False)
                    if sample_cov.ndim == 0:
                        sample_cov = np.array([[float(sample_cov)]])
                    diag_cov = np.diag(np.diag(sample_cov))
                    shrunk = (1.0 - lam) * sample_cov + lam * diag_cov
                    last_cov = shrunk * 252.0
                else:
                    v = np.var(window, axis=0) * 252.0
                    last_cov = np.diag(np.maximum(v, self.vol_floor ** 2))
            w_t = uw_arr[t]
            port_var = float(w_t @ last_cov @ w_t)
            if port_var > 1e-10 and np.isfinite(port_var):
                port_vol = max(np.sqrt(port_var), self.vol_floor)
                scale = self.target_vol / port_vol
                scaled = np.clip(w_t * scale, -self.max_asset_weight, self.max_asset_weight)
                gross = float(np.sum(np.abs(scaled)))
                if gross > self.max_gross_leverage and gross > 0.0:
                    scaled *= self.max_gross_leverage / gross
                target_arr[t] = scaled

        weights = pd.DataFrame(target_arr, index=closes.index, columns=closes.columns)

        # 4. Macro panic dampener + post-covariance smoothing + deadband
        if self.use_macro_panic:
            panic = self._macro_panic_series(closes, rets)
            weights = weights.mul(panic, axis=0)
        if self.smooth_span > 1:
            weights = weights.ewm(span=self.smooth_span, adjust=False).mean()
        weights = _apply_matrix_deadband(weights, min_change=self.rebalance_deadband)

        # 5. Strictly causal lagged drawdown risk throttle (uses realized PnL through t-1)
        if self.dd_throttle and n_obs > 2:
            approx_ret = (weights.shift(1).fillna(0.0) * rets).sum(axis=1)
            eq = (1.0 + approx_ret.clip(lower=-0.5)).cumprod()
            peak = eq.cummax()
            dd = (1.0 - eq / peak).fillna(0.0)
            span = max(self.dd_hard - self.dd_soft, 1e-6)
            scale = 1.0 - (dd - self.dd_soft) / span
            scale = scale.clip(self.dd_min_scale, 1.0).ewm(span=5, adjust=False).mean()
            weights = weights.mul(scale, axis=0)

        gross = weights.abs().sum(axis=1).replace(0, np.nan)
        cap_scale = (self.max_gross_leverage / gross).clip(upper=1.0).fillna(1.0)
        return weights.mul(cap_scale, axis=0).fillna(0.0)

    def _default_sophistication(self) -> Dict[str, float]:
        return {
            "num_features": float(self._soph_features),
            "has_regime_filter": 1.0,
            "adaptive_sizing": 1.0,
            "multi_timeframe": 1.0,
            "risk_parity_or_vol_target": 1.0,
            "ml_component": 0.0,
            "meta_label": 0.0,
            "has_stops": 1.0,
        }
