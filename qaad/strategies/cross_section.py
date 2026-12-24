"""
Cross-sectional rank strategies (multi-asset).

Long top-K / short bottom-K by a ranking score (momentum, residual momentum,
or a composite), with inverse-vol or risk-parity weights and optional
gross / net exposure caps.
"""

from __future__ import annotations

from typing import Dict, Optional, Tuple
import numpy as np
import pandas as pd

from .base import Strategy
from qaad.core.features import residual_momentum
from qaad.core.regime import panic_gate


def align_panels(
    panels: Dict[str, pd.DataFrame],
    price_col: str = "close",
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    closes = {}
    volumes = {}
    for sym, df in panels.items():
        if price_col not in df.columns:
            raise ValueError(f"{sym}: missing column '{price_col}'")
        closes[sym] = df[price_col].astype(float)
        volumes[sym] = df["volume"].astype(float) if "volume" in df.columns else pd.Series(1.0, index=df.index)

    close_df = pd.DataFrame(closes).sort_index().dropna(how="all")
    vol_df = pd.DataFrame(volumes).reindex(close_df.index).fillna(1.0)
    min_names = max(2, len(panels) // 2)
    mask = close_df.notna().sum(axis=1) >= min_names
    close_df = close_df.loc[mask]
    vol_df = vol_df.loc[mask]
    return close_df, vol_df


def cross_sectional_ranks(
    scores: pd.DataFrame,
    method: str = "average",
) -> pd.DataFrame:
    ranks = scores.rank(axis=1, method=method, ascending=True)
    n = scores.notna().sum(axis=1)
    denom = (n - 1.0).where(n > 1, np.nan)
    return ranks.sub(1.0).div(denom, axis=0)


def long_short_from_ranks(
    ranks: pd.DataFrame,
    top_frac: float = 0.2,
    bottom_frac: float = 0.2,
) -> pd.DataFrame:
    signals = pd.DataFrame(0.0, index=ranks.index, columns=ranks.columns)
    for t, row in ranks.iterrows():
        valid = row.dropna()
        if len(valid) < 4:
            continue
        n = len(valid)
        n_top = max(1, int(np.ceil(n * top_frac)))
        n_bot = max(1, int(np.ceil(n * bottom_frac)))
        ordered = valid.sort_values()
        shorts = ordered.index[:n_bot]
        longs = ordered.index[-n_top:]
        signals.loc[t, longs] = 1.0
        signals.loc[t, shorts] = -1.0
    return signals


class CrossSectionalMomentum(Strategy):
    name = "cs_momentum"

    def __init__(
        self,
        panels: Optional[Dict[str, pd.DataFrame]] = None,
        horizon: int = 60,
        top_frac: float = 0.2,
        bottom_frac: float = 0.2,
        weighting: str = "inv_vol",
        target_gross: float = 1.0,
        vol_window: int = 20,
        use_residual: bool = False,
        **kwargs,
    ):
        super().__init__(**kwargs)
        self.panels = panels
        self.horizon = horizon
        self.top_frac = top_frac
        self.bottom_frac = bottom_frac
        self.weighting = weighting
        self.target_gross = target_gross
        self.vol_window = vol_window
        self.use_residual = use_residual

    def _score_matrix(self, closes: pd.DataFrame) -> pd.DataFrame:
        if self.use_residual:
            bench = closes.mean(axis=1)
            scores = pd.DataFrame(index=closes.index, columns=closes.columns, dtype=float)
            for col in closes.columns:
                scores[col] = residual_momentum(closes[col], benchmark=bench, horizon=self.horizon)
        else:
            scores = closes.pct_change(self.horizon)
        return scores

    def generate_weights(self, panels: Optional[Dict[str, pd.DataFrame]] = None) -> pd.DataFrame:
        panels = panels or self.panels
        if not panels:
            raise ValueError("CrossSectionalMomentum requires panels dict")

        closes, _ = align_panels(panels)
        scores = self._score_matrix(closes)
        ranks = cross_sectional_ranks(scores)
        ls = long_short_from_ranks(ranks, self.top_frac, self.bottom_frac)

        if self.weighting == "equal":
            w = ls.copy()
            for t in w.index:
                row = w.loc[t]
                long_mask = row > 0
                short_mask = row < 0
                n_l = long_mask.sum()
                n_s = short_mask.sum()
                if n_l:
                    w.loc[t, long_mask] = 1.0 / n_l
                if n_s:
                    w.loc[t, short_mask] = -1.0 / n_s
        elif self.weighting == "inv_vol":
            vols = closes.pct_change().rolling(self.vol_window).std()
            inv = 1.0 / vols.replace(0, np.nan)
            inv = inv.where(ls != 0, np.nan)
            w = pd.DataFrame(0.0, index=ls.index, columns=ls.columns)
            for t in ls.index:
                row = ls.loc[t]
                inv_row = inv.loc[t]
                for sign, mask_fn in [(1.0, lambda x: x > 0), (-1.0, lambda x: x < 0)]:
                    mask = mask_fn(row)
                    if mask.sum() == 0:
                        continue
                    iv = inv_row[mask].fillna(0.0)
                    s = iv.sum()
                    if s > 0:
                        w.loc[t, mask] = sign * (iv / s)
        else:
            w = pd.DataFrame(0.0, index=ls.index, columns=ls.columns)
            for t in ls.index:
                row = ls.loc[t]
                r = ranks.loc[t]
                for sign, mask_fn in [(1.0, lambda x: x > 0), (-1.0, lambda x: x < 0)]:
                    mask = mask_fn(row)
                    if mask.sum() == 0:
                        continue
                    rr = r[mask].fillna(0.0)
                    s = rr.abs().sum()
                    if s > 0:
                        w.loc[t, mask] = sign * (rr.abs() / s)

        gross = w.abs().sum(axis=1).replace(0, np.nan)
        scale = (self.target_gross / gross).fillna(0.0)
        w = w.mul(scale, axis=0)

        med_close = closes.median(axis=1)
        panic = panic_gate(med_close)
        w = w.mul(panic, axis=0)
        return w.fillna(0.0)

    def generate_signals(self, data: pd.DataFrame) -> pd.Series:
        return pd.Series(0.0, index=data.index)

    def run_cs(
        self,
        panels: Optional[Dict[str, pd.DataFrame]] = None,
        fee_bps: float = 5.0,
        slippage_bps: float = 2.0,
        initial_capital: float = 100_000.0,
    ) -> Dict:
        panels = panels or self.panels
        weights = self.generate_weights(panels)
        closes, _ = align_panels(panels)
        closes = closes.reindex(weights.index).ffill()

        rets = closes.pct_change().fillna(0.0)
        w = weights.shift(1).fillna(0.0)
        port_ret = (w * rets).sum(axis=1)

        turnover = w.diff().abs().sum(axis=1).fillna(0.0)
        cost = turnover * (fee_bps + slippage_bps) / 10_000.0
        port_ret = port_ret - cost

        equity = initial_capital * (1.0 + port_ret).cumprod()
        equity.iloc[0] = initial_capital

        from qaad.core.metrics import full_metrics
        metrics = full_metrics(equity)
        return {"equity": equity, "returns": port_ret, "weights": weights, "metrics": metrics}


class CrossSectionalComposite(CrossSectionalMomentum):
    name = "cs_composite"

    def __init__(
        self,
        panels: Optional[Dict[str, pd.DataFrame]] = None,
        mom_horizon: int = 60,
        resid_horizon: int = 60,
        rev_horizon: int = 5,
        mom_weight: float = 0.5,
        resid_weight: float = 0.3,
        rev_weight: float = 0.2,
        **kwargs,
    ):
        super().__init__(panels=panels, horizon=mom_horizon, **kwargs)
        self.mom_horizon = mom_horizon
        self.resid_horizon = resid_horizon
        self.rev_horizon = rev_horizon
        self.mom_weight = mom_weight
        self.resid_weight = resid_weight
        self.rev_weight = rev_weight

    def _score_matrix(self, closes: pd.DataFrame) -> pd.DataFrame:
        mom = closes.pct_change(self.mom_horizon)
        bench = closes.mean(axis=1)
        resid = pd.DataFrame(index=closes.index, columns=closes.columns, dtype=float)
        for col in closes.columns:
            resid[col] = residual_momentum(closes[col], benchmark=bench, horizon=self.resid_horizon)
        rev = -closes.pct_change(self.rev_horizon)

        def cs_z(df: pd.DataFrame) -> pd.DataFrame:
            mu = df.mean(axis=1)
            sd = df.std(axis=1).replace(0, np.nan)
            return df.sub(mu, axis=0).div(sd, axis=0)

        return (
            self.mom_weight * cs_z(mom)
            + self.resid_weight * cs_z(resid)
            + self.rev_weight * cs_z(rev)
        )
