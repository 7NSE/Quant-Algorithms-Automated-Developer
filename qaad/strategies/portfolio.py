"""
Portfolio combiner — blend single-asset ensemble with cross-sectional sleeve.
"""

from __future__ import annotations

from typing import Dict, Optional
import numpy as np
import pandas as pd

from .base import Strategy
from .adaptive_ensemble import AdaptiveRegimeEnsemble
from .cross_section import CrossSectionalMomentum, CrossSectionalComposite, align_panels
from qaad.core.regime import panic_gate


class EnsembleWithCrossSection(Strategy):
    name = "ensemble_with_cs"

    def __init__(
        self,
        panels: Optional[Dict[str, pd.DataFrame]] = None,
        benchmark: Optional[str] = None,
        cs_weight: float = 0.4,
        cs_horizon: int = 60,
        cs_mode: str = "momentum",
        target_vol: float = 0.11,
        max_leverage: float = 1.8,
        **kwargs,
    ):
        super().__init__(**kwargs)
        self.panels = panels
        self.benchmark = benchmark
        self.cs_weight = float(np.clip(cs_weight, 0.0, 1.0))
        self.cs_horizon = cs_horizon
        self.cs_mode = cs_mode
        self.target_vol = target_vol
        self.max_leverage = max_leverage
        self.ensemble = AdaptiveRegimeEnsemble(
            target_vol=target_vol, max_leverage=max_leverage,
        )

    def _make_cs(self, panels: Dict[str, pd.DataFrame]):
        if self.cs_mode == "residual":
            return CrossSectionalMomentum(
                panels=panels, horizon=self.cs_horizon,
                weighting="inv_vol", use_residual=True, target_gross=1.0,
            )
        if self.cs_mode == "composite":
            return CrossSectionalComposite(
                panels=panels, weighting="inv_vol", target_gross=1.0,
            )
        return CrossSectionalMomentum(
            panels=panels, horizon=self.cs_horizon,
            weighting="inv_vol", target_gross=1.0,
        )

    def generate_signals(self, data: pd.DataFrame) -> pd.Series:
        return self.ensemble.generate_signals(data)

    def generate_portfolio_weights(
        self,
        panels: Optional[Dict[str, pd.DataFrame]] = None,
    ) -> pd.DataFrame:
        panels = panels or self.panels
        if not panels:
            raise ValueError("panels required")

        closes, _ = align_panels(panels)
        symbols = list(closes.columns)
        bench = self.benchmark or symbols[0]
        if bench not in panels:
            bench = symbols[0]

        cs = self._make_cs(panels)
        w_cs = cs.generate_weights(panels)

        bench_data = panels[bench].reindex(w_cs.index).ffill()
        sa_signal = self.ensemble.generate_signals(bench_data)
        w_sa = pd.DataFrame(0.0, index=w_cs.index, columns=symbols)
        if bench in w_sa.columns:
            w_sa[bench] = sa_signal.reindex(w_sa.index).fillna(0.0)

        alpha = self.cs_weight
        w = alpha * w_cs + (1.0 - alpha) * w_sa

        med = closes.median(axis=1).reindex(w.index).ffill()
        panic = panic_gate(med)
        w = w.mul(panic, axis=0)

        gross = w.abs().sum(axis=1).replace(0, np.nan)
        scale = (self.max_leverage / gross).clip(upper=1.0).fillna(1.0)
        w = w.mul(scale, axis=0)
        return w.fillna(0.0)

    def run_portfolio(
        self,
        panels: Optional[Dict[str, pd.DataFrame]] = None,
        fee_bps: float = 4.0,
        slippage_bps: float = 2.5,
        initial_capital: float = 100_000.0,
    ) -> Dict:
        panels = panels or self.panels
        weights = self.generate_portfolio_weights(panels)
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
        return {
            "equity": equity,
            "returns": port_ret,
            "weights": weights,
            "metrics": full_metrics(equity),
        }
