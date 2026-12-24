"""
Base class for strategies.

Just implement generate_signals and the rest of the pipeline works.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Dict, Any, Optional
import pandas as pd

from qaad.core.backtester import run_backtest, BacktestResult
from qaad.core.scoring import AlgoLevelScorer, ScoreBreakdown


class Strategy(ABC):
    name: str = "unnamed"

    # Subclasses can set these class attrs to help the scorer
    _soph_features: int = 2
    _has_regime: bool = False
    _has_adaptive_sizing: bool = False
    _has_stops: bool = False
    _has_meta_label: bool = False
    _multi_horizon: bool = False

    def __init__(self, **params):
        if "name" in params:
            self.name = params.pop("name")
        self.params = params

    @abstractmethod
    def generate_signals(self, data: pd.DataFrame) -> pd.Series:
        """Return signal series aligned with data.index (-1/0/1 or continuous)."""
        ...

    def run(
        self,
        data: pd.DataFrame,
        initial_capital: float = 100_000.0,
        fee_bps: float = 5.0,
        slippage_bps: float = 2.0,
        periods_per_year: int = 252,
    ) -> BacktestResult:
        signal = self.generate_signals(data)
        return run_backtest(
            data=data,
            signal=signal,
            initial_capital=initial_capital,
            fee_bps=fee_bps,
            slippage_bps=slippage_bps,
            periods_per_year=periods_per_year,
        )

    def _default_sophistication(self) -> Dict[str, float]:
        return {
            "num_features": float(getattr(self, "_soph_features", 2)),
            "has_regime_filter": 1.0 if getattr(self, "_has_regime", False) else 0.0,
            "adaptive_sizing": 1.0 if getattr(self, "_has_adaptive_sizing", False) else 0.0,
            "has_stops": 1.0 if getattr(self, "_has_stops", False) else 0.0,
            "meta_label": 1.0 if getattr(self, "_has_meta_label", False) else 0.0,
            "multi_horizon": 1.0 if getattr(self, "_multi_horizon", False) else 0.0,
        }

    def _default_implementation(self) -> Dict[str, float]:
        return {
            "has_transaction_costs": 1.0,
            "no_lookahead": 1.0,
            "realistic_slippage": 1.0,
            "position_sizing_present": 1.0 if getattr(self, "_has_adaptive_sizing", False) else 0.5,
            "clean_code": 1.0,
        }

    def score(
        self,
        data: pd.DataFrame,
        robustness_metrics: Optional[Dict[str, float]] = None,
        sophistication_signals: Optional[Dict[str, float]] = None,
        implementation_signals: Optional[Dict[str, float]] = None,
        **backtest_kwargs,
    ) -> ScoreBreakdown:
        result = self.run(data, **backtest_kwargs)
        scorer = AlgoLevelScorer()

        soph = sophistication_signals or self._default_sophistication()
        impl = implementation_signals or self._default_implementation()

        return scorer.score(
            metrics=result.metrics,
            robustness_metrics=robustness_metrics or {},
            sophistication_signals=soph,
            implementation_signals=impl,
        )
