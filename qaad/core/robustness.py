"""
Robustness diagnostics: real parameter sensitivity and unified evaluation.

Replaces hardcoded sensitivity placeholders with perturbation-based stability
testing across a strategy's numeric parameter neighborhood.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Callable, Dict, Iterable, List, Optional, Sequence, Tuple, Type
import numpy as np
import pandas as pd

from .backtester import run_backtest
from .montecarlo import MonteCarloResult, monte_carlo
from .walkforward import WalkForwardResult, walk_forward


@dataclass
class SensitivityResult:
    base_sharpe: float
    neighbor_sharpes: List[float]
    mean_neighbor_sharpe: float
    min_neighbor_sharpe: float
    degradation: float
    dispersion: float
    sensitivity: float  # normalized in [0, 1]; lower = more stable plateau
    per_param: Dict[str, List[Tuple[Any, float]]] = field(default_factory=dict)

    def summary(self) -> str:
        return (
            f"Base Sharpe {self.base_sharpe:.2f} | "
            f"Neighbor mean {self.mean_neighbor_sharpe:.2f} | "
            f"min {self.min_neighbor_sharpe:.2f} | "
            f"sensitivity {self.sensitivity:.2f}"
        )


def _perturb_value(value: Any, delta: float) -> Any:
    if isinstance(value, bool):
        return None
    if isinstance(value, int):
        new_val = int(round(value * (1.0 + delta)))
        if new_val == value:
            new_val = value + (1 if delta > 0 else -1)
        return max(2, new_val)
    if isinstance(value, float):
        if value == 0.0:
            return None
        new_val = value * (1.0 + delta)
        if not np.isfinite(new_val) or new_val <= 0.0:
            return None
        return float(new_val)
    return None


def _is_valid_param_set(params: Dict[str, Any]) -> bool:
    if "fast" in params and "slow" in params and params["fast"] >= params["slow"]:
        return False
    if "exit_channel" in params and "channel" in params and params["exit_channel"] >= params["channel"]:
        return False
    if "exit_z" in params and "entry_z" in params and params["exit_z"] >= params["entry_z"]:
        return False
    if "lower" in params and "upper" in params and params["lower"] >= params["upper"]:
        return False
    if "cash_gate" in params and not (0.0 <= params["cash_gate"] < 1.0):
        return False
    if "min_weight" in params and not (0.0 <= params["min_weight"] <= 0.5):
        return False
    if "target_vol" in params and not (0.01 <= params["target_vol"] <= 1.0):
        return False
    if "max_leverage" in params and not (0.1 <= params["max_leverage"] <= 5.0):
        return False
    return True


def parameter_sensitivity(
    data: pd.DataFrame,
    strategy_factory: Callable[..., Any],
    base_params: Dict[str, Any],
    perturbations: Sequence[float] = (-0.25, -0.15, 0.15, 0.25),
    fee_bps: float = 4.0,
    slippage_bps: float = 2.5,
    periods_per_year: int = 252,
    param_keys: Optional[Iterable[str]] = None,
) -> SensitivityResult:
    """
    Evaluate Sharpe stability across local perturbations of strategy parameters.

    Returns a normalized ``sensitivity`` score in [0, 1] where 0 means performance
    forms a flat plateau around ``base_params`` and 1 means a brittle cliff.
    """
    base_strat = strategy_factory(**base_params)
    base_bt = run_backtest(
        data,
        base_strat.generate_signals(data),
        fee_bps=fee_bps,
        slippage_bps=slippage_bps,
        periods_per_year=periods_per_year,
    )
    base_sharpe = float(base_bt.metrics.get("sharpe", 0.0))

    keys = list(param_keys) if param_keys is not None else list(base_params.keys())
    neighbor_sharpes: List[float] = []
    per_param: Dict[str, List[Tuple[Any, float]]] = {}

    for key in keys:
        if key not in base_params:
            continue
        base_val = base_params[key]
        entries: List[Tuple[Any, float]] = []
        seen = {base_val}
        for delta in perturbations:
            cand_val = _perturb_value(base_val, delta)
            if cand_val is None or cand_val in seen:
                continue
            cand_params = dict(base_params)
            cand_params[key] = cand_val
            if not _is_valid_param_set(cand_params):
                continue
            seen.add(cand_val)
            try:
                strat = strategy_factory(**cand_params)
                bt = run_backtest(
                    data,
                    strat.generate_signals(data),
                    fee_bps=fee_bps,
                    slippage_bps=slippage_bps,
                    periods_per_year=periods_per_year,
                )
                sh = float(bt.metrics.get("sharpe", 0.0))
                if np.isfinite(sh):
                    neighbor_sharpes.append(sh)
                    entries.append((cand_val, sh))
            except Exception:
                continue
        if entries:
            per_param[key] = entries

    if not neighbor_sharpes:
        return SensitivityResult(
            base_sharpe=base_sharpe,
            neighbor_sharpes=[],
            mean_neighbor_sharpe=base_sharpe,
            min_neighbor_sharpe=base_sharpe,
            degradation=0.0 if base_sharpe > 0 else 1.0,
            dispersion=0.0,
            sensitivity=0.5 if base_sharpe > 0 else 0.85,
            per_param=per_param,
        )

    arr = np.asarray(neighbor_sharpes, dtype=float)
    mean_sh = float(np.mean(arr))
    min_sh = float(np.min(arr))
    std_sh = float(np.std(arr, ddof=0))

    denom = max(abs(base_sharpe), 0.35)
    degradation = float(np.clip(max(0.0, base_sharpe - mean_sh) / denom, 0.0, 1.0))
    dispersion = float(np.clip(std_sh / max(abs(mean_sh), abs(base_sharpe), 0.35), 0.0, 1.0))

    # Worse-side tail drop relative to base Sharpe.
    tail_drop = float(np.clip(max(0.0, base_sharpe - min_sh) / (1.5 * denom), 0.0, 1.0))
    sensitivity = 0.45 * degradation + 0.35 * dispersion + 0.20 * tail_drop

    # Non-positive baseline strategies cannot earn a "stable plateau" bonus.
    if base_sharpe <= 0.0:
        sensitivity = max(sensitivity, 0.65)
    elif base_sharpe < 0.3:
        sensitivity = max(sensitivity, 0.45)

    return SensitivityResult(
        base_sharpe=base_sharpe,
        neighbor_sharpes=neighbor_sharpes,
        mean_neighbor_sharpe=mean_sh,
        min_neighbor_sharpe=min_sh,
        degradation=degradation,
        dispersion=dispersion,
        sensitivity=float(np.clip(sensitivity, 0.0, 1.0)),
        per_param=per_param,
    )


def evaluate_robustness(
    data: pd.DataFrame,
    strategy_factory: Callable[..., Any],
    base_params: Dict[str, Any],
    train_bars: int = 504,
    test_bars: int = 126,
    step_bars: Optional[int] = 126,
    mc_paths: int = 80,
    mc_block_size: int = 21,
    fee_bps: float = 4.0,
    slippage_bps: float = 2.5,
    periods_per_year: int = 252,
    seed: int = 99,
) -> Dict[str, Any]:
    """Run walk-forward, Monte-Carlo, and parameter sensitivity together."""
    strat = strategy_factory(**base_params)
    wf: WalkForwardResult = walk_forward(
        data,
        signal_fn=strat.generate_signals,
        train_bars=train_bars,
        test_bars=test_bars,
        step_bars=step_bars,
        fee_bps=fee_bps,
        slippage_bps=slippage_bps,
        periods_per_year=periods_per_year,
    )
    mc: MonteCarloResult = monte_carlo(
        data,
        signal_fn=strat.generate_signals,
        n_paths=mc_paths,
        block_size=mc_block_size,
        fee_bps=fee_bps,
        slippage_bps=slippage_bps,
        periods_per_year=periods_per_year,
        seed=seed,
    )
    sens: SensitivityResult = parameter_sensitivity(
        data,
        strategy_factory=strategy_factory,
        base_params=base_params,
        fee_bps=fee_bps,
        slippage_bps=slippage_bps,
        periods_per_year=periods_per_year,
    )
    return {
        "walk_forward": wf,
        "monte_carlo": mc,
        "sensitivity": sens,
        "robustness_metrics": {
            "walk_forward_ratio": wf.oos_is_ratio,
            "oos_sharpe": wf.avg_oos_sharpe,
            "positive_fold_frac": wf.positive_fold_frac,
            "param_sensitivity": sens.sensitivity,
            "mc_sharpe_p5": mc.sharpe_p5,
            "mc_sharpe_cvar_p5": mc.sharpe_cvar_p5,
            "mc_maxdd_p95": mc.maxdd_p95,
            "mc_prob_positive": mc.prob_positive_sharpe,
        },
    }
