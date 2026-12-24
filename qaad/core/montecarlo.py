"""
Monte-Carlo robustness engine.

Block-bootstrap the return series (preserves volatility clustering)
and re-run a strategy on many synthetic paths.  The 5th-percentile
Sharpe / MaxDD / Calmar become the true stress-test numbers.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable, Dict, List, Optional, Any
import numpy as np
import pandas as pd

from .backtester import run_backtest, BacktestResult
from .metrics import full_metrics


@dataclass
class MonteCarloResult:
    n_paths: int
    sharpe_dist: np.ndarray
    maxdd_dist: np.ndarray
    calmar_dist: np.ndarray
    cagr_dist: np.ndarray
    sharpe_mean: float = 0.0
    sharpe_p5: float = 0.0
    sharpe_p50: float = 0.0
    sharpe_cvar_p5: float = 0.0
    prob_positive_sharpe: float = 0.0
    maxdd_mean: float = 0.0
    maxdd_p95: float = 0.0
    calmar_p5: float = 0.0
    cagr_p5: float = 0.0
    meta: Dict[str, Any] = field(default_factory=dict)

    def summary(self) -> str:
        lines = [
            "=== Monte-Carlo Robustness ===",
            f"Paths            {self.n_paths:>6d}",
            f"Sharpe mean      {self.sharpe_mean:>8.2f}",
            f"Sharpe 5th pct   {self.sharpe_p5:>8.2f}",
            f"Sharpe CVaR 5%   {self.sharpe_cvar_p5:>8.2f}",
            f"Sharpe median    {self.sharpe_p50:>8.2f}",
            f"P(Sharpe > 0)    {self.prob_positive_sharpe:>8.1%}",
            f"MaxDD mean       {self.maxdd_mean:>8.1%}",
            f"MaxDD 95th pct   {self.maxdd_p95:>8.1%}",
            f"Calmar 5th pct   {self.calmar_p5:>8.2f}",
            f"CAGR 5th pct     {self.cagr_p5:>8.1%}",
        ]
        return "\n".join(lines)


def _block_bootstrap_returns(
    returns: pd.Series,
    block_size: int = 21,
    n_paths: int = 200,
    seed: Optional[int] = 42,
) -> np.ndarray:
    """Circular block bootstrap. Returns array of shape (n_paths, n_obs)."""
    rng = np.random.default_rng(seed)
    r = returns.fillna(0.0).to_numpy(dtype=float)
    n = len(r)
    if n == 0:
        raise ValueError("returns must be non-empty")
    eff_block = max(1, min(block_size, n))
    n_blocks = int(np.ceil(n / eff_block))

    paths = np.empty((n_paths, n), dtype=float)
    for i in range(n_paths):
        starts = rng.integers(0, n, size=n_blocks)
        chunks = []
        for s in starts:
            chunk = r[s : s + eff_block]
            if len(chunk) < eff_block:
                chunk = np.concatenate([chunk, r[: eff_block - len(chunk)]])
            chunks.append(chunk)
        paths[i] = np.concatenate(chunks)[:n]
    return paths


def monte_carlo(
    data: pd.DataFrame,
    signal_fn: Callable[[pd.DataFrame], pd.Series],
    n_paths: int = 200,
    block_size: int = 21,
    fee_bps: float = 5.0,
    slippage_bps: float = 2.0,
    periods_per_year: int = 252,
    seed: Optional[int] = 42,
    price_col: str = "close",
) -> MonteCarloResult:
    """
    1. Extract original returns.
    2. Block-bootstrap many synthetic return paths.
    3. Rebuild a synthetic price series for each path.
    4. Re-generate signals on the synthetic OHLCV and backtest.
    5. Collect the distribution of key metrics including left-tail statistics.
    """
    if n_paths <= 0:
        raise ValueError("n_paths must be positive")
    price = pd.to_numeric(data[price_col], errors="coerce").astype(float)
    orig_ret = price.pct_change().replace([np.inf, -np.inf], np.nan).fillna(0.0)

    boot_rets = _block_bootstrap_returns(
        orig_ret, block_size=block_size, n_paths=n_paths, seed=seed
    )

    sharpes, maxdds, calmars, cagrs = [], [], [], []
    rng = np.random.default_rng(None if seed is None else seed + 1)
    vol_arr = data.get("volume", pd.Series(1.0, index=data.index)).to_numpy(dtype=float)

    for i in range(n_paths):
        path_ret = np.clip(boot_rets[i], -0.95, 10.0)
        syn_close = price.iloc[0] * np.cumprod(1.0 + path_ret)
        syn_open = np.roll(syn_close, 1)
        syn_open[0] = price.iloc[0]
        noise = rng.uniform(0.001, 0.006, size=len(syn_close))
        syn_high = np.maximum(syn_close, syn_open) * (1.0 + noise)
        syn_low = np.minimum(syn_close, syn_open) * (1.0 - noise)

        syn_data = pd.DataFrame(
            {
                "open": syn_open,
                "high": syn_high,
                "low": syn_low,
                "close": syn_close,
                "volume": vol_arr,
            },
            index=data.index,
        )

        try:
            signal = signal_fn(syn_data)
            bt = run_backtest(
                syn_data,
                signal,
                fee_bps=fee_bps,
                slippage_bps=slippage_bps,
                periods_per_year=periods_per_year,
            )
            m = bt.metrics
            sharpes.append(m.get("sharpe", 0.0))
            maxdds.append(m.get("max_drawdown", 0.0))
            calmars.append(m.get("calmar", 0.0))
            cagrs.append(m.get("cagr", 0.0))
        except Exception:
            sharpes.append(0.0)
            maxdds.append(0.5)
            calmars.append(0.0)
            cagrs.append(0.0)

    sharpes_arr = np.asarray(sharpes, dtype=float)
    maxdds_arr = np.asarray(maxdds, dtype=float)
    calmars_arr = np.asarray(calmars, dtype=float)
    cagrs_arr = np.asarray(cagrs, dtype=float)

    p5 = float(np.percentile(sharpes_arr, 5))
    tail = sharpes_arr[sharpes_arr <= p5]
    cvar_p5 = float(np.mean(tail)) if len(tail) > 0 else p5

    return MonteCarloResult(
        n_paths=n_paths,
        sharpe_dist=sharpes_arr,
        maxdd_dist=maxdds_arr,
        calmar_dist=calmars_arr,
        cagr_dist=cagrs_arr,
        sharpe_mean=float(np.mean(sharpes_arr)),
        sharpe_p5=p5,
        sharpe_p50=float(np.percentile(sharpes_arr, 50)),
        sharpe_cvar_p5=cvar_p5,
        prob_positive_sharpe=float(np.mean(sharpes_arr > 0.0)),
        maxdd_mean=float(np.mean(maxdds_arr)),
        maxdd_p95=float(np.percentile(maxdds_arr, 95)),
        calmar_p5=float(np.percentile(calmars_arr, 5)),
        cagr_p5=float(np.percentile(cagrs_arr, 5)),
        meta={"block_size": block_size, "seed": seed},
    )
