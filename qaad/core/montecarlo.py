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
            f"Sharpe median    {self.sharpe_p50:>8.2f}",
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
    r = returns.fillna(0.0).to_numpy()
    n = len(r)
    n_blocks = int(np.ceil(n / block_size))

    paths = np.empty((n_paths, n))
    for i in range(n_paths):
        starts = rng.integers(0, n, size=n_blocks)
        chunks = []
        for s in starts:
            chunk = r[s : s + block_size]
            if len(chunk) < block_size:
                chunk = np.concatenate([chunk, r[: block_size - len(chunk)]])
            chunks.append(chunk)
        path = np.concatenate(chunks)[:n]
        paths[i] = path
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
    5. Collect the distribution of key metrics.
    """
    price = data[price_col].astype(float)
    orig_ret = price.pct_change().fillna(0.0)

    boot_rets = _block_bootstrap_returns(
        orig_ret, block_size=block_size, n_paths=n_paths, seed=seed
    )

    sharpes, maxdds, calmars, cagrs = [], [], [], []
    rng = np.random.default_rng(seed + 1)

    for i in range(n_paths):
        syn_close = price.iloc[0] * np.cumprod(1.0 + boot_rets[i])
        noise = rng.uniform(0.001, 0.006, size=len(syn_close))
        syn_high = syn_close * (1.0 + noise)
        syn_low = syn_close * (1.0 - noise)
        syn_open = np.roll(syn_close, 1)
        syn_open[0] = price.iloc[0]

        syn_data = pd.DataFrame(
            {
                "open": syn_open,
                "high": syn_high,
                "low": syn_low,
                "close": syn_close,
                "volume": data.get("volume", pd.Series(1.0, index=data.index)).values,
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

    sharpes = np.asarray(sharpes)
    maxdds = np.asarray(maxdds)
    calmars = np.asarray(calmars)
    cagrs = np.asarray(cagrs)

    return MonteCarloResult(
        n_paths=n_paths,
        sharpe_dist=sharpes,
        maxdd_dist=maxdds,
        calmar_dist=calmars,
        cagr_dist=cagrs,
        sharpe_mean=float(np.mean(sharpes)),
        sharpe_p5=float(np.percentile(sharpes, 5)),
        sharpe_p50=float(np.percentile(sharpes, 50)),
        maxdd_mean=float(np.mean(maxdds)),
        maxdd_p95=float(np.percentile(maxdds, 95)),
        calmar_p5=float(np.percentile(calmars, 5)),
        cagr_p5=float(np.percentile(cagrs, 5)),
        meta={"block_size": block_size, "seed": seed},
    )
