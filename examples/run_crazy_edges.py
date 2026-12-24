#!/usr/bin/env python
"""
Compare the new high-conviction / "crazy" edges against the classic advanced sleeves.

Usage:
    python examples/run_crazy_edges.py
    python examples/run_crazy_edges.py --seed 123 --bars 3000
"""

from __future__ import annotations

import argparse
import warnings
warnings.filterwarnings("ignore")

from rich.console import Console
from rich.table import Table

from qaad.utils.data import make_regime_switching_ohlcv, make_garch_ohlcv
from qaad.strategies import (
    TrendFollowingVolTarget,
    MultiFactorMomentum,
    ResidualMeanReversion,
    AdaptiveKalmanTrend,
    VolatilityRiskPremium,
    MetaLabelledTrend,
    ResidualMomentumHybrid,
    OrderFlowImbalance,
    FundingCarry,
    CrashProtectionOverlay,
    AdaptiveRegimeEnsemble,
)

console = Console()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--bars", type=int, default=2500)
    parser.add_argument("--data", choices=["regime", "garch"], default="regime")
    args = parser.parse_args()

    if args.data == "garch":
        data = make_garch_ohlcv(n=args.bars, seed=args.seed)
        console.print(f"[bold]GARCH synthetic data[/]  n={args.bars}  seed={args.seed}")
    else:
        data = make_regime_switching_ohlcv(n=args.bars, seed=args.seed)
        console.print(f"[bold]Regime-switching data[/]  n={args.bars}  seed={args.seed}")

    strats = [
        ("Classic Trend+Vol", TrendFollowingVolTarget()),
        ("Multi-Factor Mom", MultiFactorMomentum()),
        ("Residual MR", ResidualMeanReversion()),
        ("Kalman Adaptive Trend", AdaptiveKalmanTrend()),
        ("Vol Risk Premium", VolatilityRiskPremium()),
        ("Meta-Labelled Trend", MetaLabelledTrend()),
        ("Residual+Mom Hybrid", ResidualMomentumHybrid()),
        ("Order-Flow Imbalance", OrderFlowImbalance()),
        ("Funding / Basis Carry", FundingCarry()),
        ("Crash Protection", CrashProtectionOverlay()),
        ("Full Adaptive Ensemble", AdaptiveRegimeEnsemble(use_crazy=True)),
    ]

    table = Table(title="Crazy Edges vs Classic Advanced")
    table.add_column("Strategy", style="cyan")
    table.add_column("Sharpe", justify="right")
    table.add_column("Sortino", justify="right")
    table.add_column("CAGR", justify="right")
    table.add_column("MaxDD", justify="right")
    table.add_column("PF", justify="right")
    table.add_column("Score", justify="right")
    table.add_column("Trades", justify="right")

    results = []
    for label, s in strats:
        bt = s.run(data, fee_bps=2.5, slippage_bps=1.5)
        sc = s.score(data, fee_bps=2.5, slippage_bps=1.5)
        m = bt.metrics
        results.append((label, m, sc.total))
        table.add_row(
            label,
            f"{m['sharpe']:.2f}",
            f"{m['sortino']:.2f}",
            f"{m['cagr']:.1%}",
            f"{m['max_drawdown']:.1%}",
            f"{m['profit_factor']:.2f}",
            f"{sc.total:.1f}",
            f"{int(m.get('trades', 0))}",
        )

    console.print(table)

    ranked = sorted(results, key=lambda x: x[2], reverse=True)
    console.print("\n[bold green]Top by Algo Level Score[/]")
    for i, (label, m, score) in enumerate(ranked[:5], 1):
        console.print(f"  {i}. {label:28s}  Score={score:5.1f}  Sharpe={m['sharpe']:6.2f}")


if __name__ == "__main__":
    main()
