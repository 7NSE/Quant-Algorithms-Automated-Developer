"""
Run 120+ statistical diagnostics across strategies and a 10-seed x 5-scenario
reality stress matrix (6,000+ individual stat evaluations).
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import pandas as pd
from rich.console import Console
from rich.panel import Panel
from rich.table import Table

from qaad.core.diagnostics import compute_100plus_stats
from qaad.core.reality_sim import make_realistic_multi_asset_market, run_realistic_backtest
from qaad.strategies import (
    AdaptiveRegimeEnsemble,
    BreakoutWithFilter,
    CrossSectionalMomentum,
    MultiAssetAlphaPortfolio,
    MultiFactorMomentum,
    ResidualMeanReversion,
    SMACrossover,
    TrendFollowingVolTarget,
)

console = Console()


def main():
    console.print(Panel.fit("[bold cyan]QAAD — 120+ Statistical Diagnostics & Stress Matrix[/bold cyan]"))

    panels = make_realistic_multi_asset_market(n_bars=2520, seed=7, scenario="normal")
    eq_us = panels["EQ_US"]
    idx, cols = eq_us.index, list(panels.keys())
    bench_rets = eq_us["close"].pct_change().fillna(0.0)

    def single_w(sig: pd.Series) -> pd.DataFrame:
        w = pd.DataFrame(0.0, index=idx, columns=cols)
        w["EQ_US"] = sig.reindex(idx).fillna(0.0)
        return w

    strategies = [
        ("MultiAssetAlphaPortfolio", MultiAssetAlphaPortfolio(panels=panels, target_vol=0.12).generate_portfolio_weights(panels)),
        ("AdaptiveEnsemble(crazy)", single_w(AdaptiveRegimeEnsemble(target_vol=0.12, max_leverage=1.8, use_crazy=True).generate_signals(eq_us))),
        ("AdaptiveEnsemble(core)", single_w(AdaptiveRegimeEnsemble(target_vol=0.12, max_leverage=1.8).generate_signals(eq_us))),
        ("TrendFollowingVolTarget", single_w(TrendFollowingVolTarget(target_vol=0.12).generate_signals(eq_us))),
        ("MultiFactorMomentum", single_w(MultiFactorMomentum(target_vol=0.10).generate_signals(eq_us))),
        ("BreakoutWithFilter", single_w(BreakoutWithFilter(target_vol=0.14).generate_signals(eq_us))),
        ("ResidualMeanReversion", single_w(ResidualMeanReversion(target_vol=0.08).generate_signals(eq_us))),
        ("CrossSectionalMom12", CrossSectionalMomentum(panels=panels, horizon=63, weighting="inv_vol", target_gross=1.2).generate_weights(panels)),
        ("SMACrossover(10/40)", single_w(SMACrossover(fast=10, slow=40).generate_signals(eq_us))),
        ("BuyHold_EQ_US", single_w(pd.Series(1.0, index=idx))),
    ]

    all_stats = {}
    summary = Table(title="Strategy Comparison (Key Highlights from 120+ Stats)", header_style="bold magenta")
    summary.add_column("Strategy")
    summary.add_column("#Stats", justify="right")
    summary.add_column("Sharpe", justify="right")
    summary.add_column("Lo Sh", justify="right")
    summary.add_column("Sortino", justify="right")
    summary.add_column("Calmar", justify="right")
    summary.add_column("Martin", justify="right")
    summary.add_column("Omega", justify="right")
    summary.add_column("MaxDD", justify="right")
    summary.add_column("CVaR95", justify="right")
    summary.add_column("PSR>0", justify="right")
    summary.add_column("DSR", justify="right")
    summary.add_column("Recov", justify="right")
    summary.add_column("Alpha", justify="right")

    for name, w in strategies:
        bt = run_realistic_backtest(panels, w, delay_bars=1, cost_multiplier=1.0)
        st = compute_100plus_stats(
            returns=bt.returns,
            equity=bt.equity,
            weights=bt.weights,
            benchmark_returns=bench_rets,
            costs=bt.costs,
            n_trials=len(strategies),
        )
        all_stats[name] = st
        summary.add_row(
            name,
            str(len(st)),
            f"{st['sharpe']:+.2f}",
            f"{st['sharpe_lo_adjusted']:+.2f}",
            f"{st['sortino']:+.2f}",
            f"{st['calmar']:+.2f}",
            f"{st['martin_ratio']:+.2f}",
            f"{st['omega_0']:.2f}",
            f"{st['max_drawdown']:.1%}",
            f"{st['cvar_95']:.2%}",
            f"{st['psr_gt0']:.1%}",
            f"{st['dsr_prob']:.1%}",
            f"{st['recovery_factor']:.2f}",
            f"{st['alpha_ann_vs_benchmark']:+.1%}",
        )

    console.print(summary)

    # Full 120+ stat printout for flagship MultiAssetAlphaPortfolio
    flag = all_stats["MultiAssetAlphaPortfolio"]
    console.print(f"\n[bold cyan]Full Stat Battery — MultiAssetAlphaPortfolio ({len(flag)} finite stats)[/bold cyan]")
    items = list(flag.items())
    detail = Table(show_header=True, header_style="bold green")
    detail.add_column("Metric A")
    detail.add_column("Value", justify="right")
    detail.add_column("Metric B")
    detail.add_column("Value", justify="right")
    detail.add_column("Metric C")
    detail.add_column("Value", justify="right")

    for i in range(0, len(items), 3):
        row = []
        for k, v in items[i : i + 3]:
            row.extend([k, f"{v:.4f}"])
        while len(row) < 6:
            row.extend(["", ""])
        detail.add_row(*row)
    console.print(detail)

    # 10-seed x 5-scenario stress matrix (50 simulations x 120+ stats)
    seeds = [1, 7, 13, 21, 42, 64, 99, 123, 256, 2024]
    scenarios = ["normal", "crash", "stagflation", "chop", "gbm"]
    total_evals = 0
    matrix = Table(title="MultiAssetAlphaPortfolio — 10-Seed × 5-Scenario Stress Matrix", header_style="bold yellow")
    matrix.add_column("Scenario")
    matrix.add_column("Avg Sh", justify="right")
    matrix.add_column("Avg Sor", justify="right")
    matrix.add_column("Avg CAGR", justify="right")
    matrix.add_column("Avg DD", justify="right")
    matrix.add_column("Avg CVaR95", justify="right")
    matrix.add_column("Avg PSR>0", justify="right")
    matrix.add_column("Avg DSR", justify="right")
    matrix.add_column("Sh>0 %", justify="right")
    matrix.add_column("DD<20% %", justify="right")

    for scen in scenarios:
        batch = []
        for sd in seeds:
            p = make_realistic_multi_asset_market(n_bars=2520, seed=sd, scenario=scen)
            ma = MultiAssetAlphaPortfolio(panels=p, target_vol=0.12)
            bt = run_realistic_backtest(p, ma.generate_portfolio_weights(p))
            st = compute_100plus_stats(bt.returns, bt.equity, bt.weights, costs=bt.costs, n_trials=10)
            total_evals += len(st)
            batch.append(st)
        matrix.add_row(
            scen,
            f"{np.mean([b['sharpe'] for b in batch]):+.2f}",
            f"{np.mean([b['sortino'] for b in batch]):+.2f}",
            f"{np.mean([b['cagr'] for b in batch]):+.1%}",
            f"{np.mean([b['max_drawdown'] for b in batch]):.1%}",
            f"{np.mean([b['cvar_95'] for b in batch]):.2%}",
            f"{np.mean([b['psr_gt0'] for b in batch]):.1%}",
            f"{np.mean([b['dsr_prob'] for b in batch]):.1%}",
            f"{np.mean([b['sharpe'] > 0.0 for b in batch]):.0%}",
            f"{np.mean([b['max_drawdown'] < 0.20 for b in batch]):.0%}",
        )

    console.print()
    console.print(matrix)
    console.print(
        f"\n[bold green]Verified:[/bold green] {len(flag)} distinct stats/run × "
        f"{len(strategies)} strategies + {len(seeds) * len(scenarios)} stress runs "
        f"= [bold]{total_evals + sum(len(v) for v in all_stats.values()):,}[/bold] finite stat evaluations."
    )


if __name__ == "__main__":
    main()
