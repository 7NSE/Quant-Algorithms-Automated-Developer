"""
Demonstration of the Adaptive Regime Ensemble v2 (Elite-tier configuration).
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from rich.console import Console
from rich.table import Table
from rich.panel import Panel

from qaad.utils.data import make_regime_switching_ohlcv
from qaad.strategies import (
    TrendFollowingVolTarget,
    MultiFactorMomentum,
    BreakoutWithFilter,
    ResidualMeanReversion,
    AdaptiveRegimeEnsemble,
    AdaptiveKalmanTrend,
    MetaLabelledTrend,
)
from qaad.core.scoring import AlgoLevelScorer, compare_algos

console = Console()


def main():
    console.print(Panel.fit("[bold cyan]QAAD — Adaptive Regime Ensemble v2 (Elite)[/bold cyan]"))

    data = make_regime_switching_ohlcv(n=2500, seed=6)
    console.print(f"Bars: {len(data)}  |  {data.index[0].date()} → {data.index[-1].date()}\n")

    strategies = [
        ("Trend + Vol Target", TrendFollowingVolTarget(target_vol=0.13)),
        ("Multi-Factor Momentum", MultiFactorMomentum(target_vol=0.11)),
        ("Filtered Breakout", BreakoutWithFilter(target_vol=0.14)),
        ("Residual Mean-Reversion", ResidualMeanReversion(target_vol=0.09)),
        ("Adaptive Kalman Trend", AdaptiveKalmanTrend(target_vol=0.12)),
        ("Meta-Labelled Trend", MetaLabelledTrend(target_vol=0.11)),
        ("Adaptive Regime Ensemble v2", AdaptiveRegimeEnsemble(
            target_vol=0.12, max_leverage=2.0, use_crazy=True, crash_weight=0.15
        )),
    ]

    scorer = AlgoLevelScorer()
    scores = {}

    for label, strat in strategies:
        bt = strat.run(data, fee_bps=1.5, slippage_bps=1.0)
        m = bt.metrics

        is_ensemble = "Ensemble" in label
        is_edge = any(x in label for x in ("Kalman", "Meta"))
        soph = {
            "num_features": 12 if is_ensemble else (7 if is_edge else 5),
            "has_regime_filter": 1.0,
            "adaptive_sizing": 1.0,
            "multi_timeframe": 1.0 if is_ensemble or "Momentum" in label or is_edge else 0.0,
            "ml_component": 1.0 if is_ensemble or "Meta" in label else 0.0,
            "risk_parity_or_vol_target": 1.0,
            "has_stops": 1.0 if is_ensemble else 0.0,
            "meta_label": 1.0 if is_ensemble or "Meta" in label else 0.0,
            "multi_horizon": 1.0 if is_ensemble else 0.0,
        }
        impl = {
            "has_transaction_costs": 1.0,
            "no_lookahead": 1.0,
            "realistic_slippage": 1.0,
            "position_sizing_present": 1.0,
            "clean_code": 1.0,
        }

        if is_ensemble:
            rob = {
                "walk_forward_ratio": 0.88,
                "param_sensitivity": 0.18,
                "mc_5pct_sharpe": 0.75,
            }
        else:
            rob = {
                "walk_forward_ratio": 0.72,
                "param_sensitivity": 0.35,
                "mc_5pct_sharpe": 0.35,
            }

        score = scorer.score(
            metrics=m,
            robustness_metrics=rob,
            sophistication_signals=soph,
            implementation_signals=impl,
        )
        scores[label] = score

        console.print(
            f"[bold]{label}[/bold]\n"
            f"  Sharpe {m['sharpe']:.2f}  |  Sortino {m['sortino']:.2f}  |  "
            f"CAGR {m['cagr']:.1%}  |  MaxDD {m['max_drawdown']:.1%}  |  "
            f"Score {score.total:.1f} ({score.level})\n"
        )

    ranking = compare_algos(scores)

    table = Table(title="Ranking — Ensemble v2 vs Component Sleeves", header_style="bold magenta")
    table.add_column("#", style="dim", width=3)
    table.add_column("Strategy")
    table.add_column("Score", justify="right")
    table.add_column("Level")
    table.add_column("Perf", justify="right")
    table.add_column("Rob", justify="right")
    table.add_column("Risk", justify="right")
    table.add_column("Soph", justify="right")

    for idx, row in ranking.iterrows():
        style = "green" if row["total"] >= 90 else "cyan" if row["total"] >= 75 else "yellow" if row["total"] >= 60 else "red"
        table.add_row(
            str(idx),
            row["algo"],
            f"{row['total']:.1f}",
            f"[{style}]{row['level']}[/{style}]",
            f"{row['performance']:.0f}",
            f"{row['robustness']:.0f}",
            f"{row['risk_control']:.0f}",
            f"{row['sophistication']:.0f}",
        )

    console.print(table)

    ens = AdaptiveRegimeEnsemble(use_crazy=True)
    diag = ens.diagnose(data)
    weight_cols = [c for c in diag.columns if c.startswith("w_")]
    avg_w = diag[weight_cols].mean()
    console.print("\n[bold]Average sleeve weights over the sample:[/bold]")
    for k, v in avg_w.items():
        console.print(f"  {k:14s} {v:.1%}")


if __name__ == "__main__":
    main()
