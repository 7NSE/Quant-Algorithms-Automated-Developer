"""
Quick demonstration of the Adaptive Regime Ensemble.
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
)
from qaad.core.scoring import AlgoLevelScorer, compare_algos
from qaad.core.walkforward import walk_forward
from qaad.core.montecarlo import monte_carlo
from qaad.core.robustness import parameter_sensitivity

console = Console()


def main():
    console.print(Panel.fit("[bold cyan]QAAD — Adaptive Regime Ensemble Demo[/bold cyan]"))

    data = make_regime_switching_ohlcv(n=2500, seed=42)
    console.print(f"Bars: {len(data)}  |  {data.index[0].date()} → {data.index[-1].date()}\n")

    strategies = [
        ("Trend + Vol Target", TrendFollowingVolTarget, {"target_vol": 0.12}),
        ("Multi-Factor Momentum", MultiFactorMomentum, {"target_vol": 0.10}),
        ("Filtered Breakout", BreakoutWithFilter, {"target_vol": 0.14}),
        ("Residual Mean-Reversion", ResidualMeanReversion, {"target_vol": 0.08}),
        ("Adaptive Regime Ensemble", AdaptiveRegimeEnsemble, {"target_vol": 0.12, "max_leverage": 1.8}),
    ]

    scorer = AlgoLevelScorer()
    scores = {}

    for label, strat_cls, params in strategies:
        strat = strat_cls(**params)
        bt = strat.run(data, fee_bps=4.0, slippage_bps=2.5)
        m = bt.metrics

        wf = walk_forward(
            data,
            signal_fn=strat.generate_signals,
            train_bars=504,
            test_bars=126,
            step_bars=126,
            fee_bps=4.0,
            slippage_bps=2.5,
        )
        mc = monte_carlo(
            data,
            signal_fn=strat.generate_signals,
            n_paths=40,
            block_size=21,
            fee_bps=4.0,
            slippage_bps=2.5,
            seed=42,
        )
        sens = parameter_sensitivity(
            data,
            strategy_factory=strat_cls,
            base_params=params,
            fee_bps=4.0,
            slippage_bps=2.5,
        )

        is_ensemble = "Ensemble" in label
        soph = {
            "num_features": 12 if is_ensemble else 6,
            "has_regime_filter": 1.0,
            "adaptive_sizing": 1.0,
            "multi_timeframe": 1.0 if "Momentum" in label or is_ensemble else 0.0,
            "risk_parity_or_vol_target": 1.0,
            "ml_component": 0.0,
        }
        impl = {
            "has_transaction_costs": 1.0,
            "no_lookahead": 1.0,
            "realistic_slippage": 1.0,
            "position_sizing_present": 1.0,
            "clean_code": 1.0,
        }

        score = scorer.score(
            metrics=m,
            robustness_metrics={
                "walk_forward_ratio": wf.oos_is_ratio,
                "oos_sharpe": wf.avg_oos_sharpe,
                "positive_fold_frac": wf.positive_fold_frac,
                "param_sensitivity": sens.sensitivity,
                "mc_sharpe_p5": mc.sharpe_p5,
                "mc_maxdd_p95": mc.maxdd_p95,
                "mc_prob_positive": mc.prob_positive_sharpe,
            },
            sophistication_signals=soph,
            implementation_signals=impl,
        )
        scores[label] = score

        console.print(
            f"[bold]{label}[/bold]\n"
            f"  Sharpe {m['sharpe']:.2f}  |  Sortino {m['sortino']:.2f}  |  PF {m['profit_factor']:.2f}  |  "
            f"CAGR {m['cagr']:.1%}  |  MaxDD {m['max_drawdown']:.1%}\n"
            f"  OOS/IS {wf.oos_is_ratio:.2f}  |  Sens {sens.sensitivity:.2f}  |  "
            f"MC p5 Sh {mc.sharpe_p5:.2f}  |  Score {score.total:.1f} ({score.level})\n"
        )

    ranking = compare_algos(scores)

    table = Table(title="Ranking — Ensemble vs Component Sleeves", header_style="bold magenta")
    table.add_column("#", style="dim", width=3)
    table.add_column("Strategy")
    table.add_column("Score", justify="right")
    table.add_column("Level")
    table.add_column("Perf", justify="right")
    table.add_column("Rob", justify="right")
    table.add_column("Risk", justify="right")
    table.add_column("Soph", justify="right")

    for idx, row in ranking.iterrows():
        style = "green" if row["total"] >= 75 else "yellow" if row["total"] >= 60 else "red"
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

    ens = AdaptiveRegimeEnsemble()
    diag = ens.diagnose(data)
    avg_w = diag[["w_trend", "w_mom", "w_breakout", "w_residual"]].mean()
    console.print("\n[bold]Average sleeve weights over the sample:[/bold]")
    for k, v in avg_w.items():
        console.print(f"  {k:12s} {v:.1%}")


if __name__ == "__main__":
    main()
