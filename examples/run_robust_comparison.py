"""
Full robust ranking:
  - Regime-switching synthetic data (realistic trends + vol clustering)
  - Walk-forward OOS
  - Monte-Carlo block-bootstrap stress test
  - Algo Level score that incorporates both robustness measures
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
    SMACrossover,
    RSIMeanReversion,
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
    console.print(Panel.fit("[bold cyan]QAAD — Robust Strategy Ranking (Walk-Forward + Monte-Carlo + Sensitivity)[/bold cyan]"))

    data = make_regime_switching_ohlcv(n=2400, seed=21)
    console.print(f"Bars: {len(data)}  |  {data.index[0].date()} → {data.index[-1].date()}")
    console.print(f"Regime distribution: {data['regime'].value_counts(normalize=True).round(2).to_dict()}\n")

    strategies = [
        ("Basic SMA", SMACrossover, {"fast": 10, "slow": 40}),
        ("Basic RSI", RSIMeanReversion, {"period": 14}),
        ("Trend + Vol Target", TrendFollowingVolTarget, {"fast": 20, "slow": 100, "target_vol": 0.12}),
        ("Multi-Factor Momentum", MultiFactorMomentum, {"target_vol": 0.10}),
        ("Filtered Breakout", BreakoutWithFilter, {"channel": 55, "exit_channel": 20, "target_vol": 0.15}),
        ("Residual Mean-Reversion", ResidualMeanReversion, {"target_vol": 0.08}),
        ("Adaptive Regime Ensemble", AdaptiveRegimeEnsemble, {"target_vol": 0.11, "max_leverage": 1.8}),
    ]

    scorer = AlgoLevelScorer()
    scores = {}
    details = {}

    for label, strat_cls, params in strategies:
        strat = strat_cls(**params)
        console.print(f"[bold]{label}[/bold]")

        bt = strat.run(data, fee_bps=4.0, slippage_bps=2.5)
        full_sharpe = bt.metrics["sharpe"]

        try:
            wf = walk_forward(
                data,
                signal_fn=strat.generate_signals,
                train_bars=504,
                test_bars=126,
                step_bars=126,
                fee_bps=4.0,
                slippage_bps=2.5,
            )
            oos_ratio = wf.oos_is_ratio
            oos_sharpe = wf.avg_oos_sharpe
            pos_fold_frac = wf.positive_fold_frac
            console.print(
                f"  Full Sharpe {full_sharpe:.2f}  |  "
                f"OOS Sharpe {oos_sharpe:.2f}  |  OOS/IS {oos_ratio:.2f}  |  "
                f"Pos Folds {pos_fold_frac:.0%}"
            )
        except ValueError as e:
            oos_ratio, oos_sharpe, pos_fold_frac = 0.0, 0.0, 0.0
            console.print(f"  Walk-forward skipped: {e}")

        console.print("  Running Monte-Carlo (80 paths) + parameter sensitivity...")
        mc = monte_carlo(
            data,
            signal_fn=strat.generate_signals,
            n_paths=80,
            block_size=21,
            fee_bps=4.0,
            slippage_bps=2.5,
            seed=99,
        )
        sens = parameter_sensitivity(
            data,
            strategy_factory=strat_cls,
            base_params=params,
            fee_bps=4.0,
            slippage_bps=2.5,
        )
        console.print(
            f"  MC Sharpe mean {mc.sharpe_mean:.2f}  |  "
            f"5th pct {mc.sharpe_p5:.2f}  |  "
            f"MaxDD 95th pct {mc.maxdd_p95:.1%}  |  "
            f"Sensitivity {sens.sensitivity:.2f}"
        )

        is_advanced = label not in ("Basic SMA", "Basic RSI")
        is_ensemble = "Ensemble" in label

        soph = {
            "num_features": 12 if is_ensemble else (6 if is_advanced else 2),
            "has_regime_filter": 1.0 if is_advanced else 0.0,
            "adaptive_sizing": 1.0 if is_advanced else 0.0,
            "multi_timeframe": 1.0 if ("Momentum" in label or is_ensemble) else 0.0,
            "risk_parity_or_vol_target": 1.0 if is_advanced else 0.0,
            "ml_component": 0.0,
        }
        impl = {
            "has_transaction_costs": 1.0,
            "no_lookahead": 1.0,
            "realistic_slippage": 1.0,
            "position_sizing_present": 1.0 if is_advanced else 0.3,
            "clean_code": 1.0,
        }

        score = scorer.score(
            metrics=bt.metrics,
            robustness_metrics={
                "walk_forward_ratio": oos_ratio,
                "oos_sharpe": oos_sharpe,
                "positive_fold_frac": pos_fold_frac,
                "param_sensitivity": sens.sensitivity,
                "mc_sharpe_p5": mc.sharpe_p5,
                "mc_maxdd_p95": mc.maxdd_p95,
                "mc_prob_positive": mc.prob_positive_sharpe,
            },
            sophistication_signals=soph,
            implementation_signals=impl,
        )

        scores[label] = score
        details[label] = {
            "full_sharpe": full_sharpe,
            "oos_sharpe": oos_sharpe,
            "oos_ratio": oos_ratio,
            "sens": sens.sensitivity,
            "mc_sharpe_p5": mc.sharpe_p5,
            "mc_maxdd_p95": mc.maxdd_p95,
        }
        console.print(f"  Level score → [bold]{score.total:.1f}[/bold]  ({score.level})\n")

    ranking = compare_algos(scores)

    table = Table(title="Final Robust Ranking", header_style="bold magenta")
    table.add_column("#", style="dim", width=3)
    table.add_column("Strategy")
    table.add_column("Score", justify="right")
    table.add_column("Level")
    table.add_column("Perf", justify="right")
    table.add_column("Rob", justify="right")
    table.add_column("Full Sh", justify="right")
    table.add_column("OOS Sh", justify="right")
    table.add_column("Sens", justify="right")
    table.add_column("MC p5 Sh", justify="right")
    table.add_column("MC 95% DD", justify="right")

    for idx, row in ranking.iterrows():
        name = row["algo"]
        d = details[name]
        style = "green" if row["total"] >= 75 else "yellow" if row["total"] >= 60 else "red"
        table.add_row(
            str(idx),
            name,
            f"{row['total']:.1f}",
            f"[{style}]{row['level']}[/{style}]",
            f"{row['performance']:.0f}",
            f"{row['robustness']:.0f}",
            f"{d['full_sharpe']:.2f}",
            f"{d['oos_sharpe']:.2f}",
            f"{d['sens']:.2f}",
            f"{d['mc_sharpe_p5']:.2f}",
            f"{d['mc_maxdd_p95']:.1%}",
        )

    console.print(table)
    console.print()
    console.print("[dim]Score incorporates walk-forward stability, perturbation sensitivity, and Monte-Carlo left-tail risk.[/dim]")
    console.print("[dim]Prefer strategies with high OOS Sharpe, low sensitivity, and strong MC 5th-percentile Sharpe.[/dim]")


if __name__ == "__main__":
    main()
