"""
Realistic multi-asset market & execution stress-test simulation.

Tests strategies across 12 assets in 5 asset classes (equities, rates,
commodities, FX, crypto) with dynamic volatility-scaled spreads, square-root
market impact, commissions, short borrow fees, cash yield, margin financing,
crisis scenarios, execution delays, walk-forward OOS, block-bootstrap MC,
and perturbation-based parameter sensitivity.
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

from qaad.core.reality_sim import (
    make_realistic_multi_asset_market,
    multivariate_block_mc,
    run_realistic_backtest,
    walk_forward_portfolio_metrics,
)
from qaad.core.scoring import AlgoLevelScorer, compare_algos
from qaad.strategies import (
    AdaptiveRegimeEnsemble,
    CrossSectionalMomentum,
    MultiAssetAlphaPortfolio,
    SMACrossover,
)

console = Console()


def _portfolio_param_sensitivity(panels, base_params, perturbations=(-0.20, 0.20)) -> float:
    base_strat = MultiAssetAlphaPortfolio(panels=panels, **base_params)
    base_bt = run_realistic_backtest(panels, base_strat.generate_portfolio_weights(panels))
    base_sh = float(base_bt.metrics.get("sharpe", 0.0))

    neighbors = []
    for key in ("target_vol", "cov_window", "shrinkage", "smooth_span"):
        val = base_params[key]
        for d in perturbations:
            cand = dict(base_params)
            if isinstance(val, int):
                nv = max(2, int(round(val * (1.0 + d))))
                if nv == val:
                    continue
                cand[key] = nv
            else:
                nv = float(val * (1.0 + d))
                if key == "shrinkage":
                    nv = float(np.clip(nv, 0.05, 0.95))
                if nv <= 0.0 or nv == val:
                    continue
                cand[key] = nv
            st = MultiAssetAlphaPortfolio(panels=panels, **cand)
            bt = run_realistic_backtest(panels, st.generate_portfolio_weights(panels))
            neighbors.append(float(bt.metrics.get("sharpe", 0.0)))

    if not neighbors:
        return 0.35
    arr = np.asarray(neighbors, dtype=float)
    denom = max(abs(base_sh), 0.35)
    degrad = float(np.clip(max(0.0, base_sh - float(np.mean(arr))) / denom, 0.0, 1.0))
    disp = float(np.clip(float(np.std(arr)) / max(abs(float(np.mean(arr))), abs(base_sh), 0.35), 0.0, 1.0))
    sens = 0.55 * degrad + 0.45 * disp
    if base_sh <= 0.0:
        sens = max(sens, 0.65)
    return float(np.clip(sens, 0.0, 1.0))


def _evaluate(label, panels, weights, soph, impl, param_sens):
    bt = run_realistic_backtest(panels, weights, delay_bars=1, cost_multiplier=1.0)
    wf = walk_forward_portfolio_metrics(bt.returns, train_bars=504, test_bars=126, step_bars=126)
    mc = multivariate_block_mc(bt.returns, n_paths=200, block_size=42, seed=42)
    scorer = AlgoLevelScorer()
    sc = scorer.score(
        metrics=bt.metrics,
        robustness_metrics={
            "walk_forward_ratio": wf["oos_is_ratio"],
            "oos_sharpe": wf["avg_oos_sharpe"],
            "positive_fold_frac": wf["positive_fold_frac"],
            "param_sensitivity": param_sens,
            "mc_sharpe_p5": mc["sharpe_p5"],
            "mc_maxdd_p95": mc["maxdd_p95"],
            "mc_prob_positive": mc["prob_positive"],
        },
        sophistication_signals=soph,
        implementation_signals=impl,
    )
    return bt, wf, mc, sc


def main():
    console.print(Panel.fit("[bold cyan]QAAD — Realistic Multi-Asset Simulation & Stress Suite[/bold cyan]"))
    panels = make_realistic_multi_asset_market(n_bars=2520, seed=42, scenario="normal")
    idx = panels["EQ_US"].index
    cols = list(panels.keys())
    console.print(f"Universe: {len(cols)} assets (5 classes)  |  Bars: {len(idx)}  |  {idx[0].date()} → {idx[-1].date()}\n")

    ma_params = {"target_vol": 0.14, "cov_window": 90, "shrinkage": 0.35, "smooth_span": 5}
    ma_sens = _portfolio_param_sensitivity(panels, ma_params)

    w_eq = pd.DataFrame(0.0, index=idx, columns=cols)
    w_eq["EQ_US"] = 1.0
    w_ew = pd.DataFrame(1.0 / len(cols), index=idx, columns=cols)

    sma = SMACrossover(fast=10, slow=40)
    w_sma = pd.DataFrame(0.0, index=idx, columns=cols)
    w_sma["EQ_US"] = sma.generate_signals(panels["EQ_US"])

    ens = AdaptiveRegimeEnsemble(target_vol=0.12, max_leverage=1.8, use_crazy=True)
    w_ens = pd.DataFrame(0.0, index=idx, columns=cols)
    w_ens["EQ_US"] = ens.generate_signals(panels["EQ_US"])

    cs = CrossSectionalMomentum(panels=panels, horizon=63, weighting="inv_vol", target_gross=1.2)
    w_cs = cs.generate_weights(panels)

    ma = MultiAssetAlphaPortfolio(panels=panels, **ma_params)
    w_ma = ma.generate_portfolio_weights(panels)

    candidates = [
        ("Buy & Hold EQ_US", w_eq, {"num_features": 0}, {"has_transaction_costs": 1.0, "no_lookahead": 1.0}, 0.50),
        ("Equal-Weight 12 Assets", w_ew, {"num_features": 0}, {"has_transaction_costs": 1.0, "no_lookahead": 1.0}, 0.30),
        ("Basic SMA (EQ_US)", w_sma, sma._default_sophistication(), sma._default_implementation(), 0.55),
        ("Adaptive Ensemble + Edges", w_ens, ens._default_sophistication(), ens._default_implementation(), 0.30),
        ("Cross-Sectional Mom 12", w_cs, {"num_features": 6, "has_regime_filter": 1.0, "adaptive_sizing": 1.0, "risk_parity_or_vol_target": 1.0}, cs._default_implementation(), 0.40),
        ("MultiAsset Alpha Portfolio", w_ma, ma._default_sophistication(), ma._default_implementation(), ma_sens),
    ]

    scores = {}
    summary_rows = {}
    for label, weights, soph, impl, sens in candidates:
        bt, wf, mc, sc = _evaluate(label, panels, weights, soph, impl, sens)
        scores[label] = sc
        summary_rows[label] = (bt, wf, mc, sens)

    ranking = compare_algos(scores)
    table = Table(title="Reality Simulation Ranking (seed=42, Full Frictions)", header_style="bold magenta")
    table.add_column("#", style="dim", width=3)
    table.add_column("Strategy")
    table.add_column("Score", justify="right")
    table.add_column("Level")
    table.add_column("Perf", justify="right")
    table.add_column("Rob", justify="right")
    table.add_column("Sharpe", justify="right")
    table.add_column("CAGR", justify="right")
    table.add_column("PF", justify="right")
    table.add_column("MaxDD", justify="right")
    table.add_column("OOS Sh", justify="right")
    table.add_column("MC p5", justify="right")
    table.add_column("Sens", justify="right")

    for rank_idx, row in ranking.iterrows():
        name = row["algo"]
        bt, wf, mc, sens = summary_rows[name]
        m = bt.metrics
        style = "green" if row["total"] >= 75 else "yellow" if row["total"] >= 60 else "red"
        table.add_row(
            str(rank_idx),
            name,
            f"{row['total']:.1f}",
            f"[{style}]{row['level']}[/{style}]",
            f"{row['performance']:.0f}",
            f"{row['robustness']:.0f}",
            f"{m['sharpe']:+.2f}",
            f"{m['cagr']:+.1%}",
            f"{m['profit_factor']:.2f}",
            f"{m['max_drawdown']:.1%}",
            f"{wf['avg_oos_sharpe']:+.2f}",
            f"{mc['sharpe_p5']:+.2f}",
            f"{sens:.2f}",
        )
    console.print(table)
    console.print()

    # Stress scenarios for MultiAssetAlphaPortfolio
    stress_tbl = Table(title="MultiAssetAlphaPortfolio — Crisis & Friction Stress Suite", header_style="bold cyan")
    stress_tbl.add_column("Scenario / Stress")
    stress_tbl.add_column("Sharpe", justify="right")
    stress_tbl.add_column("Sortino", justify="right")
    stress_tbl.add_column("CAGR", justify="right")
    stress_tbl.add_column("PF", justify="right")
    stress_tbl.add_column("MaxDD", justify="right")
    stress_tbl.add_column("Turnover", justify="right")
    stress_tbl.add_column("Cost Drag", justify="right")

    for scen in ("normal", "crash", "stagflation", "chop", "gbm"):
        p_s = make_realistic_multi_asset_market(n_bars=2520, seed=42, scenario=scen)
        st_s = MultiAssetAlphaPortfolio(panels=p_s, **ma_params)
        bt_s = run_realistic_backtest(p_s, st_s.generate_portfolio_weights(p_s))
        m = bt_s.metrics
        stress_tbl.add_row(
            f"Regime: {scen}",
            f"{m['sharpe']:+.2f}", f"{m['sortino']:+.2f}", f"{m['cagr']:+.1%}",
            f"{m['profit_factor']:.2f}", f"{m['max_drawdown']:.1%}",
            f"{bt_s.avg_turnover_annual:.1f}x", f"{bt_s.total_cost_drag_annual:.2%}",
        )

    for label, kw in [
        ("Friction: 2x costs, T+1", dict(delay_bars=1, cost_multiplier=2.0)),
        ("Friction: 3x costs, T+1", dict(delay_bars=1, cost_multiplier=3.0)),
        ("Latency: 1x costs, T+2", dict(delay_bars=2, cost_multiplier=1.0)),
    ]:
        bt_f = run_realistic_backtest(panels, w_ma, **kw)
        m = bt_f.metrics
        stress_tbl.add_row(
            label,
            f"{m['sharpe']:+.2f}", f"{m['sortino']:+.2f}", f"{m['cagr']:+.1%}",
            f"{m['profit_factor']:.2f}", f"{m['max_drawdown']:.1%}",
            f"{bt_f.avg_turnover_annual:.1f}x", f"{bt_f.total_cost_drag_annual:.2%}",
        )

    console.print(stress_tbl)


if __name__ == "__main__":
    main()
