"""
Evolutionary parameter optimizer.

Concrete (non-scaffold) genetic algorithm that evolves strategy parameters
against a walk-forward + Monte-Carlo fitness function.

Usage
-----
python -m qaad.evolve --strategy trend --generations 12 --population 16
python -m qaad.evolve --strategy ensemble --generations 8 --population 10
"""

from __future__ import annotations

import argparse
import copy
import random
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Optional, Tuple
import numpy as np
import pandas as pd
from rich.console import Console
from rich.table import Table
from rich.panel import Panel
from rich.progress import track

from qaad.utils.data import make_regime_switching_ohlcv
from qaad.core.walkforward import walk_forward
from qaad.core.montecarlo import monte_carlo
from qaad.strategies import (
    TrendFollowingVolTarget,
    MultiFactorMomentum,
    BreakoutWithFilter,
    ResidualMeanReversion,
    AdaptiveRegimeEnsemble,
)

console = Console()


SEARCH_SPACES: Dict[str, Dict[str, Tuple]] = {
    "trend": {
        "fast": (5, 40),
        "slow": (40, 200),
        "target_vol": (0.06, 0.20),
        "max_leverage": (1.0, 2.5),
    },
    "mom": {
        "mr_period": (3, 15),
        "mr_weight": (0.05, 0.35),
        "target_vol": (0.06, 0.18),
    },
    "breakout": {
        "channel": (20, 100),
        "exit_channel": (10, 40),
        "target_vol": (0.08, 0.22),
    },
    "residual": {
        "trend_window": (40, 180),
        "entry_z": (1.0, 2.5),
        "exit_z": (0.1, 0.6),
        "target_vol": (0.05, 0.14),
    },
    "ensemble": {
        "target_vol": (0.07, 0.16),
        "max_leverage": (1.0, 2.2),
        "cash_gate": (0.05, 0.30),
        "min_weight": (0.0, 0.15),
    },
}

STRATEGY_FACTORY = {
    "trend": TrendFollowingVolTarget,
    "mom": MultiFactorMomentum,
    "breakout": BreakoutWithFilter,
    "residual": ResidualMeanReversion,
    "ensemble": AdaptiveRegimeEnsemble,
}


@dataclass
class Individual:
    params: Dict[str, float]
    fitness: float = -999.0
    metrics: Dict[str, float] = field(default_factory=dict)


def _sample_params(space: Dict[str, Tuple], rng: random.Random) -> Dict[str, float]:
    params = {}
    for k, (lo, hi) in space.items():
        if isinstance(lo, int) and isinstance(hi, int):
            params[k] = rng.randint(lo, hi)
        else:
            params[k] = rng.uniform(lo, hi)
    return params


def _mutate(params: Dict[str, float], space: Dict[str, Tuple], rng: random.Random, rate: float = 0.3) -> Dict[str, float]:
    new = copy.deepcopy(params)
    for k, (lo, hi) in space.items():
        if rng.random() < rate:
            if isinstance(lo, int) and isinstance(hi, int):
                delta = max(1, int((hi - lo) * 0.15))
                new[k] = int(np.clip(new[k] + rng.randint(-delta, delta), lo, hi))
            else:
                span = hi - lo
                new[k] = float(np.clip(new[k] + rng.gauss(0, span * 0.12), lo, hi))
    return new


def _crossover(a: Dict[str, float], b: Dict[str, float], rng: random.Random) -> Dict[str, float]:
    child = {}
    for k in a:
        child[k] = a[k] if rng.random() < 0.5 else b[k]
    return child


def _fitness(
    strat_cls,
    params: Dict[str, float],
    data: pd.DataFrame,
    fee_bps: float = 4.0,
    slippage_bps: float = 2.5,
) -> Tuple[float, Dict[str, float]]:
    """
    Fitness = 0.55 * OOS Sharpe (walk-forward)
             + 0.25 * MC 5th-pct Sharpe
             - 0.20 * MC 95th-pct MaxDD
    """
    try:
        strat = strat_cls(**params)
        signal_fn = strat.generate_signals

        wf = walk_forward(
            data,
            signal_fn=signal_fn,
            train_bars=504,
            test_bars=126,
            step_bars=126,
            fee_bps=fee_bps,
            slippage_bps=slippage_bps,
        )
        oos_sharpe = max(-1.0, min(3.0, wf.avg_oos_sharpe))

        mc = monte_carlo(
            data,
            signal_fn=signal_fn,
            n_paths=40,
            block_size=21,
            fee_bps=fee_bps,
            slippage_bps=slippage_bps,
            seed=123,
        )
        mc_sharpe_p5 = max(-1.0, min(3.0, mc.sharpe_p5))
        mc_maxdd_p95 = min(0.8, max(0.0, mc.maxdd_p95))

        fitness = 0.55 * oos_sharpe + 0.25 * mc_sharpe_p5 - 0.20 * (mc_maxdd_p95 * 5.0)

        metrics = {
            "oos_sharpe": oos_sharpe,
            "mc_sharpe_p5": mc_sharpe_p5,
            "mc_maxdd_p95": mc_maxdd_p95,
            "fitness": fitness,
        }
        return fitness, metrics
    except Exception as exc:
        return -9.0, {"error": str(exc)}


def evolve(
    strategy_key: str = "trend",
    generations: int = 10,
    population: int = 12,
    elite_frac: float = 0.25,
    mutation_rate: float = 0.35,
    seed: int = 42,
    data: Optional[pd.DataFrame] = None,
) -> List[Individual]:
    if strategy_key not in SEARCH_SPACES:
        raise ValueError(f"Unknown strategy key: {strategy_key}. Choose from {list(SEARCH_SPACES)}")

    space = SEARCH_SPACES[strategy_key]
    strat_cls = STRATEGY_FACTORY[strategy_key]
    rng = random.Random(seed)

    if data is None:
        data = make_regime_switching_ohlcv(n=2200, seed=seed)

    pop: List[Individual] = []
    for _ in range(population):
        params = _sample_params(space, rng)
        if strategy_key == "trend" and params["fast"] >= params["slow"]:
            params["fast"] = max(5, params["slow"] // 3)
        pop.append(Individual(params=params))

    console.print(Panel.fit(
        f"[bold cyan]QAAD Evolutionary Optimizer[/bold cyan]\n"
        f"Strategy: {strategy_key}  |  Generations: {generations}  |  Population: {population}"
    ))

    for gen in track(range(generations), description="Evolving..."):
        for ind in pop:
            if ind.fitness < -100:
                fit, mets = _fitness(strat_cls, ind.params, data)
                ind.fitness = fit
                ind.metrics = mets

        pop.sort(key=lambda x: x.fitness, reverse=True)
        n_elite = max(2, int(population * elite_frac))
        elites = pop[:n_elite]

        console.print(
            f"  Gen {gen+1:2d}  best fitness={elites[0].fitness:.3f}  "
            f"OOS Sharpe={elites[0].metrics.get('oos_sharpe', 0):.2f}  "
            f"MC p5 Sharpe={elites[0].metrics.get('mc_sharpe_p5', 0):.2f}"
        )

        next_pop = [copy.deepcopy(e) for e in elites]
        while len(next_pop) < population:
            a = rng.choice(elites)
            b = rng.choice(pop[: max(n_elite * 2, 4)])
            child_params = _crossover(a.params, b.params, rng)
            child_params = _mutate(child_params, space, rng, rate=mutation_rate)
            if strategy_key == "trend" and child_params["fast"] >= child_params["slow"]:
                child_params["fast"] = max(5, child_params["slow"] // 3)
            next_pop.append(Individual(params=child_params))
        pop = next_pop

    for ind in pop:
        if ind.fitness < -100:
            fit, mets = _fitness(strat_cls, ind.params, data)
            ind.fitness = fit
            ind.metrics = mets

    pop.sort(key=lambda x: x.fitness, reverse=True)
    return pop


def main():
    parser = argparse.ArgumentParser(description="Evolve quant strategy parameters")
    parser.add_argument("--strategy", type=str, default="trend",
                        choices=list(SEARCH_SPACES.keys()),
                        help="Which strategy family to evolve")
    parser.add_argument("--generations", type=int, default=8)
    parser.add_argument("--population", type=int, default=12)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    final_pop = evolve(
        strategy_key=args.strategy,
        generations=args.generations,
        population=args.population,
        seed=args.seed,
    )

    table = Table(title=f"Top individuals — {args.strategy}", header_style="bold magenta")
    table.add_column("Rank", style="dim", width=4)
    table.add_column("Fitness", justify="right")
    table.add_column("OOS Sharpe", justify="right")
    table.add_column("MC p5 Sharpe", justify="right")
    table.add_column("MC 95% MaxDD", justify="right")
    table.add_column("Parameters")

    for i, ind in enumerate(final_pop[:8]):
        params_str = ", ".join(
            f"{k}={v:.3g}" if isinstance(v, float) else f"{k}={v}"
            for k, v in ind.params.items()
        )
        table.add_row(
            str(i + 1),
            f"{ind.fitness:.3f}",
            f"{ind.metrics.get('oos_sharpe', 0):.2f}",
            f"{ind.metrics.get('mc_sharpe_p5', 0):.2f}",
            f"{ind.metrics.get('mc_maxdd_p95', 0):.1%}",
            params_str,
        )

    console.print(table)
    console.print("\n[dim]Fitness = 0.55·OOS_Sharpe + 0.25·MC_5th_Sharpe − 0.20·(MC_95th_MaxDD×5)[/dim]")
    console.print("[green]Best parameters ready to plug into the corresponding strategy class.[/green]")


if __name__ == "__main__":
    main()
