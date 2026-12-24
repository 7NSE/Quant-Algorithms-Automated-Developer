"""
Multi-agent evolutionary loop.

Pipeline
--------
1. HypothesisAgent   – proposes plain-English strategy ideas
2. CoderAgent        – turns idea → Strategy source (uses NL templates for now)
3. EvaluatorAgent    – runs backtest + walk-forward + light Monte-Carlo → fitness
4. MutatorAgent      – mutates / crosses the best survivors
5. Loop              – generations of the above until budget exhausted

This is the concrete multi-agent loop that was previously only a roadmap item.
No external LLM required for v1; HypothesisAgent uses a curated idea bank +
mutation of successful ideas.  Swap in an LLM later by replacing _propose().
"""

from __future__ import annotations

import copy
import random
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple
import numpy as np
import pandas as pd
from rich.console import Console
from rich.table import Table
from rich.panel import Panel
from rich.progress import track

from qaad.utils.data import make_regime_switching_ohlcv
from qaad.core.walkforward import walk_forward
from qaad.core.montecarlo import monte_carlo
from qaad.core.backtester import run_backtest
from qaad.agents.nl_strategy import generate_from_idea, instantiate_from_idea, GeneratedStrategy

console = Console()


SEED_IDEAS = [
    "SMA crossover fast 10 slow 40",
    "SMA crossover fast 20 slow 100",
    "RSI mean reversion period 14 lower 30 upper 70",
    "RSI mean reversion period 10 lower 25 upper 75",
    "Donchian breakout channel 55",
    "Donchian breakout channel 20",
    "Trend following with volatility target 0.12",
    "Trend following with volatility target 0.08",
    "Dual moving average crossover fast 15 slow 60",
    "RSI oversold bounce period 7 lower 20 upper 80",
]


@dataclass
class AgentIndividual:
    idea: str
    source_code: str = ""
    params: Dict[str, Any] = field(default_factory=dict)
    pattern: str = ""
    fitness: float = -999.0
    metrics: Dict[str, float] = field(default_factory=dict)
    generation: int = 0


class HypothesisAgent:
    """Proposes new strategy ideas (seed bank + mutation of winners)."""

    def __init__(self, rng: random.Random):
        self.rng = rng

    def propose(self, n: int, survivors: Optional[List[AgentIndividual]] = None) -> List[str]:
        ideas = []
        for _ in range(max(1, n // 3)):
            ideas.append(self.rng.choice(SEED_IDEAS))
        if survivors:
            for ind in survivors[: max(1, n // 2)]:
                ideas.append(self._mutate_idea(ind.idea))
        while len(ideas) < n:
            ideas.append(self.rng.choice(SEED_IDEAS))
        return ideas[:n]

    def _mutate_idea(self, idea: str) -> str:
        import re
        def tweak(m):
            val = float(m.group(0))
            if val == int(val) and val >= 5:
                delta = max(1, int(val * 0.2))
                new = int(np.clip(val + self.rng.randint(-delta, delta), 3, 250))
                return str(new)
            else:
                new = float(np.clip(val * self.rng.uniform(0.7, 1.3), 0.03, 0.3))
                return f"{new:.2f}"
        return re.sub(r"\d+\.?\d*", tweak, idea, count=2)


class CoderAgent:
    """Turns natural-language idea → executable Strategy."""

    def code(self, idea: str) -> GeneratedStrategy:
        return generate_from_idea(idea, class_name="EvolvedStrategy")


class EvaluatorAgent:
    """Backtest + walk-forward + light MC → scalar fitness."""

    def __init__(self, data: pd.DataFrame, fee_bps: float = 4.0, slippage_bps: float = 2.5):
        self.data = data
        self.fee_bps = fee_bps
        self.slippage_bps = slippage_bps

    def evaluate(self, gen: GeneratedStrategy) -> Tuple[float, Dict[str, float]]:
        try:
            ns: Dict = {}
            exec(gen.source_code, ns)
            cls = ns.get("EvolvedStrategy")
            if cls is None:
                from qaad.strategies.advanced import TrendFollowingVolTarget
                cls = TrendFollowingVolTarget
            valid_params = {}
            try:
                varnames = cls.__init__.__code__.co_varnames
            except Exception:
                varnames = tuple(gen.params.keys())
            for k, v in gen.params.items():
                if k in varnames:
                    valid_params[k] = v
            strat = cls(**valid_params)
            signal_fn = strat.generate_signals

            bt = run_backtest(
                self.data, signal_fn(self.data),
                fee_bps=self.fee_bps, slippage_bps=self.slippage_bps,
            )
            full_sharpe = bt.metrics.get("sharpe", 0.0)

            try:
                wf = walk_forward(
                    self.data, signal_fn,
                    train_bars=400, test_bars=100, step_bars=100,
                    fee_bps=self.fee_bps, slippage_bps=self.slippage_bps,
                )
                oos_sharpe = max(-1.0, min(3.0, wf.avg_oos_sharpe))
            except Exception:
                oos_sharpe = 0.0

            try:
                mc = monte_carlo(
                    self.data, signal_fn, n_paths=30, block_size=21,
                    fee_bps=self.fee_bps, slippage_bps=self.slippage_bps, seed=7,
                )
                mc_p5 = max(-1.0, min(3.0, mc.sharpe_p5))
                mc_dd = min(0.8, max(0.0, mc.maxdd_p95))
            except Exception:
                mc_p5, mc_dd = 0.0, 0.5

            fitness = 0.50 * oos_sharpe + 0.25 * mc_p5 + 0.15 * full_sharpe - 0.20 * (mc_dd * 4.0)
            metrics = {
                "full_sharpe": full_sharpe,
                "oos_sharpe": oos_sharpe,
                "mc_sharpe_p5": mc_p5,
                "mc_maxdd_p95": mc_dd,
                "fitness": fitness,
            }
            return float(fitness), metrics
        except Exception as exc:
            return -9.0, {"error": str(exc)}


class MutatorAgent:
    """Crossover + mutation on the idea text of elite individuals."""

    def __init__(self, rng: random.Random):
        self.hyp = HypothesisAgent(rng)
        self.rng = rng

    def breed(self, elites: List[AgentIndividual], n_children: int) -> List[str]:
        children = []
        for _ in range(n_children):
            a = self.rng.choice(elites)
            if self.rng.random() < 0.5 and len(elites) > 1:
                b = self.rng.choice(elites)
                ta, tb = a.idea.split(), b.idea.split()
                cut = len(ta) // 2
                child_idea = " ".join(ta[:cut] + tb[cut:])
            else:
                child_idea = a.idea
            children.append(self.hyp._mutate_idea(child_idea))
        return children


def run_multi_agent_loop(
    generations: int = 6,
    population: int = 10,
    elite_frac: float = 0.3,
    seed: int = 42,
    data: Optional[pd.DataFrame] = None,
) -> List[AgentIndividual]:
    rng = random.Random(seed)
    if data is None:
        data = make_regime_switching_ohlcv(n=1800, seed=seed)

    hyp = HypothesisAgent(rng)
    coder = CoderAgent()
    evaluator = EvaluatorAgent(data)
    mutator = MutatorAgent(rng)

    console.print(Panel.fit(
        f"[bold cyan]QAAD Multi-Agent Evolutionary Loop[/bold cyan]\n"
        f"Generations: {generations}  |  Population: {population}"
    ))

    ideas = hyp.propose(population)
    pop: List[AgentIndividual] = []
    for idea in ideas:
        gen = coder.code(idea)
        ind = AgentIndividual(
            idea=idea, source_code=gen.source_code,
            params=gen.params, pattern=gen.pattern, generation=0,
        )
        pop.append(ind)

    for gen_idx in track(range(generations), description="Evolving agents..."):
        for ind in pop:
            if ind.fitness < -100:
                fit, mets = evaluator.evaluate(
                    GeneratedStrategy(ind.idea, ind.source_code, ind.params, ind.pattern)
                )
                ind.fitness = fit
                ind.metrics = mets

        pop.sort(key=lambda x: x.fitness, reverse=True)
        n_elite = max(2, int(population * elite_frac))
        elites = pop[:n_elite]

        best = elites[0]
        console.print(
            f"  Gen {gen_idx+1:2d}  best={best.fitness:.3f}  "
            f"OOS={best.metrics.get('oos_sharpe', 0):.2f}  "
            f"MC_p5={best.metrics.get('mc_sharpe_p5', 0):.2f}  "
            f"| {best.idea[:60]}"
        )

        next_pop = [copy.deepcopy(e) for e in elites]
        child_ideas = mutator.breed(elites, population - len(next_pop))
        child_ideas += hyp.propose(2, survivors=elites)

        for idea in child_ideas:
            if len(next_pop) >= population:
                break
            gen = coder.code(idea)
            next_pop.append(AgentIndividual(
                idea=idea, source_code=gen.source_code,
                params=gen.params, pattern=gen.pattern, generation=gen_idx + 1,
            ))
        pop = next_pop[:population]

    for ind in pop:
        if ind.fitness < -100:
            fit, mets = evaluator.evaluate(
                GeneratedStrategy(ind.idea, ind.source_code, ind.params, ind.pattern)
            )
            ind.fitness = fit
            ind.metrics = mets

    pop.sort(key=lambda x: x.fitness, reverse=True)
    return pop


def main():
    import argparse
    parser = argparse.ArgumentParser(description="Multi-agent evolutionary strategy discovery")
    parser.add_argument("--generations", type=int, default=6)
    parser.add_argument("--population", type=int, default=10)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    final = run_multi_agent_loop(
        generations=args.generations,
        population=args.population,
        seed=args.seed,
    )

    table = Table(title="Top evolved strategies", header_style="bold magenta")
    table.add_column("#", style="dim", width=3)
    table.add_column("Fitness", justify="right")
    table.add_column("OOS Sh", justify="right")
    table.add_column("MC p5", justify="right")
    table.add_column("Pattern")
    table.add_column("Idea")

    for i, ind in enumerate(final[:8]):
        table.add_row(
            str(i + 1),
            f"{ind.fitness:.3f}",
            f"{ind.metrics.get('oos_sharpe', 0):.2f}",
            f"{ind.metrics.get('mc_sharpe_p5', 0):.2f}",
            ind.pattern,
            ind.idea[:55],
        )
    console.print(table)
    console.print("\n[green]Best idea source code:[/green]")
    console.print(final[0].source_code)


if __name__ == "__main__":
    main()
