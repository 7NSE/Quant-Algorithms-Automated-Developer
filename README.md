# Quant Algorithms Automated Developer (QAAD)

Agentic research framework that **builds, backtests, scores, ranks and evolves** quantitative trading strategies.

It can also take any existing strategy / bot and assign it a **0–100 Algo Level** score across five dimensions.

---

### What’s working

| Module | Status | Notes |
|--------|--------|-------|
| Metrics engine | ✅ | Sharpe, Sortino, CAGR, MaxDD, Calmar, Profit Factor, Ulcer Index, Win Rate |
| Vectorized backtester | ✅ | Next-bar execution, fees + slippage, trade log |
| Algo Level Scorer | ✅ | 0–100 across Performance / Robustness / Risk / Sophistication / Implementation |
| Strategy base + examples | ✅ | SMA, RSI, Bollinger, Volatility Breakout |
| Advanced strategies | ✅ | Regime filters, vol targeting, multi-factor momentum, residual MR, filtered breakout (vectorized) |
| **Adaptive Regime Ensemble** | ✅ | Soft-weights the four advanced sleeves by trend / vol / risk regime + cash gate |
| Walk-forward analysis | ✅ | Rolling IS/OOS folds, OOS/IS ratio |
| **Monte-Carlo robustness** | ✅ | Block-bootstrap paths → 5th-pct Sharpe / MaxDD / Calmar |
| **Evolutionary optimizer** | ✅ | Real GA with WF + MC fitness (`python -m qaad.evolve`) |
| Comparison scripts | ✅ | Basic, advanced, ensemble, full robust ranking |
| Regime-switching data | ✅ | Bull / bear / chop Markov + GARCH + jumps |
| **NL → strategy agent** | 🚧 | Template-based code gen (SMA, RSI, breakout, trend+vol) |
| Multi-agent evolutionary loop | 🚧 | Parameter GA done; full hypothesis agents next |
| **Paper-trading adapter** | 🚧 | yfinance feed + position sizing + cost model + equity log |

---

### Algo Level Score (0–100)

| Dimension | Weight | Looks at |
|-----------|--------|----------|
| Performance | 25% | Sharpe, Sortino, CAGR, Profit Factor |
| Robustness | 25% | Walk-forward stability, parameter sensitivity, MC left-tail |
| Risk Control | 20% | Max Drawdown, Ulcer Index |
| Sophistication | 15% | Regime filters, adaptive sizing, multi-timeframe, feature depth |
| Implementation | 15% | Transaction costs, no look-ahead, clean code, position sizing |

**Labels:** 90+ Elite · 75–89 Advanced · 60–74 Intermediate · 40–59 Basic · <40 Weak / Overfit

---

### Quick start

```bash
git clone https://github.com/7NSE/Quant-Algorithms-Automated-Developer.git
cd Quant-Algorithms-Automated-Developer

python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -e .

# Basic ranking on synthetic data
python examples/run_comparison.py

# Advanced ranking with walk-forward
python examples/run_advanced_comparison.py

# Adaptive Regime Ensemble vs its component sleeves
python examples/run_adaptive_ensemble.py

# Full robust ranking (Walk-Forward + Monte-Carlo)
python examples/run_robust_comparison.py

# Evolve strategy parameters (GA + WF + MC fitness)
python -m qaad.evolve --strategy ensemble --generations 8 --population 12
python -m qaad.evolve --strategy trend --generations 10 --population 16

# Scoring demo only
python -m qaad.score --example
```

---

### Project layout

```
qaad/
├── core/
│   ├── metrics.py          # performance & risk metrics
│   ├── backtester.py       # vectorized engine
│   ├── scoring.py          # Algo Level 0–100
│   ├── walkforward.py      # rolling IS/OOS
│   ├── montecarlo.py       # block-bootstrap stress test
│   ├── regime.py           # trend / vol / risk-on-off
│   └── position_sizing.py  # vol targeting, risk parity, Kelly
├── strategies/
│   ├── base.py
│   ├── examples.py         # SMA, RSI, Bollinger, vol breakout
│   ├── advanced.py         # Trend+Vol, MultiFactor, Breakout, Residual MR
│   └── adaptive_ensemble.py
├── agents/
│   └── nl_strategy.py      # natural-language → strategy code
├── live/
│   └── paper.py            # paper-trading adapter
├── utils/
│   └── data.py             # synthetic (GBM, regime-switch, GARCH) + yfinance
├── score.py
└── evolve.py               # genetic parameter optimizer
examples/
├── run_comparison.py
├── run_advanced_comparison.py
├── run_adaptive_ensemble.py
└── run_robust_comparison.py
```

---

### Using it in your own code

```python
from qaad.utils.data import make_regime_switching_ohlcv, try_yfinance
from qaad.strategies import AdaptiveRegimeEnsemble
from qaad.core.montecarlo import monte_carlo
from qaad.core.walkforward import walk_forward
from qaad.agents import generate_from_idea, instantiate_from_idea
from qaad.live import PaperTrader

# Realistic synthetic data
data = make_regime_switching_ohlcv(n=2000, seed=42)

ens = AdaptiveRegimeEnsemble(target_vol=0.11, max_leverage=1.8)
bt = ens.run(data, fee_bps=4, slippage_bps=2.5)
print(bt.summary())

# Natural-language idea → live strategy
gen = generate_from_idea("RSI mean reversion period 10 lower 25 upper 75")
print(gen.source_code)
strat = instantiate_from_idea("SMA crossover fast 15 slow 50")
print(strat.run(data).summary())

# Paper trading (requires yfinance + network)
# trader = PaperTrader(strategy=ens, symbol="SPY")
# trader.run_once()
# print(trader.summary())
```

---

### Evolutionary optimizer

```bash
python -m qaad.evolve --strategy trend     --generations 10 --population 16
python -m qaad.evolve --strategy ensemble  --generations 8  --population 10
```

**Fitness** = `0.55·OOS_Sharpe + 0.25·MC_5th_Sharpe − 0.20·(MC_95th_MaxDD×5)`

---

### Roadmap

- [x] Metrics + backtester + scoring
- [x] Strategy base + examples
- [x] Walk-forward module
- [x] Comparison scripts
- [x] Monte-Carlo robustness
- [x] Adaptive Regime Ensemble
- [x] Evolutionary parameter optimizer (GA)
- [x] NL → strategy agent (template scaffold)
- [x] Paper-trading adapter (scaffold)
- [ ] Multi-agent evolutionary loop (hypothesis → code → test → mutate)
- [ ] Full LLM-backed NL agent
- [ ] Broker live adapter (IBKR / CCXT)

---

### Disclaimer

Research / educational only.  
Past performance does not guarantee future results.  
Validate thoroughly before risking real capital.

**Author:** [7NSE](https://github.com/7NSE)  
**License:** MIT
