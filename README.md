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
| Natural-language → strategy | 🚧 | Scaffold in place |
| Multi-agent evolutionary loop | 🚧 | Parameter GA done; full hypothesis agents next |
| Live / paper-trading adapter | 🚧 | Planned |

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
from qaad.strategies import AdaptiveRegimeEnsemble, TrendFollowingVolTarget
from qaad.core.montecarlo import monte_carlo
from qaad.core.walkforward import walk_forward

# Realistic synthetic data (bull/bear/chop regimes)
data = make_regime_switching_ohlcv(n=2000, seed=42)

# Or real data
# data = try_yfinance("SPY", period="5y")

ens = AdaptiveRegimeEnsemble(target_vol=0.11, max_leverage=1.8)
bt = ens.run(data, fee_bps=4, slippage_bps=2.5)
print(bt.summary())

score = ens.score(data)
print(f"Level score: {score.total:.1f} → {score.level}")

# Walk-forward
wf = walk_forward(data, ens.generate_signals, train_bars=504, test_bars=126)
print(wf.summary())

# Monte-Carlo left-tail
mc = monte_carlo(data, ens.generate_signals, n_paths=100)
print(mc.summary())
```

---

### Evolutionary optimizer

```bash
python -m qaad.evolve --strategy trend     --generations 10 --population 16
python -m qaad.evolve --strategy mom       --generations 8  --population 12
python -m qaad.evolve --strategy breakout  --generations 8  --population 12
python -m qaad.evolve --strategy residual  --generations 8  --population 12
python -m qaad.evolve --strategy ensemble  --generations 8  --population 10
```

**Fitness function**

```
0.55 × OOS Sharpe  +  0.25 × MC 5th-pct Sharpe  −  0.20 × (MC 95th-pct MaxDD × 5)
```

Best parameter sets are printed and can be dropped straight into the corresponding strategy class.

---

### Roadmap

- [x] Metrics + backtester + scoring
- [x] Strategy base + examples
- [x] Walk-forward module
- [x] Comparison scripts
- [x] Monte-Carlo robustness
- [x] Adaptive Regime Ensemble
- [x] Evolutionary parameter optimizer (GA)
- [ ] Natural-language → strategy code agent
- [ ] Multi-agent evolutionary loop (hypothesis → code → test → mutate)
- [ ] Live / paper-trading adapter

---

### Disclaimer

Research / educational only.  
Past performance does not guarantee future results.  
Validate thoroughly before risking real capital.

**Author:** [7NSE](https://github.com/7NSE)  
**License:** MIT
