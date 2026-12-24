# Quant Algorithms Automated Developer (QAAD)

Agentic research framework that **builds, backtests, scores, ranks and evolves** quantitative trading strategies.

It can also take any existing strategy / bot and assign it a **0–100 Algo Level** score across five dimensions.

---

### What’s working

| Module | Status | Notes |
|--------|--------|-------|
| Metrics engine | ✅ | Sharpe, Sortino, CAGR, MaxDD, Calmar, Profit Factor, Ulcer Index, Win Rate, Expectancy |
| Vectorized backtester | ✅ | Next-bar execution, fees + slippage, trade log |
| Algo Level Scorer | ✅ | 0–100 across Performance / Robustness / Risk / Sophistication / Implementation |
| Strategy base + examples | ✅ | SMA, RSI, Bollinger, Volatility Breakout |
| Advanced strategies | ✅ | Regime filters, vol targeting, multi-factor momentum, residual MR, filtered breakout |
| **High-conviction edges** | ✅ | Kalman adaptive trend, Vol Risk Premium, Meta-labelled trend, Order-flow imbalance, Funding carry, Residual+Mom hybrid, Crash protection |
| **Adaptive Regime Ensemble v2** | ✅ | Soft-weights all sleeves by regime + dedicated crash overlay + asymmetric vol targeting |
| Walk-forward analysis | ✅ | Rolling IS/OOS folds, OOS/IS ratio |
| **Monte-Carlo robustness** | ✅ | Block-bootstrap paths → 5th-pct Sharpe / MaxDD / Calmar |
| **Evolutionary optimizer** | ✅ | Real GA with WF + MC fitness (`python -m qaad.evolve`) |
| Position sizing upgrades | ✅ | Asymmetric vol target, fractional Kelly, drawdown scaler |
| Comparison scripts | ✅ | Basic, advanced, ensemble, robust, **crazy edges** |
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
git clone https://github.com/NihalShore/Quant-Algorithms-Automated-Developer.git
cd Quant-Algorithms-Automated-Developer

python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -e .

# Basic ranking on synthetic data
python examples/run_comparison.py

# Advanced ranking with walk-forward
python examples/run_advanced_comparison.py

# Full adaptive ensemble
python examples/run_adaptive_ensemble.py

# New high-conviction edges
python examples/run_crazy_edges.py

# Robust ranking (WF + Monte-Carlo)
python examples/run_robust_comparison.py
```

---

### New high-conviction strategies (“crazy edges”)

These are the ones that professional desks actually research or trade:

| Strategy | Idea | Why it can be profitable |
|----------|------|---------------------------|
| **AdaptiveKalmanTrend** | State-space trend filter whose process noise adapts with realised vol | Beats fixed MAs; more reactive in high-vol, smoother in quiet markets |
| **VolatilityRiskPremium** | Sell vol when short-term RV is cheap vs long-term memory; buy protection on spikes | Classic VRP / “sell the surface” edge that funds many CTA books |
| **MetaLabelledTrend** | Dual-MA trend filtered by rolling hit-rate of similar past setups | Only takes the trend trade when historical confidence is high |
| **OrderFlowImbalance** | CLV + volume surprise + range expansion composite | Microstructure proxy without Level-2 data; strong on liquid futures/crypto |
| **FundingCarry** | Fade crowded longs (fast mom + volume + elevated RV) | Collects the “funding” premium that crowded positioning pays |
| **ResidualMomentumHybrid** | Mean-reversion on residual after slow trend, only in direction of medium-term mom, with ATR stops | Stat-arb workhorse: residual MR + momentum filter |
| **CrashProtectionOverlay** | Activates long-vol / short-equity when multiple stress signals fire | Small satellite that reduces left-tail damage of the main book |

All of them feed into the **Adaptive Regime Ensemble v2**, which soft-weights every sleeve according to trend / vol / risk regime and keeps a dedicated crash sleeve.

---

### Using it in your own code

```python
from qaad.utils.data import make_regime_switching_ohlcv, try_yfinance
from qaad.strategies import (
    AdaptiveRegimeEnsemble,
    AdaptiveKalmanTrend,
    MetaLabelledTrend,
    FundingCarry,
    VolatilityRiskPremium,
)
from qaad.core.montecarlo import monte_carlo
from qaad.core.walkforward import walk_forward

# Realistic synthetic data (bull/bear/chop regimes)
data = make_regime_switching_ohlcv(n=2500, seed=42)

# Or real data
# data = try_yfinance("SPY", period="5y")

# Single high-conviction edge
kalman = AdaptiveKalmanTrend(target_vol=0.12)
bt = kalman.run(data, fee_bps=3, slippage_bps=2)
print(bt.summary())
print(f"Level score: {kalman.score(data).total:.1f}")

# Full ensemble (all sleeves + crash overlay)
ens = AdaptiveRegimeEnsemble(target_vol=0.11, max_leverage=1.8, use_crazy=True)
bt = ens.run(data, fee_bps=3, slippage_bps=2)
print(bt.summary())
print(f"Level score: {ens.score(data).total:.1f}")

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

### Project layout

```
qaad/
├── core/
│   ├── metrics.py          # Sharpe, Sortino, CAGR, Ulcer, Expectancy …
│   ├── backtester.py       # vectorized next-bar engine + trade log
│   ├── scoring.py          # 0–100 Algo Level Scorer
│   ├── walkforward.py
│   ├── montecarlo.py
│   ├── regime.py           # trend / vol / risk-on-off
│   └── position_sizing.py  # vol target, asymmetric, Kelly, DD scaler
├── strategies/
│   ├── base.py
│   ├── examples.py         # SMA, RSI, Bollinger, Breakout
│   ├── advanced.py         # Trend+Vol, MultiFactor, Breakout, Residual MR
│   ├── crazy_edge.py       # Kalman, VRP, Meta-label, Flow, Funding, Hybrid, Crash
│   └── adaptive_ensemble.py
├── utils/
│   └── data.py             # synthetic (GBM, regime-switch, GARCH) + yfinance
├── score.py
└── evolve.py               # genetic parameter optimizer
examples/
├── run_comparison.py
├── run_advanced_comparison.py
├── run_adaptive_ensemble.py
├── run_robust_comparison.py
└── run_crazy_edges.py      # NEW
```

---

### Roadmap

- [x] Metrics + backtester + scoring
- [x] Strategy base + examples
- [x] Walk-forward module
- [x] Comparison scripts
- [x] Monte-Carlo robustness
- [x] Adaptive Regime Ensemble
- [x] Evolutionary parameter optimizer (GA)
- [x] High-conviction edges (Kalman, VRP, meta-label, flow, funding, hybrid)
- [x] Asymmetric vol targeting + drawdown scaler + fractional Kelly
- [ ] Natural-language → strategy code agent
- [ ] Multi-agent evolutionary loop (hypothesis → code → test → mutate)
- [ ] Live / paper-trading adapter
- [ ] Multi-asset risk-parity portfolio layer

---

### Fixes in this fork

- Robust CAGR that never crashes on zero/negative equity
- Trades count always present in metrics
- Expectancy metric added
- Asymmetric volatility targeting (higher risk budget in calm regimes)
- Drawdown-aware position scaler
- Fractional Kelly sizing helper
- Ensemble now includes the new edges + dedicated crash overlay
- Cleaner package exports

---

### Disclaimer

Research / educational only.  
Past performance does not guarantee future results.  
Validate thoroughly (walk-forward + Monte-Carlo + real data) before risking real capital.

**Original author:** [7NSE](https://github.com/7NSE)  
**This fork enhancements:** NihalShore + Grok  
**License:** MIT
