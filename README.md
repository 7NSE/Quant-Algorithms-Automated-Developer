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
| **NL → strategy agent** | ✅ | Template-based code gen (SMA, RSI, breakout, trend+vol) |
| **Multi-agent evolutionary loop** | ✅ | Hypothesis → Coder → Evaluator → Mutator |
| **Paper-trading adapter** | ✅ | yfinance feed + position sizing + cost model + equity log |
| **CCXT broker adapter** | ✅ | Sandbox / live via any CCXT exchange + LiveTrader |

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
source .venv/bin/activate
pip install -e .

# Rankings
python examples/run_comparison.py
python examples/run_advanced_comparison.py
python examples/run_adaptive_ensemble.py
python examples/run_robust_comparison.py

# Parameter evolution
python -m qaad.evolve --strategy ensemble --generations 8 --population 12

# Multi-agent discovery loop
python -m qaad.agents.multi_agent --generations 6 --population 10

# Scoring demo
python -m qaad.score --example
```

---

### Project layout

```
qaad/
├── core/           metrics, backtester, scoring, walkforward, montecarlo, regime, sizing
├── strategies/     base, examples, advanced, adaptive_ensemble
├── agents/         nl_strategy, multi_agent
├── live/           paper, broker_base (CCXT + LiveTrader)
├── utils/          data generators + yfinance
├── score.py
└── evolve.py
examples/
├── run_comparison.py
├── run_advanced_comparison.py
├── run_adaptive_ensemble.py
└── run_robust_comparison.py
```

---

### Using the new agents & live layer

```python
from qaad.agents import generate_from_idea, instantiate_from_idea, run_multi_agent_loop
from qaad.live import PaperTrader, CcxtBroker, LiveTrader
from qaad.strategies import AdaptiveRegimeEnsemble

# NL idea → strategy
gen = generate_from_idea("RSI mean reversion period 10 lower 25 upper 75")
print(gen.source_code)
strat = instantiate_from_idea("SMA crossover fast 15 slow 50")

# Multi-agent evolutionary discovery
winners = run_multi_agent_loop(generations=5, population=8)
print(winners[0].idea, winners[0].fitness)

# Paper trading (yfinance)
trader = PaperTrader(strategy=AdaptiveRegimeEnsemble(), symbol="SPY")
trader.run_once()
print(trader.summary())

# CCXT sandbox / live (requires pip install ccxt + API keys)
# broker = CcxtBroker(exchange_id="binance", sandbox=True, api_key="...", secret="...")
# live = LiveTrader(strategy=AdaptiveRegimeEnsemble(), broker=broker, symbol="BTC/USDT")
# print(live.run_once(timeframe="1h"))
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
- [x] NL → strategy agent
- [x] Multi-agent evolutionary loop
- [x] Paper-trading adapter
- [x] CCXT broker adapter + LiveTrader
- [ ] Full LLM-backed NL agent (open-ended codegen)
- [ ] IBKR adapter
- [ ] Scheduled live loop + risk limits dashboard

---

### Disclaimer

Research / educational only.  
Past performance does not guarantee future results.  
Validate thoroughly before risking real capital.

**Author:** [7NSE](https://github.com/7NSE)  
**License:** MIT
