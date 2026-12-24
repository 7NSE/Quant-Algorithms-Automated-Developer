# Quant Algorithms Automated Developer (QAAD)

Agentic research framework that **builds, backtests, stress-tests, scores, ranks, and evolves** quantitative trading strategies.

It can also evaluate any strategy / bot and assign it a **0–100 Algo Level** score across five weighted dimensions.

---

### What’s working

| Module | Status | Notes |
|--------|--------|-------|
| Metrics engine | ✅ | Sharpe, Sortino, CAGR, MaxDD, Calmar, Profit Factor, Ulcer Index, CVaR 95%, Win Rate, Expectancy, Trades |
| Vectorized backtester | ✅ | Validated next-bar execution, turnover-based fees + slippage, trade log |
| Algo Level Scorer | ✅ | Smooth continuous 0–100 scoring across Performance / Robustness / Risk / Sophistication / Implementation with MC left-tail, look-ahead cap, and flat-cash guard |
| Feature store & labels | ✅ | Multi-estimator vol (close, Parkinson, Garman-Klass, EWMA), Kaufman ER, residual momentum, FFD, triple-barrier labels |
| Strategy base + examples | ✅ | SMA, RSI, Bollinger, Volatility Breakout |
| Advanced strategies | ✅ | Direction-aware regime scaling, EWMA vol targeting, smoothing, rebalance deadband (`TrendFollowingVolTarget`, `MultiFactorMomentum`, `BreakoutWithFilter`, `ResidualMeanReversion`) |
| **Adaptive Regime Ensemble** | ✅ | Soft-weights core (and optional `use_crazy=True`) sleeves with causal adaptive tilting, RMS conviction normalization, panic gate, and post-gate `CrashProtectionOverlay` |
| **Extended edge sleeves** | ✅ | `VolatilityRiskPremium`, `AdaptiveKalmanTrend`, `OrderFlowImbalance`, `CrashProtectionOverlay`, `FundingCarry`, `MetaLabelledTrend`, `ResidualMomentumHybrid` |
| **Cross-sectional & portfolio** | ✅ | `CrossSectionalMomentum`, `CrossSectionalComposite`, `EnsembleWithCrossSection`, purged `MetaLabelStrategy` |
| **MultiAssetAlphaPortfolio** | ✅ | 4-sleeve systematic portfolio (TSMOM, smooth channel, CS momentum, calm-carry) with diagonal-shrunk covariance ex-ante vol targeting, causal sleeve tilting, deadband, and drawdown throttle |
| **Reality simulation suite** | ✅ | 12-asset / 5-class macro-regime market generator + dynamic spreads, square-root impact, short borrow, cash yield, margin financing, `T+1`/`T+2` latency, crisis & zero-drift GBM controls |
| Walk-forward analysis | ✅ | Rolling IS/OOS folds with causal history warmup, guarded OOS/IS ratio, fold Sharpe std, positive fold fraction |
| **Monte-Carlo robustness** | ✅ | Circular block-bootstrap paths → 5th-pct Sharpe, CVaR 5% Sharpe, `P(Sharpe > 0)`, 95th-pct MaxDD, Calmar |
| **Parameter sensitivity** | ✅ | Perturbation-based neighborhood stability analyzer (`qaad.core.robustness`) |
| **Evolutionary optimizer** | ✅ | Real GA with WF + MC fitness (`python -m qaad.evolve`) |
| **NL → strategy agent** | ✅ | Template-based code gen (SMA, RSI, breakout, trend+vol) |
| **Multi-agent evolutionary loop** | ✅ | Hypothesis → Coder → Evaluator → Mutator |
| **Paper-trading & CCXT adapters** | ✅ | yfinance paper ledger + CCXT sandbox/live broker adapter + `LiveTrader` |
| Test suite | ✅ | 28 `pytest` tests including accounting hardening, robustness checks, and strict prefix-invariance causality tests |

---

### Algo Level Score (0–100)

Continuous piecewise-linear scoring across five weighted dimensions (`qaad.core.scoring.AlgoLevelScorer`):

| Dimension | Weight | Metrics & Sub-Weights | Guards & Adjustments |
|-----------|-------:|-----------------------|----------------------|
| **Performance** | **57.8%** | Sharpe (40), Sortino (25), Profit Factor (20), CAGR (15) | Confidence shrinkage toward 50 when `n_periods < 252` (`short_sample_warning` if `< 126`) |
| **Robustness** | **84.6** | Walk-forward ratio & fold consistency (45), parameter sensitivity (25), MC left-tail — p5 Sharpe, CVaR 5%, `P(Sh > 0)`, p95 MaxDD (30) | Fold dispersion penalty (`fold_sharpe_std > 1.2`), cost/latency stress retention (`-6` to `+5`), overfit cap (`≤ 22` if IS Sharpe `> 1.2` & WF `< 0.40`) |
| **Risk Control** | **72.8%** | Max Drawdown (45 / 55), Ulcer Index (20 / 25), Calmar (20), daily CVaR 95% (15 when provided) | `fat_tail_warning` if CVaR 95% `≥ 3.0%`; flat-cash equity capped at `≤ 50` |
| **Sophistication** | **96%** | Feature depth (capped), regime filters, adaptive sizing, multi-timeframe, vol target / risk parity, ML, meta-label, stops, multi-asset | Capped per category so extra noisy features cannot dominate architecture |
| **Implementation** | **100%** | Transaction costs, no look-ahead, realistic slippage, clean code, position sizing, optional delay & financing realism | Hard cap (`≤ 20` dim, **`≤ 38` total**) with `lookahead_bias_detected` if `no_lookahead == 0` |

| Score Range | Tier | Meaning |
|------------:|------|---------|
| **89–100** | **Elite / Institutional-grade** | Strong risk-adjusted returns, resilient OOS / MC left-tail, tight drawdowns, clean causal execution |
| **75–88** | **Advanced** | Solid multi-factor / regime-aware edge with good OOS survival and risk control |
| **60–74** | **Intermediate** | Viable strategy core; usually needs better OOS consistency, lower drawdown, or diversification |
| **40–59** | **Basic / Retail** | Simple or under-performing edge; high sensitivity to costs or regime shifts |
| **< 40** | **Weak / Overfit or broken** | Negative edge, severe drawdown, overfitting collapse, or look-ahead bias |

> `ScoreBreakdown.summary()` reports every dimension score, active warning flags, and `weakest_dimension` to pinpoint the highest-leverage fix.

---

### Verified Reality Simulation Benchmark

8-seed mean across 12 synthetic assets in 5 asset classes (`normal` macro-regime scenario, `2520` daily bars, full commissions, volatility-scaled spreads, square-root market impact, short borrow fees, cash yield, and margin financing):

| Strategy | Sharpe | Sortino | CAGR | PF | MaxDD | OOS Sh | WF Ratio | Pos Folds | MC p5 | Turnover | Score |
|----------|-------:|--------:|-----:|---:|------:|-------:|---------:|----------:|------:|---------:|------:|
| `MultiAssetAlphaPortfolio` | **+0.69** | **+1.01** | +3.1% | **1.13** | **9.7%** | **+0.58** | **0.96** | **66%** | **+0.19** | **8.5x** | **74.8** |
| `AdaptiveRegimeEnsemble(use_crazy=True)` | +0.61 | +0.93 | +3.3% | **1.14** | 11.3% | +0.34 | 0.64 | 53% | +0.07 | 9.4x | 68.5 |
| `BuyHold_EQ` | +0.39 | +0.57 | +6.3% | 1.07 | 46.1% | +0.43 | 0.78 | 60% | -0.12 | 0.1x | 35.2 |
| `SMA_EQ` | -0.01 | -0.01 | -2.6% | 1.00 | 61.2% | +0.10 | 0.55 | 51% | -0.54 | 15.0x | 32.9 |

---

### Quick start

```bash
git clone https://github.com/7NSE/Quant-Algorithms-Automated-Developer.git
cd Quant-Algorithms-Automated-Developer

python -m venv .venv
source .venv/bin/activate
pip install -e ".[dev]"

# Run tests
pytest -v

# Rankings & benchmarks
python examples/run_comparison.py
python examples/run_advanced_comparison.py
python examples/run_adaptive_ensemble.py
python examples/run_robust_comparison.py
python examples/run_cross_section.py
python examples/run_crazy_edges.py
python examples/run_reality_simulation.py

# Parameter evolution
python -m qaad.evolve --strategy ensemble --generations 8 --population 12

# Multi-agent discovery loop
python -m qaad.agents.multi_agent --generations 6 --population 10

# Scoring demo
python -m qaad.score --example
```

---

### Project layout

```text
qaad/
├── core/           metrics, backtester, scoring, robustness, walkforward,
│                   montecarlo, reality_sim, features, labels, regime, position_sizing
├── strategies/     base, examples, advanced, adaptive_ensemble, crazy_edge,
│                   cross_section, portfolio, meta_label, institutional
├── agents/         nl_strategy, multi_agent
├── live/           paper, broker_base (CCXT + LiveTrader)
├── utils/          data generators + yfinance
├── score.py
└── evolve.py
examples/
├── run_comparison.py
├── run_advanced_comparison.py
├── run_adaptive_ensemble.py
├── run_robust_comparison.py
├── run_cross_section.py
├── run_crazy_edges.py
└── run_reality_simulation.py
tests/
├── test_quant_engine_hardening.py
└── test_engine_and_strategies.py
```

---

### Using the portfolio, agents & live layer

```python
from qaad.core.reality_sim import make_realistic_multi_asset_market, run_realistic_backtest
from qaad.strategies import AdaptiveRegimeEnsemble, MultiAssetAlphaPortfolio
from qaad.agents import generate_from_idea, instantiate_from_idea, run_multi_agent_loop
from qaad.live import PaperTrader, CcxtBroker, LiveTrader

# Realistic multi-asset simulation
panels = make_realistic_multi_asset_market(n_bars=2520, seed=42, scenario="normal")
portfolio = MultiAssetAlphaPortfolio(panels=panels, target_vol=0.12)
weights = portfolio.generate_portfolio_weights(panels)
bt = run_realistic_backtest(panels, weights, delay_bars=1, cost_multiplier=1.0)
print(bt.summary())

# NL idea → strategy
gen = generate_from_idea("RSI mean reversion period 10 lower 25 upper 75")
print(gen.source_code)
strat = instantiate_from_idea("SMA crossover fast 15 slow 50")

# Multi-agent evolutionary discovery
winners = run_multi_agent_loop(generations=5, population=8)
print(winners[0].idea, winners[0].fitness)

# Paper trading (yfinance)
trader = PaperTrader(strategy=AdaptiveRegimeEnsemble(use_crazy=True), symbol="SPY")
trader.run_once()
print(trader.summary())

# CCXT sandbox / live (requires pip install ccxt + API keys)
# broker = CcxtBroker(exchange_id="binance", sandbox=True, api_key="...", secret="...")
# live = LiveTrader(strategy=AdaptiveRegimeEnsemble(), broker=broker, symbol="BTC/USDT")
# print(live.run_once(timeframe="1h"))
```

---

### Roadmap

- [x] Validated metrics + next-bar backtester + continuous scorer
- [x] Strategy base, basic, advanced, and extended edge sleeves
- [x] Walk-forward warmup + Monte-Carlo left-tail + perturbation sensitivity
- [x] Adaptive Regime Ensemble + post-gate crash overlay
- [x] Cross-sectional rank + purged meta-labeling strategies
- [x] MultiAssetAlphaPortfolio + realistic multi-asset friction/stress simulator
- [x] Evolutionary parameter optimizer (GA)
- [x] NL → strategy agent + multi-agent evolutionary loop
- [x] Paper-trading adapter + CCXT broker adapter + LiveTrader
- [x] Unit, regression, and strict causality test suite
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
