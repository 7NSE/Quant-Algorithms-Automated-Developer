import math
import numpy as np
import pandas as pd
import pytest

from qaad.core.backtester import run_backtest
from qaad.core.features import (
    efficiency_ratio,
    ewma_vol,
    realised_vol_garman_klass,
    residual_momentum,
    rolling_zscore,
)
from qaad.core.metrics import cvar, full_metrics, max_drawdown
from qaad.core.montecarlo import monte_carlo
from qaad.core.robustness import parameter_sensitivity
from qaad.core.scoring import AlgoLevelScorer, compare_algos
from qaad.core.walkforward import walk_forward
from qaad.strategies import (
    AdaptiveRegimeEnsemble,
    BreakoutWithFilter,
    CrossSectionalComposite,
    CrossSectionalMomentum,
    MultiFactorMomentum,
    ResidualMeanReversion,
    SMACrossover,
    TrendFollowingVolTarget,
)
from qaad.strategies.cross_section import cross_sectional_ranks
from qaad.utils.data import make_regime_switching_ohlcv


def _make_data(n: int = 800, seed: int = 7) -> pd.DataFrame:
    return make_regime_switching_ohlcv(n=n, seed=seed)


def test_scoring_discriminates_elite_retail_and_overfit():
    scorer = AlgoLevelScorer()
    elite = scorer.score(
        metrics={
            "sharpe": 1.85,
            "sortino": 2.6,
            "profit_factor": 1.9,
            "cagr": 0.22,
            "max_drawdown": 0.11,
            "win_rate": 0.58,
        },
        robustness_metrics={
            "walk_forward_ratio": 0.88,
            "param_sensitivity": 0.18,
            "mc_sharpe_p5": 0.95,
            "mc_maxdd_p95": 0.15,
            "mc_prob_positive": 0.92,
        },
        sophistication_signals={
            "num_features": 8,
            "has_regime_filter": 1.0,
            "adaptive_sizing": 1.0,
            "multi_timeframe": 1.0,
            "risk_parity_or_vol_target": 1.0,
        },
        implementation_signals={
            "has_transaction_costs": 1.0,
            "no_lookahead": 1.0,
            "realistic_slippage": 1.0,
            "clean_code": 1.0,
            "position_sizing_present": 1.0,
        },
    )
    retail = scorer.score(
        metrics={
            "sharpe": 0.95,
            "sortino": 1.3,
            "profit_factor": 1.35,
            "cagr": 0.14,
            "max_drawdown": 0.22,
            "win_rate": 0.61,
        },
        robustness_metrics={"walk_forward_ratio": 0.62, "param_sensitivity": 0.55},
        sophistication_signals={"num_features": 3, "has_regime_filter": 0.0},
        implementation_signals={"has_transaction_costs": 0.5, "no_lookahead": 1.0, "position_sizing_present": 0.5},
    )
    overfit = scorer.score(
        metrics={
            "sharpe": 2.8,
            "sortino": 3.5,
            "profit_factor": 2.4,
            "cagr": 0.45,
            "max_drawdown": 0.07,
        },
        robustness_metrics={"walk_forward_ratio": 0.25, "param_sensitivity": 0.85},
        sophistication_signals={"num_features": 12},
        implementation_signals={"has_transaction_costs": 0.0, "no_lookahead": 0.0},
    )

    assert elite.total >= 89.0
    assert "Elite" in elite.level
    assert elite.total > retail.total > overfit.total
    assert overfit.total < 40.0
    assert "lookahead_bias_detected" in overfit.details["flags"]
    assert "overfit_warning" in overfit.details["flags"]

    df = compare_algos({"elite": elite, "retail": retail, "overfit": overfit})
    assert list(df["algo"]) == ["elite", "retail", "overfit"]


def test_scoring_responds_to_mc_left_tail_and_guards_flat_cash():
    scorer = AlgoLevelScorer()
    base_metrics = {"sharpe": 1.5, "sortino": 2.1, "profit_factor": 1.7, "cagr": 0.18, "max_drawdown": 0.10}
    strong_tail = scorer.score(
        metrics=base_metrics,
        robustness_metrics={"walk_forward_ratio": 0.85, "param_sensitivity": 0.2, "mc_sharpe_p5": 0.9, "mc_maxdd_p95": 0.12},
    )
    weak_tail = scorer.score(
        metrics=base_metrics,
        robustness_metrics={"walk_forward_ratio": 0.85, "param_sensitivity": 0.2, "mc_sharpe_p5": -0.7, "mc_maxdd_p95": 0.45},
    )
    assert strong_tail.robustness > weak_tail.robustness + 15.0

    flat = scorer.score(
        metrics={"sharpe": 0.0, "sortino": 0.0, "profit_factor": 0.0, "cagr": 0.0, "max_drawdown": 0.0},
    )
    assert flat.risk_control <= 50.0


def test_scoring_custom_weights_do_not_mutate_defaults():
    custom = AlgoLevelScorer(weights={"performance": 0.6, "robustness": 0.4, "risk_control": 0.0, "sophistication": 0.0, "implementation": 0.0})
    default = AlgoLevelScorer()
    assert math.isclose(sum(custom.WEIGHTS.values()), 1.0)
    assert math.isclose(default.WEIGHTS["performance"], 0.25)


def test_walk_forward_warmup_and_negative_ratio_guard():
    data = _make_data(n=1000, seed=11)
    strat = TrendFollowingVolTarget(fast=20, slow=100, target_vol=0.12)
    wf = walk_forward(data, strat.generate_signals, train_bars=300, test_bars=80, step_bars=80, use_warmup=True)
    # With warmup, long-lookback strategy should be active during test folds.
    assert any(f.test_metrics.get("max_drawdown", 0.0) > 0.0 for f in wf.folds)
    assert 0.0 <= wf.positive_fold_frac <= 1.0
    assert np.isfinite(wf.fold_sharpe_std)

    # Always-losing signal must never receive a positive OOS/IS ratio from -/- division.
    def losing_signal(df: pd.DataFrame) -> pd.Series:
        return pd.Series(1.0, index=df.index)

    idx = pd.date_range("2020-01-01", periods=500, freq="B")
    falling = pd.DataFrame({"close": 100.0 * (0.998 ** np.arange(500))}, index=idx)
    wf_bad = walk_forward(falling, losing_signal, train_bars=200, test_bars=60, step_bars=60)
    assert wf_bad.oos_is_ratio == 0.0


def test_monte_carlo_supports_none_seed_and_reports_left_tail():
    data = _make_data(n=400, seed=3)
    strat = SMACrossover(fast=10, slow=30)
    mc = monte_carlo(data, strat.generate_signals, n_paths=10, block_size=15, seed=None)
    assert mc.n_paths == 10
    assert np.isfinite(mc.sharpe_cvar_p5)
    assert 0.0 <= mc.prob_positive_sharpe <= 1.0


def test_features_residual_momentum_and_vol_estimators_are_finite():
    data = _make_data(n=500, seed=5)
    rm = residual_momentum(data["close"], benchmark=None, horizon=60)
    assert np.isfinite(rm.to_numpy()).all()

    gk = realised_vol_garman_klass(data["open"], data["high"], data["low"], data["close"], window=20)
    assert (gk.dropna() >= 0.0).all()

    ev = ewma_vol(data["close"], span=20)
    assert (ev.dropna() >= 0.0).all()

    er = efficiency_ratio(data["close"], window=20)
    assert ((er >= 0.0) & (er <= 1.0)).all()

    z = rolling_zscore(pd.Series([0.0, 1.0, np.inf, -np.inf, 2.0] * 30), window=10)
    assert np.isfinite(z.to_numpy()).all()


def test_breakout_strategy_actually_holds_positions():
    data = _make_data(n=800, seed=21)
    bt = BreakoutWithFilter(channel=40, exit_channel=16, target_vol=0.14).run(data)
    assert (bt.positions.abs() > 0.05).sum() > 20
    assert bt.metrics["max_drawdown"] > 0.0


def test_cross_sectional_ranks_and_strategies_produce_nonzero_weights():
    idx = pd.date_range("2022-01-01", periods=300, freq="B")
    rng = np.random.default_rng(7)
    panels = {}
    for i in range(6):
        drift = 0.0005 * (i - 2.5)
        rets = rng.normal(drift, 0.01, len(idx))
        close = 100.0 * np.cumprod(1.0 + rets)
        panels[f"S{i}"] = pd.DataFrame({"open": close, "high": close * 1.002, "low": close * 0.998, "close": close, "volume": 1000.0}, index=idx)

    score_df = pd.DataFrame({k: v["close"].pct_change(20) for k, v in panels.items()})
    ranks = cross_sectional_ranks(score_df)
    assert ranks.notna().sum().sum() > 0
    assert np.isclose(ranks.dropna().min().min(), 0.0)
    assert np.isclose(ranks.dropna().max().max(), 1.0)

    for cls in (CrossSectionalMomentum, CrossSectionalComposite):
        w = cls(panels=panels, weighting="inv_vol").generate_weights()
        assert (w.abs().sum(axis=1) > 0.0).sum() > 50


def test_metrics_max_drawdown_nonnegative_zero_and_cvar():
    rising = pd.Series([100.0, 105.0, 110.0, 115.0])
    dd = max_drawdown(rising)
    assert dd == 0.0 and not math.copysign(1.0, dd) < 0.0

    r = pd.Series([-0.05, -0.04, 0.01, 0.02, 0.01, 0.0, -0.01, 0.02, 0.01, 0.03])
    assert cvar(r, alpha=0.2) > 0.0
    m = full_metrics(pd.Series([100.0, 101.0, 99.0, 102.0, 98.0, 103.0]))
    assert "cvar_95" in m and m["cvar_95"] >= 0.0


def test_parameter_sensitivity_returns_bounded_value():
    data = _make_data(n=700, seed=13)
    res = parameter_sensitivity(
        data,
        strategy_factory=TrendFollowingVolTarget,
        base_params={"fast": 20, "slow": 80, "target_vol": 0.12},
        perturbations=(-0.2, 0.2),
    )
    assert 0.0 <= res.sensitivity <= 1.0
    assert len(res.neighbor_sharpes) > 0


@pytest.mark.parametrize(
    "strategy_factory",
    [
        lambda: TrendFollowingVolTarget(fast=16, slow=72, target_vol=0.12),
        lambda: MultiFactorMomentum(horizons=(15, 45, 90), target_vol=0.10),
        lambda: BreakoutWithFilter(channel=40, exit_channel=16, target_vol=0.14),
        lambda: ResidualMeanReversion(trend_window=60, z_window=30, target_vol=0.08),
        lambda: AdaptiveRegimeEnsemble(target_vol=0.12, max_leverage=1.8),
        lambda: AdaptiveRegimeEnsemble(target_vol=0.12, max_leverage=1.8, use_crazy=True),
    ],
)
def test_strategies_are_strictly_causal(strategy_factory):
    """Signals at time t must not change when future bars after t are removed."""
    data = _make_data(n=500, seed=42)
    cutoff = 350
    sig_full = strategy_factory().generate_signals(data).iloc[:cutoff]
    sig_trunc = strategy_factory().generate_signals(data.iloc[:cutoff])
    pd.testing.assert_series_equal(sig_full, sig_trunc, rtol=1e-10, atol=1e-10)


def test_crazy_edge_strategies_are_causal_and_finite():
    from qaad.strategies import (
        AdaptiveKalmanTrend,
        CrashProtectionOverlay,
        FundingCarry,
        MetaLabelledTrend,
        OrderFlowImbalance,
        ResidualMomentumHybrid,
        VolatilityRiskPremium,
    )

    data = _make_data(n=500, seed=42)
    cutoff = 350
    for cls in (
        VolatilityRiskPremium,
        AdaptiveKalmanTrend,
        OrderFlowImbalance,
        CrashProtectionOverlay,
        FundingCarry,
        MetaLabelledTrend,
        ResidualMomentumHybrid,
    ):
        sig_full = cls().generate_signals(data).iloc[:cutoff]
        sig_trunc = cls().generate_signals(data.iloc[:cutoff])
        assert np.isfinite(sig_full.fillna(0.0).to_numpy()).all()
        pd.testing.assert_series_equal(sig_full, sig_trunc, rtol=1e-9, atol=1e-9)


def test_backtest_reports_expectancy_and_trades_count():
    data = _make_data(n=500, seed=7)
    bt = SMACrossover(fast=10, slow=30).run(data)
    assert "expectancy" in bt.metrics
    assert "trades" in bt.metrics
    assert bt.metrics["trades"] == float(len(bt.trades))
    assert "Expectancy" in bt.summary()


def test_adaptive_ensemble_use_crazy_does_not_double_count_ml():
    ens = AdaptiveRegimeEnsemble(use_crazy=True, use_online_affinities=False)
    soph = ens._default_sophistication()
    assert soph["meta_label"] == 1.0
    assert soph["ml_component"] == 0.0


def test_multi_asset_alpha_portfolio_is_strictly_causal_and_finite():
    from qaad.core.reality_sim import make_realistic_multi_asset_market
    from qaad.strategies import MultiAssetAlphaPortfolio

    panels = make_realistic_multi_asset_market(n_bars=400, seed=19, include_crypto=False)
    cutoff = 280
    w_full = MultiAssetAlphaPortfolio(panels=panels, target_vol=0.12).generate_portfolio_weights(panels).iloc[:cutoff]
    trunc_panels = {k: v.iloc[:cutoff] for k, v in panels.items()}
    w_trunc = MultiAssetAlphaPortfolio(panels=trunc_panels, target_vol=0.12).generate_portfolio_weights(trunc_panels)

    assert np.isfinite(w_full.to_numpy()).all()
    pd.testing.assert_frame_equal(w_full, w_trunc, rtol=1e-9, atol=1e-9)


def test_realistic_backtest_scales_costs_and_rejects_zero_delay():
    from qaad.core.reality_sim import make_realistic_multi_asset_market, run_realistic_backtest
    from qaad.strategies import MultiAssetAlphaPortfolio

    panels = make_realistic_multi_asset_market(n_bars=300, seed=7, include_crypto=False)
    w = MultiAssetAlphaPortfolio(panels=panels, target_vol=0.12).generate_portfolio_weights(panels)

    bt1 = run_realistic_backtest(panels, w, delay_bars=1, cost_multiplier=1.0)
    bt2 = run_realistic_backtest(panels, w, delay_bars=1, cost_multiplier=2.5)
    assert bt2.total_cost_drag_annual > bt1.total_cost_drag_annual
    assert np.isfinite(bt1.metrics["sharpe"])

    with pytest.raises(ValueError, match="delay_bars"):
        run_realistic_backtest(panels, w, delay_bars=0)


def test_scorer_sample_shrinkage_cvar_stress_and_summary():
    scorer = AlgoLevelScorer()
    long_sample = scorer.score(
        metrics={"sharpe": 2.0, "sortino": 2.8, "profit_factor": 2.0, "cagr": 0.25, "max_drawdown": 0.08, "cvar_95": 0.008, "n_periods": 756.0},
        robustness_metrics={"walk_forward_ratio": 0.9, "param_sensitivity": 0.15, "mc_sharpe_p5": 1.0, "mc_sharpe_cvar_p5": 0.8, "mc_maxdd_p95": 0.12, "fold_sharpe_std": 0.5, "cost_stress_retention": 0.95, "delay_retention": 0.98},
        sophistication_signals={"num_features": 8, "has_regime_filter": 1.0, "adaptive_sizing": 1.0, "multi_asset": 1.0},
        implementation_signals={"has_transaction_costs": 1.0, "no_lookahead": 1.0, "realistic_slippage": 1.0, "clean_code": 1.0, "position_sizing_present": 1.0, "execution_delay_tested": 1.0},
    )
    short_sample = scorer.score(
        metrics={"sharpe": 2.0, "sortino": 2.8, "profit_factor": 2.0, "cagr": 0.25, "max_drawdown": 0.08, "cvar_95": 0.04, "n_periods": 60.0},
        robustness_metrics={"walk_forward_ratio": 0.9, "param_sensitivity": 0.15, "mc_sharpe_p5": 1.0, "mc_sharpe_cvar_p5": -0.8, "mc_maxdd_p95": 0.12, "fold_sharpe_std": 2.8, "cost_stress_retention": 0.2, "delay_retention": 0.3},
    )

    assert short_sample.performance < long_sample.performance
    assert short_sample.risk_control < long_sample.risk_control
    assert short_sample.robustness < long_sample.robustness
    assert "short_sample_warning" in short_sample.details["flags"]
    assert "fat_tail_warning" in short_sample.details["flags"]
    assert short_sample.weakest_dimension in {"performance", "robustness", "risk_control", "sophistication", "implementation"}
    assert "Weakest dim" in short_sample.summary()
    assert "sub_scores" in long_sample.details


def test_diagnostics_computes_over_100_finite_stats():
    from qaad.core.diagnostics import compute_100plus_stats

    rng = np.random.default_rng(7)
    idx = pd.date_range("2020-01-01", periods=600, freq="B")
    rets = pd.Series(rng.normal(0.0005, 0.01, len(idx)), index=idx)
    bench = pd.Series(rng.normal(0.0003, 0.012, len(idx)), index=idx)
    eq = 100_000.0 * (1.0 + rets).cumprod()
    w = pd.DataFrame({"A": np.full(len(idx), 0.6), "B": np.full(len(idx), 0.4)}, index=idx)
    costs = pd.Series(np.full(len(idx), 0.0001), index=idx)

    stats = compute_100plus_stats(rets, equity=eq, weights=w, benchmark_returns=bench, costs=costs, n_trials=12)
    assert len(stats) >= 115
    assert all(np.isfinite(v) for v in stats.values())
    assert 0.0 <= stats["psr_gt0"] <= 1.0
    assert 0.0 <= stats["dsr_prob"] <= 1.0
    assert 0.0 <= stats["jb_pvalue"] <= 1.0
    assert stats["var_99"] >= stats["var_95"] >= stats["var_90"] >= 0.0
    assert stats["cvar_99"] >= stats["cvar_95"] >= stats["cvar_90"] >= 0.0
    assert stats["avg_gross_leverage"] == pytest.approx(1.0)


def test_diagnostics_handles_flat_and_nonfinite_inputs():
    from qaad.core.diagnostics import compute_100plus_stats

    flat = pd.Series([0.0] * 30)
    st_flat = compute_100plus_stats(flat)
    assert len(st_flat) >= 115
    assert all(np.isfinite(v) for v in st_flat.values())
    assert st_flat["sharpe"] == 0.0
    assert st_flat["max_drawdown"] == 0.0

    noisy = pd.Series([0.01, np.nan, np.inf, -np.inf, -0.005, 0.002] * 10)
    st_noisy = compute_100plus_stats(noisy)
    assert all(np.isfinite(v) for v in st_noisy.values())




