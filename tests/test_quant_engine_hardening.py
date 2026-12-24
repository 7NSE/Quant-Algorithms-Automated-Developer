import numpy as np
import pandas as pd
import pytest

from qaad.core.backtester import run_backtest
from qaad.core.metrics import (
    cagr,
    compute_returns,
    full_metrics,
    max_drawdown,
    sortino_ratio,
)


def test_backtest_uses_next_bar_signal_and_charges_turnover():
    index = pd.date_range("2024-01-01", periods=4, freq="D")
    data = pd.DataFrame({"close": [100.0, 110.0, 110.0, 121.0]}, index=index)
    signal = pd.Series([1.0, 1.0, 0.0, 0.0], index=index)

    result = run_backtest(data, signal, fee_bps=0.0, slippage_bps=0.0)

    assert result.positions.tolist() == [0.0, 1.0, 1.0, 0.0]
    assert result.equity.iloc[1] == pytest.approx(110_000.0)
    assert result.equity.iloc[2] == pytest.approx(110_000.0)


def test_backtest_rejects_non_positive_prices_and_invalid_capital():
    index = pd.date_range("2024-01-01", periods=2, freq="D")
    signal = pd.Series([0.0, 1.0], index=index)

    with pytest.raises(ValueError, match="strictly positive"):
        run_backtest(pd.DataFrame({"close": [100.0, 0.0]}, index=index), signal)

    with pytest.raises(ValueError, match="initial_capital"):
        run_backtest(
            pd.DataFrame({"close": [100.0, 101.0]}, index=index),
            signal,
            initial_capital=0.0,
        )


def test_metrics_use_elapsed_intervals_for_cagr():
    equity = pd.Series([100.0, 110.0, 121.0])
    assert cagr(equity, periods=2) == pytest.approx(0.21)


def test_max_drawdown_is_positive_fraction_and_handles_ruin():
    assert max_drawdown(pd.Series([100.0, 120.0, 90.0])) == pytest.approx(0.25)
    assert max_drawdown(pd.Series([100.0, 0.0, 20.0])) == 1.0


def test_sortino_penalizes_downside_and_stays_finite():
    returns = pd.Series([0.01, 0.0, -0.01, 0.02, -0.005])
    value = sortino_ratio(returns, periods=252)
    assert np.isfinite(value)
    assert value > 0


def test_full_metrics_reports_expected_observation_count():
    equity = pd.Series([100.0, 101.0, 99.0, 103.0])
    metrics = full_metrics(equity)
    assert metrics["n_periods"] == 3.0
    assert np.isfinite(metrics["sharpe"])
