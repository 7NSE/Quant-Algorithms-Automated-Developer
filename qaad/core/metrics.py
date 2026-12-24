"""Validated performance and risk metrics for equity curves and returns."""

from __future__ import annotations

from typing import Dict
import numpy as np
import pandas as pd


def _clean(series: pd.Series) -> pd.Series:
    """Coerce numeric observations and remove non-finite values."""
    values = pd.to_numeric(series, errors="coerce")
    return values.replace([np.inf, -np.inf], np.nan).dropna()


def _safe(value: float, cap: float = 50.0) -> float:
    """Return a finite, bounded metric value."""
    if not np.isfinite(value):
        return cap if value > 0 else -cap if value < 0 else 0.0
    return float(np.clip(value, -cap, cap))


def compute_returns(equity: pd.Series) -> pd.Series:
    eq = _clean(equity)
    if len(eq) < 2:
        return pd.Series(dtype=float, index=eq.index[:0])
    if (eq <= 0).any():
        raise ValueError("Equity must remain strictly positive to compute percentage returns.")
    return eq.pct_change().replace([np.inf, -np.inf], np.nan).dropna()


def sharpe_ratio(returns: pd.Series, periods: int = 252, risk_free: float = 0.0) -> float:
    if periods <= 0:
        raise ValueError("periods must be positive")
    r = _clean(returns)
    if len(r) < 2:
        return 0.0
    excess = r - risk_free / periods
    volatility = float(excess.std(ddof=1))
    if not np.isfinite(volatility) or volatility <= np.finfo(float).eps:
        return 0.0
    return _safe(np.sqrt(periods) * float(excess.mean()) / volatility)


def sortino_ratio(returns: pd.Series, periods: int = 252, risk_free: float = 0.0) -> float:
    """Annualized Sortino using downside deviation over all observations."""
    if periods <= 0:
        raise ValueError("periods must be positive")
    r = _clean(returns)
    if len(r) < 2:
        return 0.0
    excess = r - risk_free / periods
    downside = np.minimum(excess.to_numpy(dtype=float), 0.0)
    downside_deviation = float(np.sqrt(np.mean(np.square(downside))))
    if downside_deviation <= np.finfo(float).eps:
        return 0.0
    return _safe(np.sqrt(periods) * float(excess.mean()) / downside_deviation)


def max_drawdown(equity: pd.Series) -> float:
    eq = _clean(equity)
    if len(eq) < 2:
        return 0.0
    if (eq <= 0).any():
        return 1.0
    drawdown = eq / eq.cummax() - 1.0
    value = float(np.clip(-drawdown.min(), 0.0, 1.0))
    return 0.0 if value == 0.0 else value


def cagr(equity: pd.Series, periods: int = 252) -> float:
    if periods <= 0:
        raise ValueError("periods must be positive")
    eq = _clean(equity)
    if len(eq) < 2 or eq.iloc[0] <= 0 or eq.iloc[-1] <= 0:
        return 0.0
    elapsed_years = (len(eq) - 1) / periods
    if elapsed_years <= 0:
        return 0.0
    return _safe(float((eq.iloc[-1] / eq.iloc[0]) ** (1.0 / elapsed_years) - 1.0))


def calmar_ratio(equity: pd.Series, periods: int = 252) -> float:
    growth = cagr(equity, periods)
    drawdown = max_drawdown(equity)
    if drawdown <= np.finfo(float).eps:
        return 0.0
    return _safe(growth / drawdown)


def profit_factor(returns: pd.Series) -> float:
    """Period-return profit factor; trade-level PF should use closed-trade PnL."""
    r = _clean(returns)
    gains = float(r[r > 0].sum())
    losses = float(abs(r[r < 0].sum()))
    if losses <= np.finfo(float).eps:
        return 0.0
    return _safe(gains / losses, cap=20.0)


def win_rate(returns: pd.Series) -> float:
    r = _clean(returns)
    return float((r > 0).mean()) if len(r) else 0.0


def cvar(returns: pd.Series, alpha: float = 0.05) -> float:
    """Historical expected shortfall (positive loss magnitude) at tail level alpha."""
    if not (0.0 < alpha < 1.0):
        raise ValueError("alpha must be strictly between 0 and 1")
    r = _clean(returns)
    if len(r) < 5:
        return 0.0
    cutoff = float(np.percentile(r.to_numpy(dtype=float), alpha * 100.0))
    tail = r[r <= cutoff]
    if tail.empty:
        return 0.0
    return float(max(0.0, -tail.mean()))


def ulcer_index(equity: pd.Series) -> float:
    eq = _clean(equity)
    if len(eq) < 2:
        return 0.0
    if (eq <= 0).any():
        return 100.0
    drawdown_pct = 100.0 * (eq / eq.cummax() - 1.0)
    return float(np.sqrt(np.mean(np.square(drawdown_pct))))


def expectancy(returns: pd.Series) -> float:
    """Average return per active bar."""
    r = _clean(returns)
    active = r[r != 0]
    if len(active) == 0:
        return 0.0
    return float(active.mean())


def full_metrics(
    equity: pd.Series,
    periods: int = 252,
    risk_free: float = 0.0,
    trades: pd.DataFrame | None = None,
) -> Dict[str, float]:
    eq = _clean(equity)
    returns = compute_returns(eq)
    total_return = float(eq.iloc[-1] / eq.iloc[0] - 1.0) if len(eq) > 1 and eq.iloc[0] > 0 else 0.0
    n_trades = float(len(trades)) if trades is not None and not trades.empty else 0.0

    return {
        "sharpe": sharpe_ratio(returns, periods, risk_free),
        "sortino": sortino_ratio(returns, periods, risk_free),
        "max_drawdown": max_drawdown(eq),
        "calmar": calmar_ratio(eq, periods),
        "cagr": cagr(eq, periods),
        "profit_factor": profit_factor(returns),
        "win_rate": win_rate(returns),
        "ulcer_index": ulcer_index(eq),
        "cvar_95": cvar(returns, alpha=0.05),
        "expectancy": expectancy(returns),
        "total_return": total_return,
        "n_periods": float(len(returns)),
        "trades": n_trades,
    }


def print_metrics(metrics: Dict[str, float]) -> None:
    print(f"Sharpe         {metrics.get('sharpe', 0):>8.2f}")
    print(f"Sortino        {metrics.get('sortino', 0):>8.2f}")
    print(f"CAGR           {metrics.get('cagr', 0):>8.1%}")
    print(f"Max Drawdown   {metrics.get('max_drawdown', 0):>8.1%}")
    print(f"Calmar         {metrics.get('calmar', 0):>8.2f}")
    print(f"Profit Factor  {metrics.get('profit_factor', 0):>8.2f}")
    print(f"Win Rate       {metrics.get('win_rate', 0):>8.1%}")
    print(f"Ulcer Index    {metrics.get('ulcer_index', 0):>8.2f}")
    print(f"Total Return   {metrics.get('total_return', 0):>8.1%}")
