"""Vectorized, next-bar backtester with explicit validation and trading costs."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, Any
import numpy as np
import pandas as pd

from .metrics import full_metrics


@dataclass
class BacktestResult:
    equity: pd.Series
    returns: pd.Series
    positions: pd.Series
    metrics: Dict[str, float]
    trades: pd.DataFrame = field(default_factory=pd.DataFrame)
    meta: Dict[str, Any] = field(default_factory=dict)

    def summary(self) -> str:
        m = self.metrics
        lines = [
            "=== Backtest Summary ===",
            f"Sharpe         {m.get('sharpe', 0):>8.2f}",
            f"Sortino        {m.get('sortino', 0):>8.2f}",
            f"CAGR           {m.get('cagr', 0):>8.1%}",
            f"Max Drawdown   {m.get('max_drawdown', 0):>8.1%}",
            f"Calmar         {m.get('calmar', 0):>8.2f}",
            f"Profit Factor  {m.get('profit_factor', 0):>8.2f}",
            f"Win Rate       {m.get('win_rate', 0):>8.1%}",
            f"Expectancy     {m.get('expectancy', 0):>8.4f}",
            f"Total Return   {m.get('total_return', 0):>8.1%}",
        ]
        n_trades = int(m.get("trades", 0) or (0 if self.trades.empty else len(self.trades)))
        if n_trades > 0:
            lines.append(f"Trades         {n_trades:>8d}")
        return "\n".join(lines)


def run_backtest(
    data: pd.DataFrame,
    signal: pd.Series,
    initial_capital: float = 100_000.0,
    fee_bps: float = 5.0,
    slippage_bps: float = 2.0,
    periods_per_year: int = 252,
    price_col: str = "close",
) -> BacktestResult:
    """Backtest target weights using next-bar returns and turnover-based costs."""
    if price_col not in data.columns:
        raise ValueError(f"Column '{price_col}' not found in data")
    if data.empty:
        raise ValueError("data must contain at least one row")
    if not data.index.is_monotonic_increasing or not data.index.is_unique:
        raise ValueError("data index must be unique and monotonically increasing")
    if not np.isfinite(initial_capital) or initial_capital <= 0:
        raise ValueError("initial_capital must be finite and positive")
    if fee_bps < 0 or slippage_bps < 0:
        raise ValueError("fee_bps and slippage_bps must be non-negative")
    if periods_per_year <= 0:
        raise ValueError("periods_per_year must be positive")

    price = pd.to_numeric(data[price_col], errors="coerce").astype(float)
    if not np.isfinite(price.to_numpy()).all() or (price <= 0).any():
        raise ValueError("price series must contain only finite, strictly positive values")

    sig = pd.to_numeric(signal.reindex(price.index), errors="coerce").fillna(0.0).astype(float)
    if not np.isfinite(sig.to_numpy()).all():
        raise ValueError("signal contains non-finite target weights")

    # A signal observed at t can first affect the return from t to t+1.
    position = sig.shift(1).fillna(0.0)
    asset_returns = price.pct_change().fillna(0.0)
    turnover = position.diff().abs().fillna(position.abs())
    cost_rate = (fee_bps + slippage_bps) / 10_000.0
    transaction_cost = turnover * cost_rate

    gross_returns = position * asset_returns
    net_returns = gross_returns - transaction_cost
    period_growth = 1.0 + net_returns
    if (period_growth <= 0).any():
        raise ValueError(
            "A period return is <= -100%; equity would be non-positive. "
            "Review leverage, signal weights, or transaction-cost assumptions."
        )

    equity = initial_capital * period_growth.cumprod()
    equity.iloc[0] = initial_capital
    trades = _extract_trades(position, price)
    metrics = full_metrics(equity, periods=periods_per_year, trades=trades)

    return BacktestResult(
        equity=equity,
        returns=net_returns,
        positions=position,
        metrics=metrics,
        trades=trades,
        meta={
            "initial_capital": initial_capital,
            "fee_bps": fee_bps,
            "slippage_bps": slippage_bps,
            "periods_per_year": periods_per_year,
            "execution": "next_bar",
            "cost_model": "turnover_x_(fee_bps+slippage_bps)",
        },
    )


def _extract_trades(position: pd.Series, price: pd.Series) -> pd.DataFrame:
    """Create directional trade records; final open trades remain unrealized."""
    records = []
    in_trade = False
    entry_time = None
    entry_price = None
    direction = 0
    min_size = 0.05

    for timestamp, pos in position.items():
        size = abs(float(pos))
        if not in_trade:
            if size >= min_size:
                in_trade = True
                entry_time = timestamp
                entry_price = float(price.loc[timestamp])
                direction = 1 if pos > 0 else -1
            continue

        flipped = np.sign(pos) != direction and size >= min_size
        closed = size < min_size
        if flipped or closed:
            exit_price = float(price.loc[timestamp])
            pnl = (exit_price / entry_price - 1.0) * direction
            records.append({
                "entry_time": entry_time,
                "exit_time": timestamp,
                "direction": "long" if direction > 0 else "short",
                "entry_price": entry_price,
                "exit_price": exit_price,
                "pnl_pct": pnl,
            })
            if flipped:
                entry_time, entry_price = timestamp, exit_price
                direction = 1 if pos > 0 else -1
            else:
                in_trade = False

    return pd.DataFrame(records)
