"""
Paper-trading adapter (v0.1 scaffold).

Design
------
- Takes any Strategy that implements generate_signals(data) → Series
- Polls a data feed (yfinance by default) on a schedule
- Computes target position, applies the same cost model as the backtester
- Logs fills and equity to a simple CSV / in-memory ledger
- No real broker connection yet — pure paper

Usage
-----
from qaad.live.paper import PaperTrader
from qaad.strategies import AdaptiveRegimeEnsemble

trader = PaperTrader(
    strategy=AdaptiveRegimeEnsemble(target_vol=0.10),
    symbol="SPY",
    initial_capital=100_000,
    fee_bps=4,
    slippage_bps=2,
)
trader.run_once()          # single bar update
# trader.run_loop(interval_seconds=60*15)   # future
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Optional, List, Dict, Any
import pandas as pd
import numpy as np

from qaad.strategies.base import Strategy
from qaad.utils.data import try_yfinance


@dataclass
class Fill:
    time: datetime
    symbol: str
    side: str
    qty: float
    price: float
    fee: float
    reason: str = ""


@dataclass
class PaperState:
    cash: float
    position: float = 0.0
    equity: float = 0.0
    last_price: float = 0.0
    fills: List[Fill] = field(default_factory=list)
    equity_curve: List[Dict[str, Any]] = field(default_factory=list)


class PaperTrader:
    def __init__(
        self,
        strategy: Strategy,
        symbol: str = "SPY",
        initial_capital: float = 100_000.0,
        fee_bps: float = 5.0,
        slippage_bps: float = 2.0,
        lookback_bars: int = 300,
        log_path: Optional[str | Path] = None,
    ):
        self.strategy = strategy
        self.symbol = symbol
        self.fee_bps = fee_bps
        self.slippage_bps = slippage_bps
        self.lookback_bars = lookback_bars
        self.log_path = Path(log_path) if log_path else None
        self.state = PaperState(cash=initial_capital, equity=initial_capital)

    def _fetch_data(self) -> pd.DataFrame:
        df = try_yfinance(self.symbol, period="2y", interval="1d")
        if len(df) > self.lookback_bars:
            df = df.iloc[-self.lookback_bars :]
        return df

    def _target_position(self, data: pd.DataFrame) -> float:
        signal = self.strategy.generate_signals(data)
        weight = float(signal.iloc[-1]) if len(signal) else 0.0
        price = float(data["close"].iloc[-1])
        if price <= 0:
            return 0.0
        target_notional = weight * self.state.equity
        return target_notional / price

    def _execute(self, target_shares: float, price: float, time: datetime) -> None:
        delta = target_shares - self.state.position
        if abs(delta) < 1e-8:
            return

        side = "buy" if delta > 0 else "sell"
        qty = abs(delta)
        slip = price * (self.slippage_bps / 10_000.0)
        fill_price = price + slip if side == "buy" else price - slip
        fee = fill_price * qty * (self.fee_bps / 10_000.0)

        notional = fill_price * qty
        if side == "buy":
            self.state.cash -= notional + fee
            self.state.position += qty
        else:
            self.state.cash += notional - fee
            self.state.position -= qty

        self.state.fills.append(Fill(
            time=time, symbol=self.symbol, side=side,
            qty=qty, price=fill_price, fee=fee,
        ))
        self.state.last_price = fill_price

    def run_once(self) -> PaperState:
        data = self._fetch_data()
        if data.empty:
            raise RuntimeError(f"No data returned for {self.symbol}")

        price = float(data["close"].iloc[-1])
        time = data.index[-1].to_pydatetime() if hasattr(data.index[-1], "to_pydatetime") else datetime.utcnow()

        target = self._target_position(data)
        self._execute(target, price, time)

        self.state.last_price = price
        self.state.equity = self.state.cash + self.state.position * price
        self.state.equity_curve.append({
            "time": time, "equity": self.state.equity,
            "position": self.state.position, "price": price,
        })

        if self.log_path:
            self._flush_log()
        return self.state

    def _flush_log(self) -> None:
        if not self.state.equity_curve:
            return
        pd.DataFrame(self.state.equity_curve).to_csv(self.log_path, index=False)

    def summary(self) -> str:
        s = self.state
        lines = [
            "=== Paper Trader ===",
            f"Symbol          {self.symbol}",
            f"Equity          {s.equity:,.2f}",
            f"Cash            {s.cash:,.2f}",
            f"Position        {s.position:.4f}",
            f"Last price      {s.last_price:.2f}",
            f"Fills           {len(s.fills)}",
        ]
        if s.equity_curve:
            start = s.equity_curve[0]["equity"]
            ret = s.equity / start - 1.0 if start else 0.0
            lines.append(f"Return          {ret:.2%}")
        return "\n".join(lines)
