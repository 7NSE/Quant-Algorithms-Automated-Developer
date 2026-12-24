"""
Broker adapter interface + CCXT paper/live scaffold.

Design
------
- Abstract BrokerBase so IBKR / CCXT / custom feeds share the same surface
- CcxtBroker: works with any CCXT exchange in sandbox / paper mode
- Re-uses the same position-sizing + cost model philosophy as PaperTrader

Install for live crypto:  pip install ccxt
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from datetime import datetime
from typing import Any, Dict, List, Optional
import pandas as pd


@dataclass
class Order:
    symbol: str
    side: str              # "buy" | "sell"
    qty: float
    order_type: str = "market"
    price: Optional[float] = None
    client_id: str = ""


@dataclass
class BrokerFill:
    time: datetime
    symbol: str
    side: str
    qty: float
    price: float
    fee: float
    order_id: str = ""


@dataclass
class Position:
    symbol: str
    qty: float
    avg_price: float
    unrealized_pnl: float = 0.0


class BrokerBase(ABC):
    @abstractmethod
    def fetch_ohlcv(self, symbol: str, timeframe: str = "1d", limit: int = 300) -> pd.DataFrame:
        ...

    @abstractmethod
    def get_balance(self) -> Dict[str, float]:
        ...

    @abstractmethod
    def get_position(self, symbol: str) -> Position:
        ...

    @abstractmethod
    def place_order(self, order: Order) -> BrokerFill:
        ...

    @abstractmethod
    def cancel_all(self, symbol: Optional[str] = None) -> None:
        ...


class CcxtBroker(BrokerBase):
    """
    Thin wrapper around a CCXT exchange.

    Example
    -------
    broker = CcxtBroker(exchange_id="binance", sandbox=True, api_key=..., secret=...)
    df = broker.fetch_ohlcv("BTC/USDT", timeframe="1h", limit=200)
    """

    def __init__(
        self,
        exchange_id: str = "binance",
        sandbox: bool = True,
        api_key: str = "",
        secret: str = "",
        password: str = "",
        default_type: str = "spot",
    ):
        try:
            import ccxt
        except ImportError as e:
            raise ImportError("ccxt is required for CcxtBroker.  pip install ccxt") from e

        exchange_class = getattr(ccxt, exchange_id)
        self.exchange = exchange_class({
            "apiKey": api_key,
            "secret": secret,
            "password": password,
            "enableRateLimit": True,
            "options": {"defaultType": default_type},
        })
        if sandbox and hasattr(self.exchange, "set_sandbox_mode"):
            self.exchange.set_sandbox_mode(True)
        self.sandbox = sandbox

    def fetch_ohlcv(self, symbol: str, timeframe: str = "1d", limit: int = 300) -> pd.DataFrame:
        raw = self.exchange.fetch_ohlcv(symbol, timeframe=timeframe, limit=limit)
        df = pd.DataFrame(raw, columns=["timestamp", "open", "high", "low", "close", "volume"])
        df["timestamp"] = pd.to_datetime(df["timestamp"], unit="ms")
        df = df.set_index("timestamp")
        return df

    def get_balance(self) -> Dict[str, float]:
        bal = self.exchange.fetch_balance()
        total = bal.get("total", {})
        return {k: float(v) for k, v in total.items() if v and float(v) > 0}

    def get_position(self, symbol: str) -> Position:
        base = symbol.split("/")[0]
        bal = self.exchange.fetch_balance()
        qty = float(bal.get("free", {}).get(base, 0) or 0)
        return Position(symbol=symbol, qty=qty, avg_price=0.0)

    def place_order(self, order: Order) -> BrokerFill:
        side = order.side
        if order.order_type == "market":
            result = self.exchange.create_order(
                order.symbol, "market", side, order.qty,
            )
        else:
            result = self.exchange.create_order(
                order.symbol, "limit", side, order.qty, order.price,
            )
        fill_price = float(result.get("average") or result.get("price") or 0)
        fee_cost = 0.0
        if result.get("fee"):
            fee_cost = float(result["fee"].get("cost") or 0)
        return BrokerFill(
            time=datetime.utcnow(),
            symbol=order.symbol,
            side=side,
            qty=float(result.get("filled") or order.qty),
            price=fill_price,
            fee=fee_cost,
            order_id=str(result.get("id", "")),
        )

    def cancel_all(self, symbol: Optional[str] = None) -> None:
        if symbol:
            self.exchange.cancel_all_orders(symbol)
        else:
            try:
                orders = self.exchange.fetch_open_orders()
                for o in orders:
                    self.exchange.cancel_order(o["id"], o["symbol"])
            except Exception:
                pass


class LiveTrader:
    """
    Strategy + Broker → live / paper execution loop (single shot or scheduled).

    Mirrors PaperTrader but talks to a BrokerBase instead of synthetic fills.
    """

    def __init__(
        self,
        strategy,
        broker: BrokerBase,
        symbol: str,
        quote_currency: str = "USDT",
        target_vol_notional: Optional[float] = None,
        max_position_pct: float = 0.95,
    ):
        self.strategy = strategy
        self.broker = broker
        self.symbol = symbol
        self.quote_currency = quote_currency
        self.target_vol_notional = target_vol_notional
        self.max_position_pct = max_position_pct
        self.fills: List[BrokerFill] = []

    def run_once(self, timeframe: str = "1d", lookback: int = 300) -> Dict[str, Any]:
        data = self.broker.fetch_ohlcv(self.symbol, timeframe=timeframe, limit=lookback)
        if data.empty:
            raise RuntimeError(f"No OHLCV for {self.symbol}")

        signal = self.strategy.generate_signals(data)
        weight = float(signal.iloc[-1]) if len(signal) else 0.0

        bal = self.broker.get_balance()
        quote_free = float(bal.get(self.quote_currency, 0) or 0)
        price = float(data["close"].iloc[-1])
        pos = self.broker.get_position(self.symbol)

        equity = quote_free + pos.qty * price
        target_notional = weight * equity * self.max_position_pct
        target_qty = target_notional / price if price > 0 else 0.0
        delta = target_qty - pos.qty

        result = {"weight": weight, "target_qty": target_qty, "delta": delta, "equity": equity}

        if abs(delta) * price < 10:
            result["action"] = "hold"
            return result

        side = "buy" if delta > 0 else "sell"
        order = Order(symbol=self.symbol, side=side, qty=abs(delta), order_type="market")
        fill = self.broker.place_order(order)
        self.fills.append(fill)
        result["action"] = side
        result["fill"] = fill
        return result
