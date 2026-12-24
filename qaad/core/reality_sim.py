"""
Realistic multi-asset market and execution stress-test simulator.

Simulates institutional-style execution frictions (volatility-scaled slippage,
square-root market impact, commissions, short borrow fees, cash yield, margin
financing, and execution delays) across a multi-asset, multi-regime universe.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable, Dict, List, Optional, Tuple
import numpy as np
import pandas as pd

from .metrics import full_metrics


ASSET_SPECS: List[Dict[str, object]] = [
    # (symbol, asset_class, ann_vol, exp_drift, regime_beta, inflation_beta, safe_haven)
    {"symbol": "EQ_US",     "cls": "equity",    "vol": 0.16, "drift": 0.085, "risk_beta":  1.00, "infl_beta": -0.25, "safe": False},
    {"symbol": "EQ_TECH",   "cls": "equity",    "vol": 0.22, "drift": 0.105, "risk_beta":  1.25, "infl_beta": -0.45, "safe": False},
    {"symbol": "EQ_INTL",   "cls": "equity",    "vol": 0.17, "drift": 0.070, "risk_beta":  0.95, "infl_beta": -0.15, "safe": False},
    {"symbol": "EQ_SMALL",  "cls": "equity",    "vol": 0.21, "drift": 0.080, "risk_beta":  1.15, "infl_beta": -0.20, "safe": False},
    {"symbol": "BOND_LONG", "cls": "rates",     "vol": 0.13, "drift": 0.038, "risk_beta": -0.45, "infl_beta": -0.80, "safe": True},
    {"symbol": "BOND_MID",  "cls": "rates",     "vol": 0.07, "drift": 0.032, "risk_beta": -0.25, "infl_beta": -0.45, "safe": True},
    {"symbol": "GOLD",      "cls": "commodity", "vol": 0.15, "drift": 0.055, "risk_beta": -0.10, "infl_beta":  0.55, "safe": True},
    {"symbol": "OIL",       "cls": "commodity", "vol": 0.30, "drift": 0.050, "risk_beta":  0.40, "infl_beta":  0.95, "safe": False},
    {"symbol": "COMMOD",    "cls": "commodity", "vol": 0.18, "drift": 0.045, "risk_beta":  0.30, "infl_beta":  0.75, "safe": False},
    {"symbol": "FX_EUR",    "cls": "fx",        "vol": 0.09, "drift": 0.015, "risk_beta":  0.20, "infl_beta":  0.15, "safe": False},
    {"symbol": "FX_JPY",    "cls": "fx",        "vol": 0.10, "drift": 0.012, "risk_beta": -0.35, "infl_beta": -0.15, "safe": True},
    {"symbol": "CRYPTO",    "cls": "crypto",    "vol": 0.55, "drift": 0.180, "risk_beta":  1.30, "infl_beta": -0.20, "safe": False},
]


# Macro regimes:
#   0 = Expansion   (risk-on, calm vol, negative equity-bond correlation)
#   1 = Inflation   (stagflation/rate-hike shock: stocks & bonds fall, commodities rally)
#   2 = Crisis      (risk-off crash, high vol, flight to bonds/gold/JPY)
#   3 = Chop        (low drift, moderate-low vol, range-bound rotation)
MACRO_NAMES = {0: "expansion", 1: "inflation", 2: "crisis", 3: "chop"}


def make_realistic_multi_asset_market(
    n_bars: int = 2520,
    seed: int = 42,
    regime_persistence: float = 0.985,
    scenario: str = "normal",
    include_crypto: bool = True,
) -> Dict[str, pd.DataFrame]:
    """
    Generate a correlated multi-asset OHLCV panel driven by macro regimes,
    persistent asset-specific macro trends, GARCH volatility clustering,
    and fat-tailed non-reverting jumps.

    Supported ``scenario`` values:
      - ``"normal"``      : balanced 4-regime cycle
      - ``"crash"``       : elevated crisis frequency and shock severity
      - ``"stagflation"`` : elevated inflation / stock+bond selloff frequency
      - ``"chop"``        : mostly sideways low-drift rotation
      - ``"gbm"``         : zero-regime pure correlated random-walk control
    """
    rng = np.random.default_rng(seed)
    specs = ASSET_SPECS if include_crypto else [s for s in ASSET_SPECS if s["cls"] != "crypto"]
    n_assets = len(specs)

    # 1. Macro Markov chain
    regimes = np.zeros(n_bars, dtype=int)
    if scenario == "gbm":
        regimes[:] = 3
    else:
        p = float(np.clip(regime_persistence, 0.90, 0.996))
        if scenario == "crash":
            weights = np.array([0.28, 0.17, 0.35, 0.20])
        elif scenario == "stagflation":
            weights = np.array([0.22, 0.45, 0.15, 0.18])
        elif scenario == "chop":
            weights = np.array([0.15, 0.10, 0.10, 0.65])
        else:
            weights = np.array([0.46, 0.18, 0.14, 0.22])

        trans = np.empty((4, 4), dtype=float)
        for i in range(4):
            off = weights.copy()
            off[i] = 0.0
            off = off / off.sum()
            trans[i] = (1.0 - p) * off
            trans[i, i] = p

        regimes[0] = 0
        for t in range(1, n_bars):
            regimes[t] = int(rng.choice(4, p=trans[regimes[t - 1]]))

    # 2. Macro factor returns (growth/risk factor + inflation factor)
    risk_factor = np.zeros(n_bars, dtype=float)
    infl_factor = np.zeros(n_bars, dtype=float)
    vol_mult = np.ones(n_bars, dtype=float)

    if scenario == "gbm":
        risk_factor = rng.normal(0.0, 0.006, n_bars)
        infl_factor = rng.normal(0.0, 0.004, n_bars)
    else:
        # (risk_mu, risk_sd, infl_mu, infl_sd, vol_target)
        macro_params = {
            0: ( 0.00042, 0.0060,  0.00005, 0.0035, 0.90),  # expansion
            1: (-0.00035, 0.0085,  0.00065, 0.0070, 1.30),  # inflation
            2: (-0.00095, 0.0145, -0.00020, 0.0055, 1.80),  # crisis
            3: ( 0.00004, 0.0055,  0.00002, 0.0035, 0.80),  # chop
        }
        v_state = 1.0
        for t in range(n_bars):
            rmu, rsd, imu, isd, vt = macro_params[regimes[t]]
            # GARCH-like volatility clustering around regime baseline
            if t > 0:
                prev_shock = abs(risk_factor[t - 1]) / max(macro_params[regimes[t - 1]][1], 1e-5)
                v_state = float(np.clip(0.90 * v_state + 0.10 * prev_shock, 0.65, 2.20))
            eff_v = 0.5 * v_state + 0.5 * vt
            vol_mult[t] = eff_v
            # Mild fat-tail jumps in crises
            jump_p = 0.018 if regimes[t] == 2 else 0.004
            jump = rng.normal(-0.012 if regimes[t] == 2 else 0.0, 0.022) if rng.random() < jump_p else 0.0
            risk_factor[t] = rmu + rsd * eff_v * rng.normal() + jump
            infl_factor[t] = imu + isd * eff_v * rng.normal()

    # 3. Asset returns with persistent idiosyncratic cycle drifts (mimics real
    #    sector/commodity/FX macro trends lasting ~6-12 months).
    idx = pd.date_range("2015-01-01", periods=n_bars, freq="B")
    panels: Dict[str, pd.DataFrame] = {}

    for spec in specs:
        sym = str(spec["symbol"])
        ann_vol = float(spec["vol"])
        daily_vol = ann_vol / np.sqrt(252.0)
        base_drift = 0.0 if scenario == "gbm" else float(spec["drift"]) / 252.0
        rb = float(spec["risk_beta"])
        ib = float(spec["infl_beta"])

        idio_drift = np.zeros(n_bars, dtype=float)
        if scenario != "gbm":
            # Realistic weak slow macro drift (~120-day half-life).
            # Stationary drift std ≈ 0.03 * daily_vol (per-asset trend Sharpe ~0.3-0.55).
            state = 0.0
            theta = 1.0 / 120.0
            drift_scale = 0.35 if scenario == "chop" else 1.0
            shock_sd = daily_vol * 0.0040 * drift_scale
            for t in range(n_bars):
                state = (1.0 - theta) * state + rng.normal(0.0, shock_sd)
                idio_drift[t] = float(np.clip(state, -daily_vol * 0.06, daily_vol * 0.06))

        # Idiosyncratic noise scaled by macro vol state
        idio_sd = daily_vol * 0.78
        idio_noise = rng.normal(0.0, 1.0, n_bars) * idio_sd * (0.65 + 0.35 * vol_mult)

        # Combine factor exposures + slow drift + idiosyncratic shock
        factor_part = (rb * risk_factor + ib * infl_factor) * (ann_vol / 0.16)
        raw_ret = base_drift + idio_drift + factor_part + idio_noise
        ret = np.clip(raw_ret, -0.35, 0.35)

        close = 100.0 * np.cumprod(1.0 + ret)
        open_ = np.roll(close, 1)
        open_[0] = 100.0
        intraday = np.maximum(np.abs(ret) * 0.6, daily_vol * 0.5) * rng.uniform(0.3, 1.1, n_bars)
        high = np.maximum(close, open_) * (1.0 + intraday)
        low = np.minimum(close, open_) * (1.0 - intraday)
        base_vol = 50_000.0 * (0.8 + 1.5 * (vol_mult - 0.8).clip(min=0.0))
        volume = base_vol * rng.lognormal(0.0, 0.35, n_bars)

        df = pd.DataFrame(
            {"open": open_, "high": high, "low": low, "close": close, "volume": volume, "regime": regimes},
            index=idx,
        )
        panels[sym] = df

    return panels


@dataclass
class RealityBacktestResult:
    equity: pd.Series
    returns: pd.Series
    gross_returns: pd.Series
    weights: pd.DataFrame
    costs: pd.Series
    metrics: Dict[str, float]
    avg_turnover_annual: float
    avg_gross_leverage: float
    total_cost_drag_annual: float
    meta: Dict[str, object] = field(default_factory=dict)

    def summary(self) -> str:
        m = self.metrics
        return "\n".join([
            "=== Realistic Multi-Asset Backtest ===",
            f"Sharpe          {m.get('sharpe', 0):>8.2f}",
            f"Sortino         {m.get('sortino', 0):>8.2f}",
            f"CAGR            {m.get('cagr', 0):>8.1%}",
            f"Max Drawdown    {m.get('max_drawdown', 0):>8.1%}",
            f"Calmar          {m.get('calmar', 0):>8.2f}",
            f"Profit Factor   {m.get('profit_factor', 0):>8.2f}",
            f"Ulcer Index     {m.get('ulcer_index', 0):>8.2f}",
            f"CVaR 95%        {m.get('cvar_95', 0):>8.2%}",
            f"Ann Turnover    {self.avg_turnover_annual:>7.1f}x",
            f"Avg Gross Lev   {self.avg_gross_leverage:>7.2f}x",
            f"Ann Cost Drag   {self.total_cost_drag_annual:>8.2%}",
        ])


def run_realistic_backtest(
    panels: Dict[str, pd.DataFrame],
    weights: pd.DataFrame,
    initial_capital: float = 100_000.0,
    commission_bps: float = 2.0,
    half_spread_bps: float = 1.5,
    impact_bps_per_unit: float = 4.0,
    stress_slippage_mult: float = 1.5,
    short_borrow_bps_annual: float = 50.0,
    cash_rate_annual: float = 0.03,
    margin_spread_bps_annual: float = 100.0,
    delay_bars: int = 1,
    periods_per_year: int = 252,
    cost_multiplier: float = 1.0,
) -> RealityBacktestResult:
    """
    Execute a multi-asset target-weight schedule under realistic frictions:
      - ``delay_bars`` execution latency (1 = next-bar, 2 = T+2 stress)
      - Commission + volatility-scaled bid-ask half-spread
      - Square-root market impact scaled by asset volatility
      - Short borrow fee on gross short notional
      - Cash yield on uninvested capital; margin borrow on gross leverage > 1
    """
    if delay_bars < 1:
        raise ValueError("delay_bars must be >= 1 to preserve causality")
    if initial_capital <= 0:
        raise ValueError("initial_capital must be positive")

    symbols = [s for s in weights.columns if s in panels]
    if not symbols:
        raise ValueError("No overlapping symbols between panels and weights")

    closes = pd.DataFrame({s: panels[s]["close"].astype(float) for s in symbols}).sort_index()
    closes = closes.reindex(weights.index).ffill()
    asset_rets = closes.pct_change().replace([np.inf, -np.inf], np.nan).fillna(0.0)

    # Volatility ratio for stress-widened spreads (strictly causal using lagged vol).
    ewma_v = asset_rets.ewm(span=20, adjust=False, min_periods=5).std().shift(1)
    med_v = ewma_v.rolling(120, min_periods=20).median().replace(0, np.nan)
    vol_ratio = (ewma_v / med_v).replace([np.inf, -np.inf], np.nan).fillna(1.0).clip(0.8, 4.0)
    asset_vol_norm = (ewma_v * np.sqrt(periods_per_year) / 0.16).fillna(1.0).clip(0.5, 4.0)

    # Strictly lagged realized positions
    w_target = weights[symbols].replace([np.inf, -np.inf], np.nan).fillna(0.0)
    pos = w_target.shift(delay_bars).fillna(0.0)
    delta_w = pos.diff().abs().fillna(pos.abs())

    # Gross portfolio return
    gross_ret = (pos * asset_rets).sum(axis=1)

    # Transaction costs
    comm_rate = (commission_bps * cost_multiplier) / 10_000.0
    spread_rate = (half_spread_bps * cost_multiplier) / 10_000.0 * (1.0 + stress_slippage_mult * (vol_ratio - 1.0).clip(lower=0.0))
    impact_rate = (impact_bps_per_unit * cost_multiplier) / 10_000.0 * np.sqrt(delta_w.clip(lower=0.0)) * asset_vol_norm

    trade_cost = (delta_w * (comm_rate + spread_rate + impact_rate)).sum(axis=1)

    # Financing & borrow costs
    gross_lev = pos.abs().sum(axis=1)
    short_lev = (-pos.clip(upper=0.0)).sum(axis=1)
    borrow_cost = short_lev * ((short_borrow_bps_annual * cost_multiplier) / 10_000.0 / periods_per_year)
    cash_interest = (1.0 - gross_lev).clip(lower=0.0) * (cash_rate_annual / periods_per_year)
    margin_cost = (gross_lev - 1.0).clip(lower=0.0) * ((cash_rate_annual + margin_spread_bps_annual / 10_000.0) / periods_per_year)

    total_cost = trade_cost + borrow_cost + margin_cost
    net_ret = gross_ret + cash_interest - total_cost

    growth = (1.0 + net_ret).clip(lower=1e-6)
    equity = initial_capital * growth.cumprod()
    equity.iloc[0] = initial_capital

    metrics = full_metrics(equity, periods=periods_per_year)
    years = max((len(equity) - 1) / periods_per_year, 1e-6)
    ann_turn = float(delta_w.sum().sum() / years)
    ann_drag = float(total_cost.sum() / years)

    return RealityBacktestResult(
        equity=equity,
        returns=net_ret,
        gross_returns=gross_ret,
        weights=pos,
        costs=total_cost,
        metrics=metrics,
        avg_turnover_annual=ann_turn,
        avg_gross_leverage=float(gross_lev.mean()),
        total_cost_drag_annual=ann_drag,
        meta={
            "delay_bars": delay_bars,
            "cost_multiplier": cost_multiplier,
            "cash_rate_annual": cash_rate_annual,
            "n_assets": len(symbols),
        },
    )


def multivariate_block_mc(
    returns: pd.Series,
    n_paths: int = 300,
    block_size: int = 42,
    seed: int = 42,
    periods_per_year: int = 252,
) -> Dict[str, float]:
    """
    Stationary-style circular block bootstrap directly on realized portfolio
    returns (preserves volatility clustering and multi-week serial structure).
    """
    rng = np.random.default_rng(seed)
    r = returns.replace([np.inf, -np.inf], np.nan).fillna(0.0).to_numpy(dtype=float)
    n = len(r)
    if n < 20:
        return {"sharpe_mean": 0.0, "sharpe_p5": 0.0, "sharpe_cvar_p5": 0.0, "maxdd_p95": 0.0, "prob_positive": 0.0}

    eff_b = max(1, min(block_size, n))
    n_blocks = int(np.ceil(n / eff_b))
    sharpes = np.empty(n_paths, dtype=float)
    maxdds = np.empty(n_paths, dtype=float)

    for i in range(n_paths):
        starts = rng.integers(0, n, size=n_blocks)
        chunks = [
            r[s : s + eff_b] if s + eff_b <= n else np.concatenate([r[s:], r[: eff_b - (n - s)]])
            for s in starts
        ]
        path = np.concatenate(chunks)[:n]
        sd = float(np.std(path, ddof=1))
        sharpes[i] = float(np.sqrt(periods_per_year) * np.mean(path) / sd) if sd > 1e-12 else 0.0
        eq = np.cumprod(1.0 + np.clip(path, -0.95, 10.0))
        peak = np.maximum.accumulate(eq)
        dd = 1.0 - eq / peak
        maxdds[i] = float(np.max(dd))

    p5 = float(np.percentile(sharpes, 5))
    tail = sharpes[sharpes <= p5]
    return {
        "sharpe_mean": float(np.mean(sharpes)),
        "sharpe_p5": p5,
        "sharpe_p50": float(np.percentile(sharpes, 50)),
        "sharpe_cvar_p5": float(np.mean(tail)) if len(tail) else p5,
        "maxdd_p95": float(np.percentile(maxdds, 95)),
        "prob_positive": float(np.mean(sharpes > 0.0)),
    }


def walk_forward_portfolio_metrics(
    returns: pd.Series,
    train_bars: int = 504,
    test_bars: int = 126,
    step_bars: int = 126,
    periods_per_year: int = 252,
) -> Dict[str, float]:
    """Compute guarded rolling IS/OOS Sharpe consistency on a causal return series."""
    r = returns.replace([np.inf, -np.inf], np.nan).fillna(0.0)
    n = len(r)
    is_shs, oos_shs = [], []
    start = 0
    while start + train_bars + test_bars <= n:
        r_is = r.iloc[start : start + train_bars]
        r_oos = r.iloc[start + train_bars : start + train_bars + test_bars]
        s_is = float(r_is.std(ddof=1))
        s_oos = float(r_oos.std(ddof=1))
        is_shs.append(float(np.sqrt(periods_per_year) * r_is.mean() / s_is) if s_is > 1e-12 else 0.0)
        oos_shs.append(float(np.sqrt(periods_per_year) * r_oos.mean() / s_oos) if s_oos > 1e-12 else 0.0)
        start += step_bars

    if not oos_shs:
        return {"avg_is_sharpe": 0.0, "avg_oos_sharpe": 0.0, "oos_is_ratio": 0.0, "positive_fold_frac": 0.0, "fold_sharpe_std": 0.0}

    avg_is = float(np.mean(is_shs))
    avg_oos = float(np.mean(oos_shs))
    if avg_is > 0.05:
        ratio = float(np.clip(avg_oos / avg_is, -1.0, 1.5))
    elif avg_oos > 0.15:
        ratio = float(np.clip(avg_oos / max(0.25, abs(avg_is)), 0.0, 1.0))
    else:
        ratio = 0.0

    return {
        "avg_is_sharpe": avg_is,
        "avg_oos_sharpe": avg_oos,
        "oos_is_ratio": ratio,
        "positive_fold_frac": float(np.mean(np.asarray(oos_shs) > 0.0)),
        "fold_sharpe_std": float(np.std(oos_shs, ddof=1)) if len(oos_shs) > 1 else 0.0,
    }
