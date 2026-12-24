"""
Comprehensive 120+ statistical diagnostics engine for quantitative strategies.

Pure NumPy / Pandas / stdlib implementation covering eight categories:
  1. Return & Growth
  2. Volatility & Dispersion
  3. Risk-Adjusted Ratios (including Lo autocorrelation-adjusted Sharpe)
  4. Tail Risk & VaR / CVaR
  5. Drawdown & Underwater Profile
  6. Win/Loss, Streaks & Expectancy
  7. Statistical Hypothesis Tests (t-stat, PSR, DSR, MinTRL, Jarque-Bera, Ljung-Box)
  8. Stability, Rolling Windows, Calendar & Benchmark Attribution
"""

from __future__ import annotations

import math
from typing import Dict, Optional, Sequence
import numpy as np
import pandas as pd


def _norm_cdf(x: float) -> float:
    return 0.5 * math.erfc(-x / math.sqrt(2.0))


def _norm_ppf_approx(p: float) -> float:
    """Acklam rational approximation to standard normal inverse CDF."""
    p = float(np.clip(p, 1e-12, 1.0 - 1e-12))
    a = (-39.69683028665376, 220.9460984245205, -275.9285104469687,
         138.3577518672690, -30.66479806614716, 2.506628277459239)
    b = (-54.47609879822406, 161.5858368580409, -155.6989798598866,
         66.80131188771972, -13.28068155288572)
    c = (-0.007784894002430293, -0.3223964580411365, -2.400758277161838,
         -2.549732539343734, 4.374664141464968, 2.938163982698783)
    d = (0.007784695709041462, 0.3224671290700398, 2.445134137142996,
         3.754408661907416)
    plow, phigh = 0.02425, 1.0 - 0.02425
    if p < plow:
        q = math.sqrt(-2.0 * math.log(p))
        return (((((c[0]*q + c[1])*q + c[2])*q + c[3])*q + c[4])*q + c[5]) / ((((d[0]*q + d[1])*q + d[2])*q + d[3])*q + 1.0)
    if p <= phigh:
        q = p - 0.5
        r = q * q
        return (((((a[0]*r + a[1])*r + a[2])*r + a[3])*r + a[4])*r + a[5]) * q / (((((b[0]*r + b[1])*r + b[2])*r + b[3])*r + b[4])*r + 1.0)
    q = math.sqrt(-2.0 * math.log(1.0 - p))
    return -(((((c[0]*q + c[1])*q + c[2])*q + c[3])*q + c[4])*q + c[5]) / ((((d[0]*q + d[1])*q + d[2])*q + d[3])*q + 1.0)


def _chi2_sf(x: float, df: int) -> float:
    """Survival function P(Chi2_df >= x) using regularized upper incomplete gamma (exact for even df, Wilson-Hilferty for odd)."""
    if x <= 0.0:
        return 1.0
    if df <= 0:
        return 0.0
    if df == 2:
        return float(math.exp(-x / 2.0))
    if df % 2 == 0:
        k = df // 2
        half = x / 2.0
        term = 1.0
        total = 1.0
        for i in range(1, k):
            term *= half / i
            total += term
        return float(np.clip(math.exp(-half) * total, 0.0, 1.0))
    # Wilson-Hilferty cube-root normal approximation
    z = ((x / df) ** (1.0 / 3.0) - (1.0 - 2.0 / (9.0 * df))) / math.sqrt(2.0 / (9.0 * df))
    return float(np.clip(1.0 - _norm_cdf(z), 0.0, 1.0))


def _safe(value: float, cap: float = 100.0) -> float:
    if value is None or not np.isfinite(value):
        return 0.0
    return float(np.clip(value, -cap, cap))


def _max_streak(mask: np.ndarray) -> int:
    best = cur = 0
    for flag in mask:
        if flag:
            cur += 1
            if cur > best:
                best = cur
        else:
            cur = 0
    return int(best)


def _autocorr(arr: np.ndarray, lag: int) -> float:
    if len(arr) <= lag + 2:
        return 0.0
    x = arr[:-lag]
    y = arr[lag:]
    sx = float(np.std(x))
    sy = float(np.std(y))
    if sx <= 1e-12 or sy <= 1e-12:
        return 0.0
    return _safe(float(np.corrcoef(x, y)[0, 1]), cap=1.0)


def _rolling_sharpe(arr: np.ndarray, window: int, ppy: int) -> np.ndarray:
    if len(arr) < window:
        return np.array([], dtype=float)
    s = pd.Series(arr)
    mu = s.rolling(window).mean()
    sd = s.rolling(window).std(ddof=1).replace(0, np.nan)
    vals = (math.sqrt(ppy) * mu / sd).dropna().to_numpy(dtype=float)
    return vals[np.isfinite(vals)]


def _period_sum_stats(arr: np.ndarray, k: int) -> tuple[float, float]:
    if len(arr) < k:
        return 0.0, 0.0
    eq = np.cumprod(1.0 + np.clip(arr, -0.95, 10.0))
    eq_ext = np.concatenate([[1.0], eq])
    rk = eq_ext[k:] / np.maximum(eq_ext[:-k], 1e-12) - 1.0
    return _safe(float(np.max(rk)), cap=50.0), _safe(float(np.min(rk)), cap=1.0)


def _dd_durations(underwater: np.ndarray) -> list[int]:
    durations = []
    cur = 0
    for u in underwater:
        if u:
            cur += 1
        elif cur > 0:
            durations.append(cur)
            cur = 0
    if cur > 0:
        durations.append(cur)
    return durations


def _calendar_positive_pct(returns: pd.Series, freq: str) -> float:
    if not isinstance(returns.index, pd.DatetimeIndex) or len(returns) < 20:
        return 0.0
    try:
        comp = (1.0 + returns.clip(lower=-0.95)).resample(freq).prod() - 1.0
        comp = comp.dropna()
        return float((comp > 0.0).mean()) if len(comp) else 0.0
    except Exception:
        return 0.0


def compute_100plus_stats(
    returns: pd.Series,
    equity: Optional[pd.Series] = None,
    weights: Optional[pd.DataFrame] = None,
    benchmark_returns: Optional[pd.Series] = None,
    costs: Optional[pd.Series] = None,
    periods_per_year: int = 252,
    risk_free: float = 0.0,
    n_trials: int = 10,
) -> Dict[str, float]:
    """
    Compute 120+ distinct quantitative statistics across 8 categories.
    Every returned value is guaranteed to be a finite Python float.
    """
    r_ser = pd.to_numeric(returns, errors="coerce").replace([np.inf, -np.inf], np.nan).dropna()
    n = len(r_ser)
    r = r_ser.to_numpy(dtype=float)
    rf_daily = risk_free / float(periods_per_year)
    excess = r - rf_daily
    ppy = float(periods_per_year)
    sqrt_ppy = math.sqrt(ppy)

    if equity is not None:
        eq_ser = pd.to_numeric(equity, errors="coerce").replace([np.inf, -np.inf], np.nan).dropna()
        eq = eq_ser.to_numpy(dtype=float)
        if len(eq) == 0 or eq[0] <= 0:
            eq = np.cumprod(1.0 + np.clip(r, -0.95, 10.0))
    else:
        eq = np.concatenate([[1.0], np.cumprod(1.0 + np.clip(r, -0.95, 10.0))])

    stats: Dict[str, float] = {}

    # ── 1. Return & Growth (16) ──────────────────────────────────────────────
    total_ret = float(eq[-1] / eq[0] - 1.0) if len(eq) > 1 and eq[0] > 0 else 0.0
    log_rets = np.log(np.clip(1.0 + r, 1e-12, None))
    years = max(n / ppy, 1e-9)
    cagr_val = float((eq[-1] / eq[0]) ** (1.0 / max((len(eq) - 1) / ppy, 1e-9)) - 1.0) if len(eq) > 1 and eq[0] > 0 and eq[-1] > 0 else 0.0
    b5, w5 = _period_sum_stats(r, 5)
    b21, w21 = _period_sum_stats(r, 21)
    b63, w63 = _period_sum_stats(r, 63)

    stats["n_observations"] = float(n)
    stats["total_return"] = _safe(total_ret, cap=1000.0)
    stats["cumulative_log_return"] = _safe(float(np.sum(log_rets)), cap=100.0)
    stats["cagr"] = _safe(cagr_val, cap=50.0)
    stats["mean_daily_return"] = _safe(float(np.mean(r)) if n else 0.0, cap=5.0)
    stats["median_daily_return"] = _safe(float(np.median(r)) if n else 0.0, cap=5.0)
    stats["geom_mean_daily_return"] = _safe(float(math.expm1(np.mean(log_rets))) if n else 0.0, cap=5.0)
    stats["ann_arith_return"] = _safe(float(np.mean(r) * ppy) if n else 0.0, cap=50.0)
    stats["ann_excess_return"] = _safe(float(np.mean(excess) * ppy) if n else 0.0, cap=50.0)
    stats["best_day"] = _safe(float(np.max(r)) if n else 0.0, cap=10.0)
    stats["worst_day"] = _safe(float(np.min(r)) if n else 0.0, cap=1.0)
    stats["best_5d"] = b5
    stats["worst_5d"] = w5
    stats["best_21d"] = b21
    stats["worst_21d"] = w21
    stats["best_63d"] = b63
    stats["worst_63d"] = w63

    # ── 2. Volatility & Dispersion (13) ──────────────────────────────────────
    sd_daily = float(np.std(r, ddof=1)) if n > 1 else 0.0
    sd_excess = float(np.std(excess, ddof=1)) if n > 1 else 0.0
    up_r = r[r > 0.0]
    dn_r = r[r < 0.0]
    down_arr = np.minimum(excess, 0.0)
    semi_dev = float(np.sqrt(np.mean(down_arr ** 2))) if n else 0.0
    up_arr = np.maximum(excess, 0.0)
    up_dev = float(np.sqrt(np.mean(up_arr ** 2))) if n else 0.0
    med = float(np.median(r)) if n else 0.0
    mad = float(np.median(np.abs(r - med))) if n else 0.0
    q25, q75 = (float(np.percentile(r, 25)), float(np.percentile(r, 75))) if n else (0.0, 0.0)
    centered = r - (np.mean(r) if n else 0.0)
    m2 = float(np.mean(centered ** 2)) if n else 0.0
    skew = float(np.mean(centered ** 3) / (m2 ** 1.5)) if m2 > 1e-24 else 0.0
    ex_kurt = float(np.mean(centered ** 4) / (m2 ** 2) - 3.0) if m2 > 1e-24 else 0.0
    roll_vol_20 = (pd.Series(r).rolling(20).std(ddof=1) * sqrt_ppy).dropna().to_numpy(dtype=float)

    stats["daily_vol"] = _safe(sd_daily, cap=5.0)
    stats["ann_vol"] = _safe(sd_daily * sqrt_ppy, cap=20.0)
    stats["upside_vol_ann"] = _safe(up_dev * sqrt_ppy, cap=20.0)
    stats["downside_vol_ann"] = _safe(semi_dev * sqrt_ppy, cap=20.0)
    stats["semi_dev_daily"] = _safe(semi_dev, cap=5.0)
    stats["mad_daily"] = _safe(mad, cap=5.0)
    stats["iqr_daily"] = _safe(q75 - q25, cap=5.0)
    stats["range_daily"] = _safe(float(np.max(r) - np.min(r)) if n else 0.0, cap=20.0)
    stats["skewness"] = _safe(skew, cap=50.0)
    stats["excess_kurtosis"] = _safe(ex_kurt, cap=200.0)
    stats["vol_of_vol_ann"] = _safe(float(np.std(roll_vol_20, ddof=1)) if len(roll_vol_20) > 1 else 0.0, cap=20.0)
    stats["realized_vol_p10"] = _safe(float(np.percentile(roll_vol_20, 10)) if len(roll_vol_20) else 0.0, cap=20.0)
    stats["realized_vol_p90"] = _safe(float(np.percentile(roll_vol_20, 90)) if len(roll_vol_20) else 0.0, cap=20.0)

    # ── 3. Drawdown & Underwater (13) ────────────────────────────────────────
    peak = np.maximum.accumulate(eq)
    dd_series = np.clip(1.0 - eq / np.maximum(peak, 1e-12), 0.0, 1.0)
    max_dd = float(np.max(dd_series)) if len(dd_series) else 0.0
    avg_dd = float(np.mean(dd_series)) if len(dd_series) else 0.0
    med_dd = float(np.median(dd_series)) if len(dd_series) else 0.0
    ulcer = float(np.sqrt(np.mean((dd_series * 100.0) ** 2))) if len(dd_series) else 0.0
    cdar_95 = float(np.mean(dd_series[dd_series >= np.percentile(dd_series, 95)])) if len(dd_series) >= 5 else max_dd
    underwater = dd_series > 1e-9
    durs = _dd_durations(underwater)
    max_dur = max(durs) if durs else 0
    avg_dur = float(np.mean(durs)) if durs else 0.0
    med_dur = float(np.median(durs)) if durs else 0.0
    trough_idx = int(np.argmax(dd_series)) if len(dd_series) else 0
    peak_before = int(np.argmax(eq[: trough_idx + 1])) if trough_idx > 0 else 0
    after_trough = np.where(eq[trough_idx:] >= eq[peak_before])[0]
    recov_bars = int(after_trough[0]) if len(after_trough) > 0 else int(len(eq) - 1 - trough_idx)

    stats["max_drawdown"] = _safe(max_dd, cap=1.0)
    stats["avg_drawdown"] = _safe(avg_dd, cap=1.0)
    stats["median_drawdown"] = _safe(med_dd, cap=1.0)
    stats["ulcer_index"] = _safe(ulcer, cap=100.0)
    stats["cdar_95"] = _safe(cdar_95, cap=1.0)
    stats["pain_index"] = _safe(avg_dd, cap=1.0)
    stats["max_dd_duration_bars"] = float(max_dur)
    stats["avg_dd_duration_bars"] = _safe(avg_dur, cap=100000.0)
    stats["median_dd_duration_bars"] = _safe(med_dur, cap=100000.0)
    stats["time_under_water_pct"] = _safe(float(np.mean(underwater)) if len(underwater) else 0.0, cap=1.0)
    stats["pct_at_new_high"] = _safe(float(np.mean(~underwater)) if len(underwater) else 0.0, cap=1.0)
    stats["recovery_factor"] = _safe(total_ret / max_dd if max_dd > 1e-9 else 0.0, cap=100.0)
    stats["max_dd_recovery_bars"] = float(recov_bars)

    # ── 4. Risk-Adjusted Ratios (15) ─────────────────────────────────────────
    sharpe = float(sqrt_ppy * np.mean(excess) / sd_excess) if sd_excess > 1e-12 else 0.0
    sortino = float(sqrt_ppy * np.mean(excess) / semi_dev) if semi_dev > 1e-12 else 0.0
    calmar = float(cagr_val / max_dd) if max_dd > 1e-9 else 0.0
    sterling = float(cagr_val / max(avg_dd, 1e-6)) if avg_dd > 1e-9 else 0.0
    burke = float((cagr_val - risk_free) / max(math.sqrt(float(np.mean(dd_series ** 2))), 1e-6)) if len(dd_series) else 0.0
    martin = float((cagr_val - risk_free) / max(ulcer / 100.0, 1e-6)) if ulcer > 1e-9 else 0.0
    pain_ratio = float((cagr_val - risk_free) / max(avg_dd, 1e-6)) if avg_dd > 1e-9 else 0.0
    gain_sum = float(np.sum(r[r > 0.0]))
    loss_sum = float(np.abs(np.sum(r[r < 0.0])))
    omega_0 = float(gain_sum / loss_sum) if loss_sum > 1e-12 else 0.0
    egain = float(np.sum(excess[excess > 0.0]))
    eloss = float(np.abs(np.sum(excess[excess < 0.0])))
    omega_rf = float(egain / eloss) if eloss > 1e-12 else 0.0
    gtp = float(np.sum(r) / loss_sum) if loss_sum > 1e-12 else 0.0
    lpm3 = float(np.mean(np.abs(np.minimum(excess, 0.0)) ** 3) ** (1.0 / 3.0)) if n else 0.0
    kappa3 = float(sqrt_ppy * np.mean(excess) / lpm3) if lpm3 > 1e-12 else 0.0
    serenity = float((cagr_val - risk_free) / max(max_dd + ulcer / 100.0, 1e-6)) if (max_dd + ulcer) > 1e-9 else 0.0

    # Lo (2002) autocorrelation-adjusted Sharpe ratio (6 lags)
    acs = [_autocorr(r, k) for k in range(1, 7)]
    lo_denom = 1.0 + 2.0 * sum((1.0 - k / 7.0) * acs[k - 1] for k in range(1, 7))
    sharpe_lo = sharpe / math.sqrt(max(lo_denom, 0.25))

    stats["sharpe"] = _safe(sharpe, cap=50.0)
    stats["sharpe_lo_adjusted"] = _safe(sharpe_lo, cap=50.0)
    stats["sortino"] = _safe(sortino, cap=50.0)
    stats["calmar"] = _safe(calmar, cap=50.0)
    stats["sterling"] = _safe(sterling, cap=50.0)
    stats["burke"] = _safe(burke, cap=50.0)
    stats["martin_ratio"] = _safe(martin, cap=50.0)
    stats["pain_ratio"] = _safe(pain_ratio, cap=50.0)
    stats["omega_0"] = _safe(omega_0, cap=50.0)
    stats["omega_rf"] = _safe(omega_rf, cap=50.0)
    stats["gain_to_pain"] = _safe(gtp, cap=50.0)
    stats["kappa_3"] = _safe(kappa3, cap=50.0)
    stats["serenity_ratio"] = _safe(serenity, cap=50.0)
    stats["mar_ratio"] = _safe(calmar, cap=50.0)
    stats["sharpe_over_vol_penalty"] = _safe(sharpe - 0.5 * max_dd * 10.0, cap=50.0)

    # ── 5. Tail Risk & VaR / CVaR (15) ───────────────────────────────────────
    for lvl, lbl in [(10, "90"), (5, "95"), (1, "99")]:
        if n >= 5:
            q = float(np.percentile(r, lvl))
            tail = r[r <= q]
            cv = float(-np.mean(tail)) if len(tail) else 0.0
            stats[f"var_{lbl}"] = _safe(max(0.0, -q), cap=1.0)
            stats[f"cvar_{lbl}"] = _safe(max(0.0, cv), cap=1.0)
        else:
            stats[f"var_{lbl}"] = 0.0
            stats[f"cvar_{lbl}"] = 0.0

    p95, p05 = (float(np.percentile(r, 95)), float(np.percentile(r, 5))) if n >= 5 else (0.0, 0.0)
    p99, p01 = (float(np.percentile(r, 99)), float(np.percentile(r, 1))) if n >= 5 else (0.0, 0.0)
    tr95 = abs(p95 / p05) if abs(p05) > 1e-12 else 0.0
    tr99 = abs(p99 / p01) if abs(p01) > 1e-12 else 0.0
    stats["tail_ratio_95"] = _safe(tr95, cap=20.0)
    stats["tail_ratio_99"] = _safe(tr99, cap=20.0)
    stats["common_sense_ratio"] = _safe(tr95 * omega_0, cap=50.0)
    stats["pct_days_lt_neg1pct"] = _safe(float(np.mean(r < -0.01)) if n else 0.0, cap=1.0)
    stats["pct_days_lt_neg2pct"] = _safe(float(np.mean(r < -0.02)) if n else 0.0, cap=1.0)
    stats["pct_days_lt_neg3pct"] = _safe(float(np.mean(r < -0.03)) if n else 0.0, cap=1.0)
    stats["pct_days_gt_pos1pct"] = _safe(float(np.mean(r > 0.01)) if n else 0.0, cap=1.0)
    stats["pct_days_gt_pos2pct"] = _safe(float(np.mean(r > 0.02)) if n else 0.0, cap=1.0)
    stats["tail_asymmetry_95"] = _safe(p95 + p05, cap=1.0)

    # ── 6. Win/Loss, Streaks & Expectancy (16) ───────────────────────────────
    active = r[np.abs(r) > 1e-12]
    n_act = len(active)
    wr_all = float(np.mean(r > 0.0)) if n else 0.0
    wr_act = float(np.mean(active > 0.0)) if n_act else 0.0
    lr_act = float(np.mean(active < 0.0)) if n_act else 0.0
    flat_rt = float(np.mean(np.abs(r) <= 1e-12)) if n else 0.0
    avg_win = float(np.mean(up_r)) if len(up_r) else 0.0
    avg_loss = float(abs(np.mean(dn_r))) if len(dn_r) else 0.0
    payoff = float(avg_win / avg_loss) if avg_loss > 1e-12 else 0.0
    kelly_f = max(0.0, wr_act - (1.0 - wr_act) / payoff) if payoff > 1e-12 else 0.0

    stats["win_rate_all"] = _safe(wr_all, cap=1.0)
    stats["win_rate_active"] = _safe(wr_act, cap=1.0)
    stats["loss_rate_active"] = _safe(lr_act, cap=1.0)
    stats["flat_day_rate"] = _safe(flat_rt, cap=1.0)
    stats["profit_factor"] = _safe(omega_0, cap=20.0)
    stats["payoff_ratio"] = _safe(payoff, cap=20.0)
    stats["avg_win"] = _safe(avg_win, cap=5.0)
    stats["avg_loss"] = _safe(avg_loss, cap=5.0)
    stats["median_win"] = _safe(float(np.median(up_r)) if len(up_r) else 0.0, cap=5.0)
    stats["median_loss"] = _safe(float(abs(np.median(dn_r))) if len(dn_r) else 0.0, cap=5.0)
    stats["expectancy_daily"] = _safe(float(np.mean(r)) if n else 0.0, cap=5.0)
    stats["expectancy_active"] = _safe(float(np.mean(active)) if n_act else 0.0, cap=5.0)
    stats["kelly_full"] = _safe(kelly_f, cap=1.0)
    stats["kelly_quarter"] = _safe(0.25 * kelly_f, cap=1.0)
    stats["max_win_streak"] = float(_max_streak(r > 0.0))
    stats["max_loss_streak"] = float(_max_streak(r < 0.0))

    # ── 7. Statistical Hypothesis Tests (15) ─────────────────────────────────
    t_stat = float(np.mean(excess) / (sd_excess / math.sqrt(n))) if (n > 2 and sd_excess > 1e-12) else 0.0
    p_val_mean = float(1.0 - _norm_cdf(t_stat))
    # Daily Sharpe for PSR/DSR (Bailey & Lopez de Prado 2012, 2014)
    sr_daily = float(np.mean(excess) / sd_excess) if sd_excess > 1e-12 else 0.0
    sr_var_denom = max(1.0 - skew * sr_daily + ((ex_kurt + 2.0) / 4.0) * (sr_daily ** 2), 1e-6)
    sr_se = math.sqrt(sr_var_denom / max(n - 1, 1)) if n > 2 else 1.0
    psr_0 = _norm_cdf(sr_daily / sr_se) if sr_se > 1e-12 else 0.5
    psr_05 = _norm_cdf((sr_daily - 0.5 / sqrt_ppy) / sr_se) if sr_se > 1e-12 else 0.5
    # Deflated Sharpe benchmark for `n_trials` independent strategy trials
    euler = 0.5772156649
    nt = max(2, int(n_trials))
    sr_star_daily = sr_se * ((1.0 - euler) * _norm_ppf_approx(1.0 - 1.0 / nt) + euler * _norm_ppf_approx(1.0 - 1.0 / (nt * math.e)))
    dsr_prob = _norm_cdf((sr_daily - sr_star_daily) / sr_se) if sr_se > 1e-12 else 0.5
    min_trl = (1.0 + (1.0 - skew * sr_daily + ((ex_kurt + 2.0) / 4.0) * sr_daily ** 2) * ((_norm_ppf_approx(0.95) / max(abs(sr_daily), 1e-4)) ** 2)) if sr_daily > 0 else float(n * 10)
    jb_stat = (n / 6.0) * (skew ** 2 + (ex_kurt ** 2) / 4.0) if n > 5 else 0.0
    jb_p = _chi2_sf(jb_stat, df=2)
    ac1, ac2, ac5, ac10, ac21 = _autocorr(r, 1), _autocorr(r, 2), _autocorr(r, 5), _autocorr(r, 10), _autocorr(r, 21)
    lb_q10 = n * (n + 2) * sum((_autocorr(r, k) ** 2) / max(n - k, 1) for k in range(1, 11)) if n > 15 else 0.0
    lb_p10 = _chi2_sf(lb_q10, df=10)

    stats["t_stat_mean"] = _safe(t_stat, cap=50.0)
    stats["p_value_mean_gt0"] = _safe(p_val_mean, cap=1.0)
    stats["psr_gt0"] = _safe(psr_0, cap=1.0)
    stats["psr_gt05"] = _safe(psr_05, cap=1.0)
    stats["dsr_prob"] = _safe(dsr_prob, cap=1.0)
    stats["min_track_record_bars"] = _safe(min_trl, cap=100000.0)
    stats["jb_stat"] = _safe(jb_stat, cap=1e7)
    stats["jb_pvalue"] = _safe(jb_p, cap=1.0)
    stats["ac_lag1"] = ac1
    stats["ac_lag2"] = ac2
    stats["ac_lag5"] = ac5
    stats["ac_lag10"] = ac10
    stats["ac_lag21"] = ac21
    stats["ljung_box_q10"] = _safe(lb_q10, cap=1e6)
    stats["ljung_box_p10"] = _safe(lb_p10, cap=1.0)

    # ── 8. Stability, Rolling, Calendar & Benchmark (19+) ────────────────────
    rs63 = _rolling_sharpe(excess, 63, int(ppy))
    rs252 = _rolling_sharpe(excess, 252, int(ppy))
    mid = n // 2
    s1 = float(np.std(excess[:mid], ddof=1)) if mid > 2 else 0.0
    s2 = float(np.std(excess[mid:], ddof=1)) if (n - mid) > 2 else 0.0
    sh_h1 = float(sqrt_ppy * np.mean(excess[:mid]) / s1) if s1 > 1e-12 else 0.0
    sh_h2 = float(sqrt_ppy * np.mean(excess[mid:]) / s2) if s2 > 1e-12 else 0.0

    stats["active_bar_pct"] = _safe(1.0 - flat_rt, cap=1.0)
    stats["rolling_63d_sharpe_mean"] = _safe(float(np.mean(rs63)) if len(rs63) else 0.0, cap=50.0)
    stats["rolling_63d_sharpe_std"] = _safe(float(np.std(rs63, ddof=1)) if len(rs63) > 1 else 0.0, cap=50.0)
    stats["rolling_63d_pos_pct"] = _safe(float(np.mean(rs63 > 0.0)) if len(rs63) else 0.0, cap=1.0)
    stats["rolling_252d_sharpe_mean"] = _safe(float(np.mean(rs252)) if len(rs252) else 0.0, cap=50.0)
    stats["rolling_252d_sharpe_min"] = _safe(float(np.min(rs252)) if len(rs252) else 0.0, cap=50.0)
    stats["rolling_252d_sharpe_max"] = _safe(float(np.max(rs252)) if len(rs252) else 0.0, cap=50.0)
    stats["rolling_252d_pos_pct"] = _safe(float(np.mean(rs252 > 0.0)) if len(rs252) else 0.0, cap=1.0)
    stats["first_half_sharpe"] = _safe(sh_h1, cap=50.0)
    stats["second_half_sharpe"] = _safe(sh_h2, cap=50.0)
    stats["half_sharpe_stability"] = _safe(1.0 - min(abs(sh_h1 - sh_h2) / max(abs(sh_h1) + abs(sh_h2), 0.5), 1.0), cap=1.0)
    stats["positive_month_pct"] = _safe(_calendar_positive_pct(r_ser, "ME"), cap=1.0)
    stats["positive_quarter_pct"] = _safe(_calendar_positive_pct(r_ser, "QE"), cap=1.0)
    stats["positive_year_pct"] = _safe(_calendar_positive_pct(r_ser, "YE"), cap=1.0)

    # Benchmark attribution (defaults cleanly to 0 when omitted)
    if benchmark_returns is not None:
        b_aligned = pd.to_numeric(benchmark_returns.reindex(r_ser.index), errors="coerce").replace([np.inf, -np.inf], np.nan).fillna(0.0).to_numpy(dtype=float)
        b_sd = float(np.std(b_aligned, ddof=1)) if n > 1 else 0.0
        b_var = b_sd ** 2
        corr = float(np.corrcoef(r, b_aligned)[0, 1]) if (sd_daily > 1e-12 and b_sd > 1e-12) else 0.0
        beta = float(np.cov(r, b_aligned, ddof=1)[0, 1] / b_var) if b_var > 1e-12 else 0.0
        alpha_ann = float((np.mean(r) - beta * np.mean(b_aligned)) * ppy)
        active_b = r - b_aligned
        te_sd = float(np.std(active_b, ddof=1)) if n > 1 else 0.0
        ir = float(sqrt_ppy * np.mean(active_b) / te_sd) if te_sd > 1e-12 else 0.0
        up_m = b_aligned > 0.0
        dn_m = b_aligned < 0.0
        up_cap = float(np.mean(r[up_m]) / np.mean(b_aligned[up_m])) if (up_m.any() and abs(np.mean(b_aligned[up_m])) > 1e-9) else 0.0
        dn_cap = float(np.mean(r[dn_m]) / np.mean(b_aligned[dn_m])) if (dn_m.any() and abs(np.mean(b_aligned[dn_m])) > 1e-9) else 0.0
    else:
        corr = beta = alpha_ann = ir = up_cap = dn_cap = 0.0

    stats["corr_to_benchmark"] = _safe(corr, cap=1.0)
    stats["beta_to_benchmark"] = _safe(beta, cap=20.0)
    stats["alpha_ann_vs_benchmark"] = _safe(alpha_ann, cap=50.0)
    stats["information_ratio"] = _safe(ir, cap=50.0)
    stats["up_capture_ratio"] = _safe(up_cap, cap=20.0)
    stats["down_capture_ratio"] = _safe(dn_cap, cap=20.0)

    # Portfolio execution stats
    if weights is not None and not weights.empty:
        w = weights.fillna(0.0)
        dw = w.diff().abs().fillna(w.abs())
        stats["annual_turnover"] = _safe(float(dw.sum().sum() / max(years, 1e-6)), cap=5000.0)
        stats["avg_gross_leverage"] = _safe(float(w.abs().sum(axis=1).mean()), cap=50.0)
        stats["avg_net_leverage"] = _safe(float(w.sum(axis=1).mean()), cap=50.0)
    else:
        stats["annual_turnover"] = 0.0
        stats["avg_gross_leverage"] = 0.0
        stats["avg_net_leverage"] = 0.0

    if costs is not None and len(costs):
        c_ser = pd.to_numeric(costs, errors="coerce").fillna(0.0)
        stats["annual_cost_drag"] = _safe(float(c_ser.sum() / max(years, 1e-6)), cap=5.0)
    else:
        stats["annual_cost_drag"] = 0.0

    # Final strict finiteness guard
    return {k: (float(v) if np.isfinite(v) else 0.0) for k, v in stats.items()}
