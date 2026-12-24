"""
Algo Level Scoring Engine.

Converts backtest metrics, robustness stress tests (walk-forward stability,
parameter sensitivity, Monte-Carlo left-tail), and engineering metadata into
a continuous 0-100 score across five weighted dimensions.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, Optional, Sequence, Tuple
import numpy as np
import pandas as pd


def _interp(value: float, anchors: Sequence[Tuple[float, float]]) -> float:
    """Piecewise-linear interpolation across sorted (x, y) anchor points."""
    if not np.isfinite(value):
        return float(anchors[0][1])
    xs = [a[0] for a in anchors]
    ys = [a[1] for a in anchors]
    return float(np.interp(value, xs, ys))


@dataclass
class ScoreBreakdown:
    performance: float = 0.0
    robustness: float = 0.0
    risk_control: float = 0.0
    sophistication: float = 0.0
    implementation: float = 0.0
    total: float = 0.0
    level: str = "Unknown"
    details: Dict[str, Any] = field(default_factory=dict)

    @property
    def weakest_dimension(self) -> str:
        dims = {
            "performance": self.performance,
            "robustness": self.robustness,
            "risk_control": self.risk_control,
            "sophistication": self.sophistication,
            "implementation": self.implementation,
        }
        return min(dims, key=dims.get)

    def summary(self) -> str:
        flags = self.details.get("flags", [])
        lines = [
            f"Algo Level Score: {self.total:.1f}/100 ({self.level})",
            f"  Performance    {self.performance:5.1f}",
            f"  Robustness     {self.robustness:5.1f}",
            f"  Risk Control   {self.risk_control:5.1f}",
            f"  Sophistication {self.sophistication:5.1f}",
            f"  Implementation {self.implementation:5.1f}",
            f"  Weakest dim    {self.weakest_dimension}",
        ]
        if flags:
            lines.append(f"  Flags          {', '.join(flags)}")
        return "\n".join(lines)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "performance": round(self.performance, 2),
            "robustness": round(self.robustness, 2),
            "risk_control": round(self.risk_control, 2),
            "sophistication": round(self.sophistication, 2),
            "implementation": round(self.implementation, 2),
            "total": round(self.total, 2),
            "level": self.level,
            "weakest_dimension": self.weakest_dimension,
            "details": self.details,
        }


class AlgoLevelScorer:
    """
    Default weights:
        Performance    25%  (Sharpe, Sortino, Profit Factor, CAGR + sample-size guard)
        Robustness     25%  (Walk-forward stability & dispersion, param sensitivity, MC left-tail & CVaR, stress retention)
        Risk Control   20%  (Max Drawdown, Ulcer Index, Calmar, optional daily CVaR 95%)
        Sophistication 15%  (Regime filters, adaptive sizing, multi-timeframe, features, meta-label, stops, multi-asset)
        Implementation 15%  (Transaction costs, no look-ahead, slippage, sizing, clean code, execution realism)
    """

    DEFAULT_WEIGHTS: Dict[str, float] = {
        "performance": 0.25,
        "robustness": 0.25,
        "risk_control": 0.20,
        "sophistication": 0.15,
        "implementation": 0.15,
    }

    LEVEL_LABELS = [
        (89.0, "Elite / Institutional-grade"),
        (75.0, "Advanced"),
        (60.0, "Intermediate"),
        (40.0, "Basic / Retail"),
        (0.0, "Weak / Overfit or broken"),
    ]

    def __init__(self, weights: Optional[Dict[str, float]] = None):
        w = dict(self.DEFAULT_WEIGHTS)
        if weights is not None:
            for k, v in weights.items():
                if k in w:
                    w[k] = max(0.0, float(v))
            total_w = sum(w.values())
            if total_w <= 0.0:
                raise ValueError("weights must have a positive sum")
            w = {k: v / total_w for k, v in w.items()}
        self.WEIGHTS = w

    def score(
        self,
        metrics: Dict[str, float],
        robustness_metrics: Optional[Dict[str, float]] = None,
        sophistication_signals: Optional[Dict[str, float]] = None,
        implementation_signals: Optional[Dict[str, float]] = None,
    ) -> ScoreBreakdown:
        robustness_metrics = robustness_metrics or {}
        sophistication_signals = sophistication_signals or {}
        implementation_signals = implementation_signals or {}

        flags = []
        perf, perf_sub = self._score_performance_detail(metrics, flags)
        rob, rob_sub = self._score_robustness_detail(metrics, robustness_metrics, flags)
        risk, risk_sub = self._score_risk_detail(metrics, flags)
        soph = self._score_sophistication(sophistication_signals)
        impl = self._score_implementation(implementation_signals)

        total = (
            perf * self.WEIGHTS["performance"]
            + rob * self.WEIGHTS["robustness"]
            + risk * self.WEIGHTS["risk_control"]
            + soph * self.WEIGHTS["sophistication"]
            + impl * self.WEIGHTS["implementation"]
        )

        # Look-ahead bias invalidates historical performance claims.
        if "no_lookahead" in implementation_signals and float(implementation_signals["no_lookahead"]) <= 0.0:
            total = min(total, 38.0)
            if "lookahead_bias_detected" not in flags:
                flags.append("lookahead_bias_detected")

        wf_ratio = self._get(robustness_metrics, "walk_forward_ratio", "oos_sharpe_ratio", default=None)
        if wf_ratio is not None and wf_ratio < 0.35 and (self._get(metrics, "sharpe", "Sharpe", default=0.0) or 0.0) > 1.2:
            if "overfit_warning" not in flags:
                flags.append("overfit_warning")

        total = float(np.clip(total, 0.0, 100.0))

        return ScoreBreakdown(
            performance=perf,
            robustness=rob,
            risk_control=risk,
            sophistication=soph,
            implementation=impl,
            total=total,
            level=self._label(total),
            details={
                "raw_metrics": metrics,
                "robustness_metrics": robustness_metrics,
                "sophistication_signals": sophistication_signals,
                "implementation_signals": implementation_signals,
                "sub_scores": {
                    "performance": perf_sub,
                    "robustness": rob_sub,
                    "risk_control": risk_sub,
                },
                "flags": flags,
            },
        )

    def _get(self, m: Dict[str, float], *keys, default: Optional[float] = 0.0) -> Optional[float]:
        for k in keys:
            if k in m and m[k] is not None:
                val = float(m[k])
                if np.isfinite(val):
                    return val
        return default

    def _score_performance_detail(
        self,
        m: Dict[str, float],
        flags: list[str],
    ) -> Tuple[float, Dict[str, float]]:
        """Continuous 0-100 score from Sharpe (40), Sortino (25), Profit Factor (20), CAGR (15)."""
        sharpe = self._get(m, "sharpe", "Sharpe", default=0.0) or 0.0
        sortino = self._get(m, "sortino", "Sortino", default=0.0) or 0.0
        pf = self._get(m, "profit_factor", "Profit Factor", default=1.0)
        if pf is None:
            pf = 1.0
        cagr_val = self._get(m, "cagr", "CAGR", default=0.0) or 0.0
        n_periods = self._get(m, "n_periods", default=None)

        s_sharpe = _interp(sharpe, [
            (-0.5, 0.0), (0.0, 8.0), (0.5, 18.0), (1.0, 27.0),
            (1.5, 34.0), (2.0, 38.0), (2.5, 40.0),
        ])
        s_sortino = _interp(sortino, [
            (-0.5, 0.0), (0.0, 4.0), (0.8, 10.0), (1.5, 16.0),
            (2.2, 20.5), (3.0, 23.5), (4.0, 25.0),
        ])
        s_pf = _interp(pf, [
            (0.6, 0.0), (0.9, 3.0), (1.0, 5.0), (1.2, 9.5),
            (1.5, 14.0), (1.9, 17.5), (2.4, 20.0),
        ])
        s_cagr = _interp(cagr_val, [
            (-0.10, 0.0), (0.0, 2.5), (0.06, 6.0), (0.12, 9.5),
            (0.20, 12.5), (0.30, 14.5), (0.40, 15.0),
        ])

        raw_score = s_sharpe + s_sortino + s_pf + s_cagr
        # Shrink extreme short-sample scores toward neutral (50) to reduce lucky-streak inflation.
        conf = 1.0
        if n_periods is not None and 0.0 <= n_periods < 252.0:
            conf = float(np.sqrt(max(0.0, n_periods) / 252.0))
            raw_score = 50.0 + (raw_score - 50.0) * conf
            if n_periods < 126.0:
                flags.append("short_sample_warning")

        sub = {
            "sharpe": round(s_sharpe, 2),
            "sortino": round(s_sortino, 2),
            "profit_factor": round(s_pf, 2),
            "cagr": round(s_cagr, 2),
            "sample_confidence": round(conf, 3),
        }
        return float(np.clip(raw_score, 0.0, 100.0)), sub

    def _score_performance(self, m: Dict[str, float]) -> float:
        return self._score_performance_detail(m, [])[0]

    def _score_robustness_detail(
        self,
        m: Dict[str, float],
        rob: Dict[str, float],
        flags: list[str],
    ) -> Tuple[float, Dict[str, float]]:
        """
        Continuous 0-100 score across:
          - Walk-forward stability (45 pts; includes fold consistency & dispersion penalty)
          - Parameter sensitivity  (25 pts)
          - Monte-Carlo left-tail  (30 pts; p5 Sharpe, p95 MaxDD, optional prob_pos & CVaR-5%)
        Optional stress-test retention gently adjusts when cost/latency ratios are supplied.
        """
        wf_ratio = self._get(rob, "walk_forward_ratio", "oos_sharpe_ratio", default=0.5)
        if wf_ratio is None:
            wf_ratio = 0.5
        sens = self._get(rob, "param_sensitivity", default=0.5)
        if sens is None:
            sens = 0.5

        pos_fold_frac = self._get(rob, "positive_fold_frac", default=None)
        fold_std = self._get(rob, "fold_sharpe_std", default=None)
        oos_sharpe = self._get(rob, "oos_sharpe", default=None)
        mc_p5 = self._get(rob, "mc_sharpe_p5", default=None)
        mc_cvar5 = self._get(rob, "mc_sharpe_cvar_p5", default=None)
        mc_dd95 = self._get(rob, "mc_maxdd_p95", default=None)
        mc_prob_pos = self._get(rob, "mc_prob_positive", default=None)
        cost_ret = self._get(rob, "cost_stress_retention", default=None)
        delay_ret = self._get(rob, "delay_retention", default=None)

        s_wf_ratio = _interp(wf_ratio, [
            (0.0, 0.0), (0.25, 5.0), (0.50, 12.0), (0.70, 20.0),
            (0.85, 26.0), (1.0, 29.0), (1.15, 30.0),
        ])

        if pos_fold_frac is not None:
            s_wf_cons = _interp(pos_fold_frac, [
                (0.0, 0.0), (0.35, 3.0), (0.50, 7.0), (0.65, 11.0),
                (0.80, 13.5), (1.0, 15.0),
            ])
        else:
            s_wf_cons = (s_wf_ratio / 30.0) * 15.0

        s_wf = s_wf_ratio + s_wf_cons
        if fold_std is not None and fold_std > 1.2:
            # Smooth penalty for erratic boom/bust fold Sharpes.
            s_wf -= _interp(fold_std, [(1.2, 0.0), (2.0, 4.0), (3.0, 8.0)])
            s_wf = max(0.0, s_wf)

        if oos_sharpe is not None and oos_sharpe <= 0.0:
            s_wf = min(s_wf, _interp(oos_sharpe, [(-1.0, 0.0), (-0.3, 6.0), (0.0, 14.0)]))

        s_sens = _interp(sens, [
            (0.0, 25.0), (0.15, 23.0), (0.25, 20.0), (0.40, 14.0),
            (0.55, 8.0), (0.75, 2.5), (0.95, 0.0),
        ])

        has_mc = mc_p5 is not None or mc_dd95 is not None or mc_cvar5 is not None
        s_mc_sh = 0.0
        s_mc_dd = 0.0
        if has_mc:
            s_p5 = _interp(mc_p5 if mc_p5 is not None else 0.0, [
                (-1.0, 0.0), (-0.4, 3.0), (0.0, 7.5), (0.4, 12.5),
                (0.8, 16.5), (1.2, 19.0), (1.6, 20.0),
            ])
            s_mc_sh = s_p5
            if mc_cvar5 is not None:
                s_cv = _interp(mc_cvar5, [
                    (-1.4, 0.0), (-0.6, 3.0), (-0.1, 7.5), (0.3, 12.5),
                    (0.7, 16.5), (1.1, 19.0), (1.5, 20.0),
                ])
                s_mc_sh = 0.70 * s_mc_sh + 0.30 * s_cv
            if mc_prob_pos is not None:
                s_prob = _interp(mc_prob_pos, [(0.0, 0.0), (0.5, 8.0), (0.8, 15.0), (0.95, 20.0)])
                s_mc_sh = 0.75 * s_mc_sh + 0.25 * s_prob

            s_mc_dd = _interp(mc_dd95 if mc_dd95 is not None else 0.25, [
                (0.05, 10.0), (0.10, 9.0), (0.16, 7.2), (0.24, 5.0),
                (0.35, 2.5), (0.50, 0.0),
            ])
            score = s_wf + s_sens + s_mc_sh + s_mc_dd
        else:
            score = ((s_wf + s_sens) / 70.0) * 100.0

        # Optional friction/latency retention adjustment (±5 pts max).
        stress_adj = 0.0
        for ratio in (cost_ret, delay_ret):
            if ratio is not None:
                stress_adj += _interp(ratio, [(0.0, -4.0), (0.5, -1.5), (0.8, 0.0), (0.95, 2.0), (1.05, 2.5)])
        score += float(np.clip(stress_adj, -6.0, 5.0))

        # Penalize classic in-sample overfitting collapse.
        sharpe = self._get(m, "sharpe", "Sharpe", default=0.0) or 0.0
        if sharpe > 1.2 and wf_ratio < 0.40:
            score = min(score, 22.0)
            if "overfit_warning" not in flags:
                flags.append("overfit_warning")

        sub = {
            "walk_forward": round(s_wf, 2),
            "param_sensitivity": round(s_sens, 2),
            "mc_tail_sharpe": round(s_mc_sh, 2) if has_mc else None,
            "mc_tail_dd": round(s_mc_dd, 2) if has_mc else None,
            "stress_adjustment": round(float(np.clip(stress_adj, -6.0, 5.0)), 2),
        }
        return float(np.clip(score, 0.0, 100.0)), sub

    def _score_robustness(self, m: Dict[str, float], rob: Dict[str, float]) -> float:
        return self._score_robustness_detail(m, rob, [])[0]

    def _score_risk_detail(
        self,
        m: Dict[str, float],
        flags: list[str],
    ) -> Tuple[float, Dict[str, float]]:
        """
        Continuous 0-100 score from Max Drawdown, Ulcer Index, Calmar,
        and optional daily CVaR 95% tail loss.
        """
        max_dd = abs(self._get(m, "max_drawdown", "Max Drawdown", default=0.25) or 0.0)
        ulcer = self._get(m, "ulcer_index", default=None)
        calmar = self._get(m, "calmar", "Calmar", default=None)
        cvar_95 = self._get(m, "cvar_95", default=None)
        sharpe = self._get(m, "sharpe", "Sharpe", default=0.0) or 0.0
        cagr_val = self._get(m, "cagr", "CAGR", default=0.0) or 0.0

        if calmar is None and max_dd > 1e-6:
            calmar = cagr_val / max_dd

        has_cvar = cvar_95 is not None and cvar_95 > 0.0
        w_dd = 45.0 if has_cvar else 55.0
        w_ulcer = 20.0 if has_cvar else 25.0
        w_calmar = 20.0

        s_dd = _interp(max_dd, [
            (0.04, w_dd), (0.08, w_dd * 0.91), (0.12, w_dd * 0.80),
            (0.18, w_dd * 0.64), (0.25, w_dd * 0.45), (0.35, w_dd * 0.20), (0.50, 0.0),
        ])

        if ulcer is not None and ulcer >= 0.0:
            s_ulcer = _interp(ulcer, [
                (1.5, w_ulcer), (3.5, w_ulcer * 0.84), (6.0, w_ulcer * 0.64),
                (10.0, w_ulcer * 0.40), (16.0, w_ulcer * 0.16), (24.0, 0.0),
            ])
        else:
            s_ulcer = (s_dd / w_dd) * w_ulcer

        if calmar is not None:
            s_calmar = _interp(calmar, [
                (-0.5, 0.0), (0.0, 3.0), (0.6, 8.0), (1.2, 13.0),
                (2.0, 17.5), (3.0, w_calmar),
            ])
        else:
            s_calmar = (s_dd / w_dd) * w_calmar

        s_cvar = 0.0
        if has_cvar:
            s_cvar = _interp(cvar_95, [
                (0.006, 15.0), (0.012, 12.5), (0.018, 9.5),
                (0.025, 6.0), (0.035, 2.5), (0.050, 0.0),
            ])
            if cvar_95 >= 0.030:
                flags.append("fat_tail_warning")

        score = s_dd + s_ulcer + s_calmar + s_cvar

        # Flat cash line is inactive, not elite risk control.
        if abs(sharpe) < 1e-9 and abs(cagr_val) < 1e-9 and max_dd < 1e-9:
            score = min(score, 50.0)
            flags.append("inactive_flat_equity")

        sub = {
            "max_drawdown": round(s_dd, 2),
            "ulcer_index": round(s_ulcer, 2),
            "calmar": round(s_calmar, 2),
            "cvar_95": round(s_cvar, 2) if has_cvar else None,
        }
        return float(np.clip(score, 0.0, 100.0)), sub

    def _score_risk(self, m: Dict[str, float]) -> float:
        return self._score_risk_detail(m, [])[0]

    def _score_sophistication(self, signals: Dict[str, float]) -> float:
        if not signals:
            return 40.0

        num_feats = max(0.0, float(signals.get("num_features", 0.0)))
        score = 18.0
        score += min(24.0, num_feats * 3.0)
        score += max(0.0, float(signals.get("has_regime_filter", 0.0))) * 18.0
        score += max(0.0, float(signals.get("adaptive_sizing", 0.0))) * 16.0
        score += max(0.0, float(signals.get("multi_timeframe", 0.0))) * 12.0
        score += max(0.0, float(signals.get("risk_parity_or_vol_target", 0.0))) * 12.0
        score += max(0.0, float(signals.get("ml_component", 0.0))) * 12.0
        score += max(0.0, float(signals.get("meta_label", 0.0))) * 8.0
        score += max(0.0, float(signals.get("has_stops", 0.0))) * 6.0
        score += max(0.0, float(signals.get("multi_asset", 0.0))) * 8.0

        return float(np.clip(score, 0.0, 100.0))

    def _score_implementation(self, signals: Dict[str, float]) -> float:
        if not signals:
            return 50.0

        has_lookahead_flag = "no_lookahead" in signals
        no_lookahead = float(signals.get("no_lookahead", 0.0))

        score = 15.0
        score += max(0.0, float(signals.get("has_transaction_costs", 0.0))) * 20.0
        score += max(0.0, no_lookahead) * 25.0
        score += max(0.0, float(signals.get("realistic_slippage", 0.0))) * 15.0
        score += max(0.0, float(signals.get("clean_code", 0.0))) * 12.5
        score += max(0.0, float(signals.get("position_sizing_present", 0.0))) * 12.5
        # Optional execution-realism bonuses (clamped at 100).
        score += max(0.0, float(signals.get("execution_delay_tested", 0.0))) * 5.0
        score += max(0.0, float(signals.get("borrow_and_financing", 0.0))) * 5.0

        if has_lookahead_flag and no_lookahead <= 0.0:
            score = min(score, 20.0)

        return float(np.clip(score, 0.0, 100.0))

    def _label(self, total: float) -> str:
        for threshold, label in self.LEVEL_LABELS:
            if total >= threshold:
                return label
        return "Weak / Overfit or broken"


def compare_algos(scores: Dict[str, ScoreBreakdown]) -> pd.DataFrame:
    rows = []
    for name, sb in scores.items():
        rows.append({
            "algo": name,
            "total": sb.total,
            "level": sb.level,
            "performance": sb.performance,
            "robustness": sb.robustness,
            "risk_control": sb.risk_control,
            "sophistication": sb.sophistication,
            "implementation": sb.implementation,
        })
    df = pd.DataFrame(rows).sort_values("total", ascending=False).reset_index(drop=True)
    df.index = df.index + 1
    df.index.name = "rank"
    return df
