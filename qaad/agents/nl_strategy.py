"""
Natural-language → strategy code agent (v0.1 scaffold).

Goal
----
User writes a plain-English idea → agent produces a valid Strategy subclass
that plugs into the existing QAAD pipeline (generate_signals → run → score).

Current version
---------------
- Template-based code generation for the most common quant patterns
- Parameter extraction from natural language via simple regex / keyword rules
- Validation that the generated class can be imported and run

Future versions will plug in a real LLM (OpenAI / local) for open-ended ideas.
"""

from __future__ import annotations

import re
import textwrap
from dataclasses import dataclass
from typing import Dict, Optional, Tuple
import pandas as pd

from qaad.strategies.base import Strategy


@dataclass
class GeneratedStrategy:
    name: str
    source_code: str
    params: Dict
    pattern: str
    notes: str = ""


PATTERNS = {
    "sma_cross": {
        "keywords": ["sma", "moving average", "crossover", "golden cross", "death cross", "ma cross"],
        "template": textwrap.dedent('''
            from qaad.strategies.base import Strategy
            import pandas as pd

            class {class_name}(Strategy):
                name = "{name}"

                def __init__(self, fast: int = {fast}, slow: int = {slow}, **kwargs):
                    super().__init__(**kwargs)
                    self.fast = fast
                    self.slow = slow

                def generate_signals(self, data: pd.DataFrame) -> pd.Series:
                    close = data["close"]
                    fast_ma = close.rolling(self.fast).mean()
                    slow_ma = close.rolling(self.slow).mean()
                    signal = pd.Series(0.0, index=data.index)
                    signal[fast_ma > slow_ma] = 1.0
                    signal[fast_ma < slow_ma] = -1.0
                    signal[fast_ma.isna() | slow_ma.isna()] = 0.0
                    return signal
        ''').strip(),
        "defaults": {"fast": 10, "slow": 30},
    },
    "rsi_mr": {
        "keywords": ["rsi", "relative strength", "mean reversion", "oversold", "overbought"],
        "template": textwrap.dedent('''
            from qaad.strategies.base import Strategy
            import pandas as pd
            import numpy as np

            class {class_name}(Strategy):
                name = "{name}"

                def __init__(self, period: int = {period}, lower: float = {lower}, upper: float = {upper}, **kwargs):
                    super().__init__(**kwargs)
                    self.period = period
                    self.lower = lower
                    self.upper = upper

                def generate_signals(self, data: pd.DataFrame) -> pd.Series:
                    close = data["close"]
                    delta = close.diff()
                    gain = delta.clip(lower=0.0)
                    loss = -delta.clip(upper=0.0)
                    avg_gain = gain.rolling(self.period).mean()
                    avg_loss = loss.rolling(self.period).mean()
                    rs = avg_gain / avg_loss.replace(0, np.nan)
                    rsi = 100.0 - (100.0 / (1.0 + rs))
                    signal = pd.Series(0.0, index=data.index)
                    signal[rsi < self.lower] = 1.0
                    signal[rsi > self.upper] = -1.0
                    signal[rsi.isna()] = 0.0
                    return signal
        ''').strip(),
        "defaults": {"period": 14, "lower": 30.0, "upper": 70.0},
    },
    "breakout": {
        "keywords": ["breakout", "donchian", "channel", "high break", "low break", "range break"],
        "template": textwrap.dedent('''
            from qaad.strategies.base import Strategy
            import pandas as pd
            import numpy as np

            class {class_name}(Strategy):
                name = "{name}"

                def __init__(self, channel: int = {channel}, **kwargs):
                    super().__init__(**kwargs)
                    self.channel = channel

                def generate_signals(self, data: pd.DataFrame) -> pd.Series:
                    high = data["high"]
                    low = data["low"]
                    close = data["close"]
                    upper = high.rolling(self.channel).max().shift(1)
                    lower = low.rolling(self.channel).min().shift(1)
                    signal = pd.Series(0.0, index=data.index)
                    signal[close > upper] = 1.0
                    signal[close < lower] = -1.0
                    return signal
        ''').strip(),
        "defaults": {"channel": 55},
    },
    "trend_vol": {
        "keywords": ["trend", "cta", "volatility target", "vol target", "dual ma", "regime"],
        "template": textwrap.dedent('''
            from qaad.strategies.advanced import TrendFollowingVolTarget as {class_name}
            # Pre-built advanced strategy — use directly
            # Example: strat = {class_name}(fast={fast}, slow={slow}, target_vol={target_vol})
        ''').strip(),
        "defaults": {"fast": 20, "slow": 100, "target_vol": 0.12},
    },
}


def _detect_pattern(idea: str) -> Tuple[str, Dict]:
    idea_l = idea.lower()
    best_key, best_score = "sma_cross", 0
    for key, meta in PATTERNS.items():
        score = sum(1 for kw in meta["keywords"] if kw in idea_l)
        if score > best_score:
            best_score = score
            best_key = key
    return best_key, PATTERNS[best_key]["defaults"].copy()


def _extract_numbers(idea: str, defaults: Dict) -> Dict:
    params = defaults.copy()
    m = re.search(r"fast\s*[:=]?\s*(\d+)", idea, re.I)
    if m:
        params["fast"] = int(m.group(1))
    m = re.search(r"slow\s*[:=]?\s*(\d+)", idea, re.I)
    if m:
        params["slow"] = int(m.group(1))
    m = re.search(r"(?:period|lookback|channel|window)\s*[:=]?\s*(\d+)", idea, re.I)
    if m:
        val = int(m.group(1))
        for k in ("period", "channel", "lookback"):
            if k in params:
                params[k] = val
    m = re.search(r"(?:lower|oversold)\s*[:=]?\s*(\d+)", idea, re.I)
    if m:
        params["lower"] = float(m.group(1))
    m = re.search(r"(?:upper|overbought)\s*[:=]?\s*(\d+)", idea, re.I)
    if m:
        params["upper"] = float(m.group(1))
    m = re.search(r"(?:target[_\s]?vol|vol(?:atility)?\s*target)\s*[:=]?\s*([\d.]+)", idea, re.I)
    if m:
        params["target_vol"] = float(m.group(1))
    return params


def generate_from_idea(idea: str, class_name: str = "GeneratedStrategy") -> GeneratedStrategy:
    pattern_key, defaults = _detect_pattern(idea)
    params = _extract_numbers(idea, defaults)
    meta = PATTERNS[pattern_key]

    name = re.sub(r"[^a-z0-9_]", "_", idea.lower())[:40].strip("_") or "nl_strategy"
    source = meta["template"].format(class_name=class_name, name=name, **params)

    return GeneratedStrategy(
        name=name,
        source_code=source,
        params=params,
        pattern=pattern_key,
        notes=f"Matched pattern '{pattern_key}' from idea: {idea[:80]}",
    )


def instantiate_from_idea(idea: str) -> Strategy:
    gen = generate_from_idea(idea, class_name="NLStrategy")
    namespace: Dict = {}
    exec(gen.source_code, namespace)
    cls = namespace.get("NLStrategy") or namespace.get(list(namespace.keys())[-1])
    return cls(**{k: v for k, v in gen.params.items() if k in cls.__init__.__code__.co_varnames})
