"""
Meta-labeling strategy.

Primary signal proposes a side; a secondary model (or rule-based confidence)
decides whether to take the trade and at what size.

Uses qaad.core.labels for triple-barrier meta-labels and FFD features.
When sklearn is available, fits a light logistic regression on expanding
windows; otherwise falls back to a transparent rule-based confidence score.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from .base import Strategy
from .advanced import MultiFactorMomentum, TrendFollowingVolTarget
from qaad.core.labels import meta_label_features, ffd_feature_pack
from qaad.core.features import rolling_zscore, realised_vol_close, rsi
from qaad.core.position_sizing import vol_target_weights
from qaad.core.regime import panic_gate


def _rule_confidence(close: pd.Series, side: pd.Series) -> pd.Series:
    vol = realised_vol_close(close, 20)
    vol_z = rolling_zscore(vol, 60).abs()
    mom = close.pct_change(20)
    r = rsi(close, 14)

    conf = pd.Series(0.55, index=close.index)
    conf = conf - 0.15 * vol_z.clip(0, 2) / 2.0
    agree = ((side > 0) & (mom > 0)) | ((side < 0) & (mom < 0))
    conf = conf + 0.20 * agree.astype(float)
    conf = conf - 0.10 * ((side > 0) & (r > 70)).astype(float)
    conf = conf - 0.10 * ((side < 0) & (r < 30)).astype(float)
    return conf.clip(0.05, 1.0)


class MetaLabelStrategy(Strategy):
    name = "meta_label"

    def __init__(
        self,
        primary: str = "momentum",
        conf_threshold: float = 0.45,
        target_vol: float = 0.10,
        use_sklearn: bool = True,
        pt_mult: float = 1.0,
        sl_mult: float = 1.0,
        max_holding: int = 15,
        **kwargs,
    ):
        super().__init__(**kwargs)
        self.primary = primary
        self.conf_threshold = conf_threshold
        self.target_vol = target_vol
        self.use_sklearn = use_sklearn
        self.pt_mult = pt_mult
        self.sl_mult = sl_mult
        self.max_holding = max_holding

        if primary == "trend":
            self._primary = TrendFollowingVolTarget(target_vol=0.14, use_soft_regime=True)
        else:
            self._primary = MultiFactorMomentum(target_vol=0.12)

    def _sklearn_confidence(self, close: pd.Series, side: pd.Series) -> pd.Series:
        try:
            from sklearn.linear_model import LogisticRegression
        except ImportError:
            return _rule_confidence(close, side)

        feats = meta_label_features(
            close, side,
            pt_mult=self.pt_mult, sl_mult=self.sl_mult, max_holding=self.max_holding,
        )
        ffd = ffd_feature_pack(close, d=0.4)
        X_all = pd.concat(
            [
                feats[["vol_20", "mom_10", "mom_30"]].fillna(0.0),
                ffd.reindex(feats.index).fillna(0.0),
                side.rename("side"),
            ],
            axis=1,
        )
        y = feats["meta_label"].astype(int)

        conf = pd.Series(0.5, index=close.index)
        min_train = 120
        refit_every = 20
        model = None
        last_fit = -refit_every

        for i in range(min_train, len(close)):
            train_end = max(0, i - self.max_holding)
            if train_end < 40:
                conf.iloc[i] = 0.5
                continue
            if i - last_fit >= refit_every or model is None:
                train_x = X_all.iloc[:train_end].values
                train_y = y.iloc[:train_end].values
                if len(np.unique(train_y)) < 2:
                    conf.iloc[i] = 0.5
                    continue
                model = LogisticRegression(
                    max_iter=200, C=0.5, solver="lbfgs", class_weight="balanced"
                )
                try:
                    model.fit(train_x, train_y)
                    last_fit = i
                except Exception:
                    conf.iloc[i] = 0.5
                    continue

            if model is None:
                conf.iloc[i] = 0.5
                continue
            proba = model.predict_proba(X_all.iloc[i : i + 1].values)[0]
            classes = list(model.classes_)
            if 1 in classes:
                conf.iloc[i] = proba[classes.index(1)]
            else:
                conf.iloc[i] = 1.0 - proba[0]

        return conf.clip(0.0, 1.0)

    def generate_signals(self, data: pd.DataFrame) -> pd.Series:
        close = data["close"]
        primary_w = self._primary.generate_signals(data)
        side = np.sign(primary_w).astype(float)

        if self.use_sklearn:
            conf = self._sklearn_confidence(close, side)
        else:
            conf = _rule_confidence(close, side)

        conf_gated = conf.where(conf >= self.conf_threshold, 0.0)
        raw = side * conf_gated
        raw = raw * (0.4 + 0.6 * panic_gate(close))

        return vol_target_weights(
            pd.Series(raw, index=data.index),
            close,
            target_vol=self.target_vol,
            max_leverage=1.5,
        )
