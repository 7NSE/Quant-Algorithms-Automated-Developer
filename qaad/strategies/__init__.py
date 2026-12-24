from .base import Strategy
from .examples import (
    SMACrossover,
    RSIMeanReversion,
    BollingerMeanReversion,
    VolatilityBreakout,
)
from .advanced import (
    TrendFollowingVolTarget,
    MultiFactorMomentum,
    BreakoutWithFilter,
    ResidualMeanReversion,
)
from .adaptive_ensemble import AdaptiveRegimeEnsemble

__all__ = [
    "Strategy",
    "SMACrossover",
    "RSIMeanReversion",
    "BollingerMeanReversion",
    "VolatilityBreakout",
    "TrendFollowingVolTarget",
    "MultiFactorMomentum",
    "BreakoutWithFilter",
    "ResidualMeanReversion",
    "AdaptiveRegimeEnsemble",
]
