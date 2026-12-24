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
from .crazy_edge import (
    VolatilityRiskPremium,
    AdaptiveKalmanTrend,
    OrderFlowImbalance,
    CrashProtectionOverlay,
    FundingCarry,
    MetaLabelledTrend,
    ResidualMomentumHybrid,
)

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
    # high-conviction edges
    "VolatilityRiskPremium",
    "AdaptiveKalmanTrend",
    "OrderFlowImbalance",
    "CrashProtectionOverlay",
    "FundingCarry",
    "MetaLabelledTrend",
    "ResidualMomentumHybrid",
]
