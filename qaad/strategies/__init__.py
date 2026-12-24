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
from .cross_section import (
    CrossSectionalMomentum,
    CrossSectionalComposite,
    align_panels,
    cross_sectional_ranks,
)
from .portfolio import EnsembleWithCrossSection
from .meta_label import MetaLabelStrategy
from .crazy_edge import (
    VolatilityRiskPremium,
    AdaptiveKalmanTrend,
    OrderFlowImbalance,
    CrashProtectionOverlay,
    FundingCarry,
    MetaLabelledTrend,
    ResidualMomentumHybrid,
)
from .institutional import MultiAssetAlphaPortfolio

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
    "CrossSectionalMomentum",
    "CrossSectionalComposite",
    "align_panels",
    "cross_sectional_ranks",
    "EnsembleWithCrossSection",
    "MetaLabelStrategy",
    "VolatilityRiskPremium",
    "AdaptiveKalmanTrend",
    "OrderFlowImbalance",
    "CrashProtectionOverlay",
    "FundingCarry",
    "MetaLabelledTrend",
    "ResidualMomentumHybrid",
    "MultiAssetAlphaPortfolio",
]
