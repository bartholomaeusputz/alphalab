"""Analytics facade."""

from alphalab.analytics.attribution import FACTOR_NAMES, factor_attribution
from alphalab.analytics.factor_research import evaluate_factor
from alphalab.analytics.metrics import PerformanceMetrics
from alphalab.analytics.regime_diagnostics import (
    RegimeMetrics,
    SurvivorshipDelta,
    survivorship_delta,
    volatility_regime_report,
)
from alphalab.analytics.replication import audit_annual_return_table
from alphalab.analytics.robustness import (
    RobustnessThresholds,
    equal_weight_benchmark,
    robustness_report,
)
from alphalab.analytics.technical_evidence import (
    TechnicalMetadata,
    render_technical_evidence,
    technical_evidence,
)
from alphalab.analytics.walk_forward_ml import (
    CrossSectionalEstimator,
    ExpandingRidgeEstimator,
    LeakageCheckResult,
    WalkForwardConfig,
    WalkForwardResult,
    combine_walk_forward_ensemble,
    verify_no_lookahead_leakage,
    walk_forward_predict,
)

__all__ = [
    "CrossSectionalEstimator",
    "ExpandingRidgeEstimator",
    "FACTOR_NAMES",
    "LeakageCheckResult",
    "PerformanceMetrics",
    "RegimeMetrics",
    "RobustnessThresholds",
    "SurvivorshipDelta",
    "TechnicalMetadata",
    "WalkForwardConfig",
    "WalkForwardResult",
    "audit_annual_return_table",
    "combine_walk_forward_ensemble",
    "equal_weight_benchmark",
    "evaluate_factor",
    "factor_attribution",
    "robustness_report",
    "render_technical_evidence",
    "survivorship_delta",
    "technical_evidence",
    "verify_no_lookahead_leakage",
    "volatility_regime_report",
    "walk_forward_predict",
]
