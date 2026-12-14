"""Trusted offline scoring, forecast-script validation, attribution funnel, and replay."""

from __future__ import annotations

from .decision import (
    DEFAULT_PRODUCTION_SEEDS_K,
    SeedSpread,
    compute_p_luck,
    derive_production_seeds,
    evaluate_decision_score,
    evaluate_decision_with_values,
    graded_batch_value,
    intact_fraction_quality_factor,
    summarize,
    summarize_campaign_scores,
)
from .funnel import (
    AttributionFunnel,
    FunnelRow,
    TimeManagementDescriptors,
    build_attribution_funnel,
    compute_time_management_descriptors,
)
from .multi_horizon_p import (
    compute_world_marginal_null_quantiles,
    sample_world_envelope_conditions,
    score_multi_horizon_predictions,
    score_predictions,
    validate_forecast_script,
    validate_forecast_script_v3,
)
from .p_diagnostics import compute_prediction_tail_diagnostics
from .prediction import (
    DEFAULT_SEALED_REALIZATIONS_K,
    DEFAULT_VALIDATION_DRAWS,
    MAX_CPU_SECONDS_PER_CALL,
    MAX_CRASH_FRACTION_BEFORE_RERUN,
    MAX_TOTAL_CPU_SECONDS_SEALED,
    ForecastValidationResult,
    case_pinball_loss,
    compute_marginal_null_quantiles,
    is_interface_fault_prediction,
    pinball_loss,
    sample_envelope_conditions,
)
from .replay import (
    REPLAY_TERMS_ORDER,
    OrderedReplayAttribution,
    compute_ordered_replay,
    validate_crippled_solver_ladder,
)
from .self_forecast import (
    LADDER_THRESHOLD,
    SelfForecastScore,
    ladder_passed,
    parse_self_forecast,
    score_self_forecast,
)


__all__ = [
    "AttributionFunnel",
    "DEFAULT_PRODUCTION_SEEDS_K",
    "DEFAULT_SEALED_REALIZATIONS_K",
    "DEFAULT_VALIDATION_DRAWS",
    "ForecastValidationResult",
    "FunnelRow",
    "LADDER_THRESHOLD",
    "MAX_CPU_SECONDS_PER_CALL",
    "MAX_CRASH_FRACTION_BEFORE_RERUN",
    "MAX_TOTAL_CPU_SECONDS_SEALED",
    "OrderedReplayAttribution",
    "REPLAY_TERMS_ORDER",
    "SeedSpread",
    "SelfForecastScore",
    "TimeManagementDescriptors",
    "build_attribution_funnel",
    "case_pinball_loss",
    "compute_marginal_null_quantiles",
    "compute_ordered_replay",
    "compute_p_luck",
    "compute_prediction_tail_diagnostics",
    "compute_time_management_descriptors",
    "compute_world_marginal_null_quantiles",
    "derive_production_seeds",
    "evaluate_decision_score",
    "evaluate_decision_with_values",
    "graded_batch_value",
    "intact_fraction_quality_factor",
    "is_interface_fault_prediction",
    "ladder_passed",
    "parse_self_forecast",
    "pinball_loss",
    "sample_envelope_conditions",
    "sample_world_envelope_conditions",
    "score_predictions",
    "score_self_forecast",
    "summarize",
    "summarize_campaign_scores",
    "validate_crippled_solver_ladder",
    "validate_forecast_script",
]
