"""Deterministic non-model controls for ORGANON campaigns."""

from .random_experimenter import (
    RandomExperimenterResult,
    run_random_experimenter_baseline,
)
from .calibration_ladder import (
    CalibrationLadderResult,
    CalibrationRung,
    run_calibration_ladder,
)
from .band_search import BandSearchResult, search_hidden_band
from .oracle_scientist import (
    OracleScientistResult,
    fit_calibrated_silence_predictor,
    fit_drive_sweep_dynamical_predictor,
    fit_instrument_only_static_predictor,
    fit_naive_raw_dynamical_predictor,
    fit_public_dynamical_predictor,
)

__all__ = [
    "BandSearchResult",
    "CalibrationLadderResult",
    "CalibrationRung",
    "OracleScientistResult",
    "RandomExperimenterResult",
    "fit_calibrated_silence_predictor",
    "fit_drive_sweep_dynamical_predictor",
    "fit_instrument_only_static_predictor",
    "fit_naive_raw_dynamical_predictor",
    "fit_public_dynamical_predictor",
    "run_calibration_ladder",
    "run_random_experimenter_baseline",
    "search_hidden_band",
]
