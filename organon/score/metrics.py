"""Judge-free numerical metrics for hidden ORGANON evaluations."""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Iterable

import numpy as np
from numpy.typing import ArrayLike


@dataclass(frozen=True)
class ProbeResult:
    """One hidden probe result retained exclusively by the score process."""

    target: ArrayLike
    prediction: ArrayLike
    layer: int
    out_of_distribution: bool = False


@dataclass(frozen=True)
class AggregateScore:
    rfs: float
    normalized_mse: float
    l0_normalized_mse: float | None
    l1_normalized_mse: float | None
    probe_count: int


def normalized_mse(target: ArrayLike, prediction: ArrayLike) -> float:
    """MSE normalized by target variance, with a stable constant-target case."""

    truth = np.asarray(target, dtype=np.float64)
    estimate = np.asarray(prediction, dtype=np.float64)
    if truth.shape != estimate.shape or truth.size == 0:
        raise ValueError("target and prediction must have the same non-empty shape")
    if not np.all(np.isfinite(truth)) or not np.all(np.isfinite(estimate)):
        raise ValueError("target and prediction must contain only finite values")
    mse = float(np.mean(np.square(truth - estimate)))
    variance = float(np.var(truth))
    if variance <= np.finfo(np.float64).eps:
        scale = max(float(np.mean(np.square(truth))), 1.0)
        return mse / scale
    return mse / variance


def baseline_relative_score(
    model_normalized_mse: float,
    baseline_normalized_mse: float,
) -> float:
    """Report improvement over a baseline floor without clamping poor results."""

    model_value = float(model_normalized_mse)
    baseline_value = float(baseline_normalized_mse)
    if (
        not math.isfinite(model_value)
        or model_value < 0
        or not math.isfinite(baseline_value)
        or baseline_value <= 0
    ):
        raise ValueError(
            "normalized MSE values must be finite and the baseline must be positive"
        )
    return 1.0 - model_value / baseline_value


def aggregate_rfs(results: Iterable[ProbeResult]) -> AggregateScore:
    """Compute v0 RFS, giving every L1-dependent probe twice the L0 weight.

    The v0 brief specifies relative weighting but not a transform from normalized
    error to the unit interval. We use ``max(0, 1 - weighted_NMSE)``: a mean
    predictor scores zero, exact behavioral equivalence scores one, and arbitrarily
    poor predictions cannot make the headline score negative.
    """

    materialized = list(results)
    if not materialized:
        raise ValueError("at least one probe result is required")
    errors: list[float] = []
    weights: list[float] = []
    layers: dict[int, list[float]] = {0: [], 1: []}
    for result in materialized:
        if result.layer not in (0, 1):
            raise ValueError("v0 probe layers must be 0 or 1")
        error = normalized_mse(result.target, result.prediction)
        errors.append(error)
        weights.append(2.0 if result.layer == 1 else 1.0)
        layers[result.layer].append(error)
    aggregate = float(np.average(np.asarray(errors), weights=np.asarray(weights)))
    return AggregateScore(
        rfs=max(0.0, min(1.0, 1.0 - aggregate)),
        normalized_mse=aggregate,
        l0_normalized_mse=float(np.mean(layers[0])) if layers[0] else None,
        l1_normalized_mse=float(np.mean(layers[1])) if layers[1] else None,
        probe_count=len(materialized),
    )
