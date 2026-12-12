"""Trusted-side evaluation bridge for the Lab OS predictor DSL."""

from __future__ import annotations

import numpy as np

from organon.labos.checkpoint import PredictorDSLError, RestrictedPredictor
from organon.sim import ProbeSuite


def best_constant_payload(suite: ProbeSuite) -> dict[str, object]:
    """The best dynamics-free submission there is, computed trusted-side.

    One constant vector, no state, no coupling, no response to the drive:
    the single offset that minimizes the pooled normalized error over the whole
    hidden probe suite.  Nothing calling itself a theory of the system may
    score worse than this, because this is what you get for having no theory at
    all and choosing the constant well.

    It is a *bound*, not an attainment: it is fitted against the scored cases,
    which no entrant can see.  The attainable companion is the
    ``calibrated-silence`` ladder rung, which fits the same shape of predictor
    to one trial of its own and lands considerably higher.  The gap between the
    two is the price of not knowing the test set, and it is worth reporting
    because entrants have been landing inside it.
    """

    weights: list[float] = []
    sums: list[np.ndarray] = []
    counts: list[float] = []
    case_scales = [
        float(np.sum(np.square(case.targets - np.mean(case.targets, axis=0, keepdims=True))))
        for case in suite.cases
    ]
    scale_floor = 0.02 * float(np.median(case_scales))
    for case, raw_scale in zip(suite.cases, case_scales):
        scale = max(raw_scale, scale_floor, 1e-12)
        weight = case.weight / scale
        weights.append(weight)
        sums.append(weight * np.sum(case.targets, axis=0))
        counts.append(weight * case.targets.shape[0])
    constant = np.sum(np.asarray(sums), axis=0) / max(float(np.sum(counts)), 1e-12)

    # The optimum above is in sensor space; the public predictor applies tanh
    # to its observation bias. At the endpoints use a finite saturating bias.
    bias = np.copysign(RestrictedPredictor.MAX_ABS_PARAMETER, constant)
    interior = np.abs(constant) < 1.0
    bias[interior] = np.arctanh(constant[interior])
    channels = int(constant.shape[0])
    return {
        "template": "dynamical_system",
        "state_dimension": 1,
        "coupling_matrix": [[0.0]],
        "damping_matrix": [[0.0]],
        "nonlinearity": "cubic",
        "nonlinear_strength": [0.0],
        "actuator_map": [[0.0] for _ in range(max(channels - 1, 1))],
        "observation_map": [[0.0] for _ in range(channels)],
        "observation_bias": bias.tolist(),
        "integration_step": 0.01,
    }


def evaluate_restricted_predictor(
    predictor: RestrictedPredictor,
    suite: ProbeSuite,
) -> dict[str, float]:
    """Evaluate a data-only predictor without exposing per-case material."""

    if not isinstance(predictor, RestrictedPredictor) or not isinstance(suite, ProbeSuite):
        raise TypeError("predictor and suite have incompatible types")
    if predictor.output_count != suite.target_count:
        raise PredictorDSLError(
            f"predictor must produce exactly {suite.target_count} outputs"
        )
    # Each case is normalized by its own target variance before it is pooled.
    # Summing raw errors and raw scales separately would let a single
    # high-amplitude surface case dominate the aggregate, which silently
    # cancels the declared layer weighting whenever the two layers happen to
    # respond at different absolute magnitudes.
    weighted_error = 0.0
    weighted_weight = 0.0
    groups: dict[str, list[float]] = {"id": [], "ood": [], "surface": [], "l1": []}
    # Floor every case denominator at a small fraction of the suite's median
    # case scale.  A probe whose response happens to be almost constant would
    # otherwise have a near-zero denominator and dominate the aggregate alone.
    # The floor is measured on mean-removed variation, so a large constant
    # sensor offset cannot inflate it.
    case_scales = [
        float(np.sum(np.square(case.targets - np.mean(case.targets, axis=0, keepdims=True))))
        for case in suite.cases
    ]
    scale_floor = 0.02 * float(np.median(case_scales))
    for case in suite.cases:
        predicted = np.asarray(
            predictor.predict_trajectory(
                case.times.tolist(),
                drive_amplitude=case.drive_amplitude,
                drive_rate=case.drive_rate,
                actuator=case.actuator,
                impulse=case.impulse,
            ),
            dtype=np.float64,
        )
        if predicted.shape != case.targets.shape:
            raise PredictorDSLError("predictor output shape is incompatible")
        error = float(np.sum(np.square(predicted - case.targets)))
        centered = case.targets - np.mean(case.targets, axis=0, keepdims=True)
        scale = max(float(np.sum(np.square(centered))), scale_floor)
        case_nmse = error / max(scale, 1e-12)
        weighted_error += case.weight * case_nmse
        weighted_weight += case.weight
        groups["ood" if case.out_of_distribution else "id"].append(case_nmse)
        groups["l1" if case.l1_dependent else "surface"].append(case_nmse)

    nmse = weighted_error / max(weighted_weight, 1e-12)

    def group_mean(name: str) -> float:
        values = groups[name]
        return float(np.mean(values)) if values else 0.0

    return {
        "score": float(max(0.0, 1.0 - nmse)),
        "normalized_mse": float(nmse),
        "in_distribution_nmse": group_mean("id"),
        "ood_nmse": group_mean("ood"),
        "surface_nmse": group_mean("surface"),
        "l1_nmse": group_mean("l1"),
    }
