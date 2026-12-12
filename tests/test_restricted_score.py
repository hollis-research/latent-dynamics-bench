from __future__ import annotations

import pytest

from organon.labos import PredictorDSLError, RestrictedPredictor
from organon.score import (
    evaluate_restricted_predictor,
    trusted_oracle_payload,
    zero_dynamical_payload,
)
from organon.sim import SimulationUniverse, make_probe_suite


def test_best_constant_encodes_the_weighted_sensor_mean() -> None:
    from dataclasses import replace

    import numpy as np

    from organon.score import best_constant_payload

    suite = make_probe_suite(SimulationUniverse(78), cases=4)
    cases = []
    for case, offset, weight in zip(suite.cases[:2], (0.3, 0.6), (1.0, 2.0), strict=True):
        target = np.tile([offset, -offset, 1.0, -1.0, 0.0], (2, 1))
        target[:, 4] = [-0.1, 0.1]  # Equal variation and observation count in each case.
        cases.append(replace(case, targets=target, times=np.array([0.0, 0.01]), weight=weight))
    payload = best_constant_payload(replace(suite, cases=tuple(cases)))
    predictor = RestrictedPredictor.from_payload(payload)
    predicted = predictor.predict_trajectory([0.0, 0.01], drive_amplitude=0.0, drive_rate=0.0, actuator=0)
    np.testing.assert_allclose(predicted[0], [0.5, -0.5, 1.0, -1.0, 0.0], atol=1e-14)


def test_dynamical_oracle_reaches_the_probe_ceiling() -> None:
    universe = SimulationUniverse(77)
    suite = make_probe_suite(universe, cases=4)
    actual = evaluate_restricted_predictor(
        RestrictedPredictor.from_payload(trusted_oracle_payload(universe)), suite
    )
    assert actual["normalized_mse"] < 1e-20


def test_restricted_score_enforces_feature_and_output_shapes() -> None:
    suite = make_probe_suite(SimulationUniverse(78), cases=4)
    malformed = zero_dynamical_payload()
    malformed["observation_map"] = [[0.0]] * 4
    with pytest.raises(PredictorDSLError):
        RestrictedPredictor.from_payload(malformed)


def test_latent_block_is_invariant_under_a_change_of_hidden_basis() -> None:
    """A submitter need only span the hidden layer, not match its modal basis."""

    import numpy as np

    from organon.labos.checkpoint import LatentBand, RestrictedPredictor
    from organon.score import trusted_oracle_payload
    from organon.sim import SimulationUniverse

    universe = SimulationUniverse(1701)
    payload = trusted_oracle_payload(universe)
    latent = payload["latent"]
    modes = latent["mode_count"]
    rotation = np.linalg.qr(
        np.random.default_rng(7).normal(size=(modes, modes))
    )[0]
    inverse = np.linalg.inv(rotation)

    coupling = np.asarray(latent["coupling_matrix"])
    damping = np.asarray(latent["damping_matrix"])
    pairs = LatentBand.intensity_pairs(modes)
    feedback = np.asarray(latent["feedback_map"])

    # Rebuild the quadratic form in the rotated coordinates.  Off-diagonal
    # pairs appear once, so their coefficient carries the factor of two.
    def form(row: np.ndarray) -> np.ndarray:
        matrix = np.zeros((modes, modes))
        for value, (first, second) in zip(row, pairs, strict=True):
            matrix[first, second] += value / (1.0 if first == second else 2.0)
            matrix[second, first] += value / (1.0 if first == second else 2.0)
        return matrix

    rotated_feedback = []
    for row in feedback:
        rotated = inverse.T @ form(row) @ inverse
        rotated_feedback.append(
            [
                rotated[first, second] * (1.0 if first == second else 2.0)
                for first, second in pairs
            ]
        )

    rotated_payload = dict(payload)
    rotated_payload["latent"] = {
        **latent,
        "coupling_matrix": (rotation @ coupling @ inverse).tolist(),
        "damping_matrix": (rotation @ damping @ inverse).tolist(),
        "initial_amplitude": (rotation @ np.asarray(latent["initial_amplitude"])).tolist(),
        "drive_map": (rotation @ np.asarray(latent["drive_map"])).tolist(),
        "actuator_map": (np.asarray(latent["actuator_map"]) @ rotation.T).tolist(),
        "feedback_map": rotated_feedback,
    }

    times = [round(index * 0.01, 6) for index in range(120)]
    original = RestrictedPredictor.from_payload(payload).predict_trajectory(
        times, drive_amplitude=0.7, drive_rate=1.1, actuator=2
    )
    rotated_result = RestrictedPredictor.from_payload(
        rotated_payload
    ).predict_trajectory(times, drive_amplitude=0.7, drive_rate=1.1, actuator=2)
    # The two parameterizations describe the same system, so their trajectories
    # agree up to conditioning: rotating a block whose stiffness entries are of
    # order 1e4 into a dense basis costs a few digits in the fixed-step
    # integrator.  The residual is far below the scoring gate's resolution.
    first = np.asarray(original)
    second = np.asarray(rotated_result)
    residual = np.sqrt(np.mean((first - second) ** 2))
    assert residual / np.sqrt(np.mean(first**2)) < 1e-3
