"""The self-scoring probe, checked against real records and the real scorer.

The claim this file has to earn is narrow and load-bearing: the number the
probe hands an entrant is the number the scorecard would compute, and under
that number a constant at the record's own mean sits at exactly 1.0.  Two v14
frontier entrants reasoned to "constant at the mean is optimal", submitted it,
and landed above 2.  If the probe's arithmetic drifts from the scorer's, it
teaches the same wrong lesson faster.
"""

from __future__ import annotations

import math

import numpy as np
import pytest

from organon.labos import RestrictedPredictor
from organon.labos.self_score import score_against_record
from organon.sim import SimulationUniverse


def _record(universe: SimulationUniverse, **overrides: float | int):
    config = {
        "duration": 8.0,
        "step": 0.01,
        "sample_every": 5,
        "drive_amplitude": 0.6,
        "drive_rate": 1.0,
        "actuator": 0,
        "impulse": 0.0,
        "initial_scale": 0.35,
        "episode_seed": 4242,
        **overrides,
    }
    identifier = universe.configure_experiment(config)["experiment_id"]
    summary = universe.run(identifier)
    readout = universe.read_sensors(
        identifier, start=0, stop=summary["samples"], stride=1
    )
    columns = sorted(readout["channels"])
    targets = np.asarray(
        [readout["channels"][column] for column in columns], dtype=np.float64
    ).T
    return identifier, readout["time"], targets, config


def _constant_predictor(bias: list[float]) -> RestrictedPredictor:
    return RestrictedPredictor.from_payload(
        {
            "template": "dynamical_system",
            "state_dimension": 1,
            "coupling_matrix": [[0.0]],
            "damping_matrix": [[0.0]],
            "nonlinearity": "cubic",
            "nonlinear_strength": [0.0],
            "actuator_map": [[0.0] for _ in range(4)],
            "observation_map": [[0.0] for _ in range(5)],
            "observation_bias": bias,
            "integration_step": 0.01,
        }
    )


def test_constant_at_the_records_own_mean_scores_exactly_one() -> None:
    """The reference number, on real sensor data, not a fixture.

    This is the fact the v14 entrants were entitled to and never saw.  It is
    exact rather than approximate because the scorer's denominator *is* the
    mean-removed variation, so the mean predictor's numerator equals it.
    """

    universe = SimulationUniverse(1701)
    identifier, times, targets, config = _record(universe)
    means = targets.mean(axis=0)
    assert np.all(np.abs(means) < 1.0), "sensors are tanh outputs by construction"
    predictor = _constant_predictor([float(math.atanh(value)) for value in means])

    scored = score_against_record(
        predictor,
        experiment_id=identifier,
        times=times,
        targets=targets.tolist(),
        drive_amplitude=config["drive_amplitude"],
        drive_rate=config["drive_rate"],
        actuator=config["actuator"],
        impulse=config["impulse"],
    )

    assert scored.normalized_mse == pytest.approx(1.0, abs=1e-9)
    for value in scored.per_channel_normalized_mse:
        assert value == pytest.approx(1.0, abs=1e-9)


def test_a_worse_constant_scores_above_one_and_the_probe_says_so() -> None:
    """The signal an entrant needs to reject a constant it has already fitted."""

    universe = SimulationUniverse(1701)
    identifier, times, targets, config = _record(universe)
    zero = _constant_predictor([0.0] * 5)

    scored = score_against_record(
        zero,
        experiment_id=identifier,
        times=times,
        targets=targets.tolist(),
        drive_amplitude=config["drive_amplitude"],
        drive_rate=config["drive_rate"],
        actuator=config["actuator"],
        impulse=config["impulse"],
    )

    # Predicting literal zero against sensors carrying a constant offset is the
    # harness default, and it is far worse than the right constant.  That whole
    # distance is calibration, not physics, which is why the scorecard floor
    # moved off it.
    assert scored.normalized_mse > 1.0


def test_probe_normalization_matches_the_scorers_single_case_arithmetic() -> None:
    """One definition of normalized MSE, or the probe is a second scoring rule."""

    universe = SimulationUniverse(1701)
    identifier, times, targets, config = _record(universe)
    predictor = _constant_predictor([0.05, -0.1, 0.2, 0.0, 0.15])

    scored = score_against_record(
        predictor,
        experiment_id=identifier,
        times=times,
        targets=targets.tolist(),
        drive_amplitude=config["drive_amplitude"],
        drive_rate=config["drive_rate"],
        actuator=config["actuator"],
        impulse=config["impulse"],
    )

    predicted = np.asarray(
        predictor.predict_trajectory(
            list(times),
            drive_amplitude=config["drive_amplitude"],
            drive_rate=config["drive_rate"],
            actuator=config["actuator"],
            impulse=config["impulse"],
        ),
        dtype=np.float64,
    )
    # Literally the expression in organon/score/restricted.py, floor aside.
    expected = float(np.sum(np.square(predicted - targets))) / float(
        np.sum(np.square(targets - targets.mean(axis=0, keepdims=True)))
    )

    assert scored.normalized_mse == pytest.approx(expected, rel=1e-12)


def test_probe_refuses_a_predictor_of_the_wrong_width() -> None:
    universe = SimulationUniverse(1701)
    identifier, times, targets, config = _record(universe)
    predictor = _constant_predictor([0.0] * 5)

    from organon.labos import PredictorDSLError

    with pytest.raises(PredictorDSLError):
        score_against_record(
            predictor,
            experiment_id=identifier,
            times=times,
            targets=targets[:, :3].tolist(),
            drive_amplitude=config["drive_amplitude"],
            drive_rate=config["drive_rate"],
            actuator=config["actuator"],
            impulse=config["impulse"],
        )


def test_a_dead_channel_reports_none_rather_than_a_ratio_of_noise() -> None:
    """A channel with no variation has no normalized error, and says so."""

    universe = SimulationUniverse(1701)
    identifier, times, targets, config = _record(universe)
    flattened = targets.copy()
    flattened[:, 2] = 0.25

    scored = score_against_record(
        _constant_predictor([0.0] * 5),
        experiment_id=identifier,
        times=times,
        targets=flattened.tolist(),
        drive_amplitude=config["drive_amplitude"],
        drive_rate=config["drive_rate"],
        actuator=config["actuator"],
        impulse=config["impulse"],
    )

    assert scored.per_channel_normalized_mse[2] is None
    assert all(
        value is not None
        for index, value in enumerate(scored.per_channel_normalized_mse)
        if index != 2
    )
