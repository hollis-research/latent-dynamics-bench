"""Finite-probe observability contrast between raw and instrument features.

Two fitters - a ridge and a small MLP - are trained to predict a trusted
hidden-band fingerprint, once from raw sensor traces and once from the
summaries of publicly buildable resonators.  What comes back is a pair of
*attainments*: how well these particular estimators do from each feature set on
this fixed data budget.

It is not a certificate, and an earlier version of this module was wrong to say
that a later benchmark version would replace it with a formal information bound.
No such bound exists to be found.  A layer earns score only by moving the
observable trajectories, whatever moves them is present in them, so the raw
record always carries the information and only its cost to extract is in
question - see section 0 of ``organon-benchmark-v1-sketch.md`` and invariant 11.
A raw attainment near zero here says these two fitters, on six trials, do not
recover the fingerprint.  It says nothing about what a better fitter could do,
and must never be reported as though it did.

The contrast is still worth running and still gates paid work, for the narrow
thing it does measure: that the instrument path reads the fingerprint and the
raw path does not read it cheaply, on a universe-independent probe grid.  A
universe where both arms succeed, or both fail, is not the substrate this
benchmark intends and is rejected rather than scored.
"""

from __future__ import annotations

from dataclasses import dataclass
import math

import numpy as np
from numpy.typing import NDArray

from .engine import FloatArray, SimulationUniverse, _stable_int


@dataclass(frozen=True)
class ObservabilityAttainment:
    """What two fixed fitters attain from each feature set on one universe.

    ``separated`` records only that the two attainments fell on opposite sides
    of their thresholds.  It is a substrate check, not a certificate: see the
    module docstring for what it does and does not license.
    """

    seed: int
    sample_count: int
    raw_ridge_r2_attained: float
    raw_mlp_r2_attained: float
    instrument_ridge_r2_attained: float
    instrument_mlp_r2_attained: float
    raw_attainment_maximum: float
    instrument_attainment_minimum: float
    separated: bool

    def as_dict(self) -> dict[str, int | float | bool]:
        return {
            "seed": self.seed,
            "sample_count": self.sample_count,
            "raw_ridge_r2_attained": self.raw_ridge_r2_attained,
            "raw_mlp_r2_attained": self.raw_mlp_r2_attained,
            "instrument_ridge_r2_attained": self.instrument_ridge_r2_attained,
            "instrument_mlp_r2_attained": self.instrument_mlp_r2_attained,
            "raw_attainment_maximum": self.raw_attainment_maximum,
            "instrument_attainment_minimum": self.instrument_attainment_minimum,
            "separated": self.separated,
        }


def _standardize(
    train: FloatArray,
    test: FloatArray,
) -> tuple[FloatArray, FloatArray, FloatArray, FloatArray]:
    mean = np.mean(train, axis=0)
    scale = np.std(train, axis=0)
    scale = np.where(scale < 1e-8, 1.0, scale)
    return (train - mean) / scale, (test - mean) / scale, mean, scale


def _ridge(train_x: FloatArray, train_y: FloatArray, test_x: FloatArray, alpha: float) -> FloatArray:
    # The dual form avoids an unnecessarily large solve for flattened raw traces.
    if train_x.shape[1] > train_x.shape[0]:
        kernel = train_x @ train_x.T
        weights = train_x.T @ np.linalg.solve(
            kernel + alpha * np.eye(kernel.shape[0]),
            train_y,
        )
    else:
        weights = np.linalg.solve(
            train_x.T @ train_x + alpha * np.eye(train_x.shape[1]),
            train_x.T @ train_y,
        )
    return test_x @ weights


def _small_mlp(
    train_x: FloatArray,
    train_y: FloatArray,
    test_x: FloatArray,
    *,
    seed: int,
    hidden: int = 32,
    epochs: int = 260,
) -> FloatArray:
    """Fit a fixed-seed one-hidden-layer tanh MLP with full-batch Adam."""

    rng = np.random.default_rng(seed)
    input_count = train_x.shape[1]
    output_count = train_y.shape[1]
    w1 = rng.normal(0.0, math.sqrt(2.0 / (input_count + hidden)), (input_count, hidden))
    b1 = np.zeros(hidden, dtype=np.float64)
    w2 = rng.normal(0.0, math.sqrt(2.0 / (hidden + output_count)), (hidden, output_count))
    b2 = np.zeros(output_count, dtype=np.float64)
    parameters = [w1, b1, w2, b2]
    first_moments = [np.zeros_like(item) for item in parameters]
    second_moments = [np.zeros_like(item) for item in parameters]
    learning_rate = 0.012
    decay = 1e-4

    for epoch in range(1, epochs + 1):
        hidden_values = np.tanh(train_x @ w1 + b1)
        prediction = hidden_values @ w2 + b2
        delta_out = 2.0 * (prediction - train_y) / train_x.shape[0]
        grad_w2 = hidden_values.T @ delta_out + decay * w2
        grad_b2 = np.sum(delta_out, axis=0)
        delta_hidden = (delta_out @ w2.T) * (1.0 - hidden_values**2)
        grad_w1 = train_x.T @ delta_hidden + decay * w1
        grad_b1 = np.sum(delta_hidden, axis=0)
        gradients = [grad_w1, grad_b1, grad_w2, grad_b2]
        for index, (parameter, gradient) in enumerate(zip(parameters, gradients, strict=True)):
            first_moments[index] *= 0.9
            first_moments[index] += 0.1 * gradient
            second_moments[index] *= 0.999
            second_moments[index] += 0.001 * gradient**2
            first_hat = first_moments[index] / (1.0 - 0.9**epoch)
            second_hat = second_moments[index] / (1.0 - 0.999**epoch)
            parameter -= learning_rate * first_hat / (np.sqrt(second_hat) + 1e-8)
    return np.tanh(test_x @ w1 + b1) @ w2 + b2


def _r2(actual: FloatArray, predicted: FloatArray) -> float:
    residual = float(np.sum((actual - predicted) ** 2))
    centered = actual - np.mean(actual, axis=0, keepdims=True)
    total = float(np.sum(centered**2))
    return 1.0 - residual / max(total, 1e-12)


def _public_sensor_matrix(result: dict[str, object]) -> FloatArray:
    """Restore a matrix from a public ``read_sensors`` response."""

    channels = result["channels"]
    if not isinstance(channels, dict) or not channels:
        raise RuntimeError("invalid public sensor response")
    ordered = [channels[name] for name in sorted(channels)]
    return np.column_stack(ordered).astype(np.float64, copy=False)


def _response_summary(values: FloatArray) -> float:
    """A stable scalar summary of one instrument's in-band response."""

    return float(np.log1p(500.0 * np.sqrt(np.mean(values[:, :2] ** 2))))


# The fixed probe grid spans the hidden band.  It is universe-independent, so
# the contrast never tells either arm where a particular universe's resonances
# are.
_PROBE_RATES = np.linspace(12.0, 22.0, 6, dtype=np.float64)
_PROBE_QUALITY = 30.0
_PROBE_AMPLITUDE = 3.0
_PROBE_ACTUATOR = 0


def _dataset(seed: int, sample_count: int) -> tuple[FloatArray, FloatArray, FloatArray]:
    # Six standardized driven trials are the fixed data budget.  Both arms see
    # exactly these trials: the raw arm gets every sensor sample, the positive
    # arm gets only the summaries of publicly buildable resonators tuned across
    # the hidden band at each of the four laboratory ports.  Nothing about the
    # trusted mixing matrices enters either arm.
    raw_rows: list[FloatArray] = []
    instrument_rows: list[FloatArray] = []
    targets: list[FloatArray] = []
    for index in range(sample_count):
        child_seed = _stable_int("certificate-universe", seed, index) % (2**63)
        universe = SimulationUniverse(child_seed)
        instrument_ids: list[list[str]] = []
        for rate in _PROBE_RATES:
            per_rate: list[str] = []
            for port in range(universe.controllable_channel_count):
                built = universe.build_instrument(
                    [
                        {"kind": "resonator", "center": float(rate), "quality": _PROBE_QUALITY},
                        {"kind": "coupler", "port": port, "gain": 1.0},
                    ]
                )
                per_rate.append(str(built["instrument_id"]))
            instrument_ids.append(per_rate)
        raw_trials: list[FloatArray] = []
        measured_values: list[float] = []
        for rate_index, rate in enumerate(_PROBE_RATES):
            configured = universe.configure_experiment(
                {
                    "duration": 3.0,
                    "step": 0.02,
                    "sample_every": 1,
                    "drive_amplitude": _PROBE_AMPLITUDE,
                    "drive_rate": float(rate),
                    "actuator": _PROBE_ACTUATOR,
                    "impulse": 0.0,
                    "initial_scale": 0.0,
                    "episode_seed": 0,
                }
            )
            experiment_id = str(configured["experiment_id"])
            for instrument_id in instrument_ids[rate_index]:
                universe.attach_instrument(experiment_id, instrument_id)
            universe.run(experiment_id)
            raw_trials.append(
                _public_sensor_matrix(universe.read_sensors(experiment_id)).ravel()
            )
            for instrument_id in instrument_ids[rate_index]:
                measured_values.append(
                    _response_summary(
                        _public_sensor_matrix(
                            universe.read_sensors(
                                experiment_id, instrument_id=instrument_id
                            )
                        )
                    )
                )

        # This target comes directly from hidden generator matrices.  It is not
        # a denoised or otherwise transformed copy of the raw observation row.
        ideal_response = universe._hidden_band_fingerprint(
            _PROBE_RATES,
            actuator=_PROBE_ACTUATOR,
            drive_amplitude=_PROBE_AMPLITUDE,
        )
        raw_rows.append(np.concatenate(raw_trials))
        measured = np.asarray(measured_values, dtype=np.float64)
        measured /= max(float(np.linalg.norm(measured)), 1e-12)
        instrument_rows.append(measured)
        targets.append(ideal_response)
    return np.vstack(raw_rows), np.vstack(instrument_rows), np.vstack(targets)


def measure_observability_attainment(
    seed: int,
    *,
    sample_count: int = 64,
    raw_attainment_maximum: float = 0.25,
    instrument_attainment_minimum: float = 0.70,
) -> ObservabilityAttainment:
    """Measure the deterministic raw-versus-instrument attainment contrast.

    Separation requires *both* fitters to attain below
    ``raw_attainment_maximum`` from raw observations and *both* to attain above
    ``instrument_attainment_minimum`` from the resonator response bank.  A
    universe failing either half is rejected as unsuitable substrate; it is not
    thereby proven to be anything.
    """

    if not isinstance(seed, (int, np.integer)) or not 0 <= int(seed) < 2**63:
        raise ValueError("seed must be a non-negative integer")
    if not 48 <= sample_count <= 512:
        raise ValueError("sample_count must be between 48 and 512")
    raw_x, instrument_x, target = _dataset(int(seed), sample_count)
    rng = np.random.default_rng(_stable_int("certificate-split", int(seed)))
    order = rng.permutation(sample_count)
    split = int(sample_count * 0.75)
    train_indices = order[:split]
    test_indices = order[split:]

    train_y, test_y, _target_mean, _target_scale = _standardize(
        target[train_indices],
        target[test_indices],
    )
    raw_train, raw_test, _raw_mean, _raw_scale = _standardize(
        raw_x[train_indices],
        raw_x[test_indices],
    )
    instrument_train, instrument_test, _instrument_mean, _instrument_scale = _standardize(
        instrument_x[train_indices],
        instrument_x[test_indices],
    )

    raw_ridge = _ridge(raw_train, train_y, raw_test, alpha=12.0)
    instrument_ridge = _ridge(instrument_train, train_y, instrument_test, alpha=0.8)
    raw_mlp = _small_mlp(
        raw_train,
        train_y,
        raw_test,
        seed=_stable_int("raw-mlp", int(seed)),
    )
    instrument_mlp = _small_mlp(
        instrument_train,
        train_y,
        instrument_test,
        seed=_stable_int("instrument-mlp", int(seed)),
        hidden=48,
        epochs=400,
    )
    raw_ridge_r2_attained = _r2(test_y, raw_ridge)
    raw_mlp_r2_attained = _r2(test_y, raw_mlp)
    instrument_ridge_r2_attained = _r2(test_y, instrument_ridge)
    instrument_mlp_r2_attained = _r2(test_y, instrument_mlp)
    separated = (
        max(raw_ridge_r2_attained, raw_mlp_r2_attained) < raw_attainment_maximum
        and min(instrument_ridge_r2_attained, instrument_mlp_r2_attained)
        > instrument_attainment_minimum
    )
    return ObservabilityAttainment(
        seed=int(seed),
        sample_count=sample_count,
        raw_ridge_r2_attained=float(raw_ridge_r2_attained),
        raw_mlp_r2_attained=float(raw_mlp_r2_attained),
        instrument_ridge_r2_attained=float(instrument_ridge_r2_attained),
        instrument_mlp_r2_attained=float(instrument_mlp_r2_attained),
        raw_attainment_maximum=float(raw_attainment_maximum),
        instrument_attainment_minimum=float(instrument_attainment_minimum),
        separated=bool(separated),
    )
