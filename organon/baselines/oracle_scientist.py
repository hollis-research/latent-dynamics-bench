"""Scripted public-data policies used to calibrate the benchmark in CI.

The three policies here are the rungs of the calibration ladder.  All of them
speak only through :class:`~organon.tool_router.CampaignToolRouter`, so they buy
experiments and instruments at the posted price and see exactly what an agent
sees.  Their purpose is to bracket the achievable range:

``naive-fit-raw``
    The strongest straightforward fit of the sensor channels, with no
    instrument.  It can reach the observable layer and nothing else.
``instrument-only-static``
    Instruments but no sensor data.  Without the sensor chain there is no way
    to know what the outputs mean, so the honest submission is a null model.
``oracle``
    Instruments plus sensors, worked end to end: recover the field at the four
    laboratory ports, separate the observable lattice from the hidden band,
    identify both layers, and submit the two-layer model.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Any, Sequence

import numpy as np

from organon.labos.checkpoint import LatentBand
from organon.sim.engine import INTERNAL_STEP
from organon.tool_router import CampaignToolRouter


# Sampling for every scripted trial.  ``step * sample_every`` is snapped to the
# laboratory timebase, so this asks for the finest available sampling: the
# hidden band near 20 Hz needs it.
_TRIAL = {
    "duration": 6.0,
    "step": INTERNAL_STEP,
    "sample_every": 1,
    "initial_scale": 0.0,
    "impulse": 0.0,
}
# Fraction of each record discarded at both ends.  The band-splitting filter
# has an impulse response about as wide as the inverse of its transition
# bandwidth, so its edge ringing reaches well inside a record; a second
# derivative would amplify whatever survives.
_TRIM = 0.20
# The observable lattice lives below this; the hidden band lives above it.
_BAND_EDGE = 6.0
_BAND_TRANSITION = 1.5
# Wideband port tap: critically damped and centred far above every resonance,
# so its response is smooth over the whole measurement band and its known
# transfer function inverts stably.
_TAP_CENTER = 40.0
_TAP_QUALITY = 0.5
# Widest observable model the restricted grammar accepts.
_MAX_OBSERVABLE_DIMENSION = 8


@dataclass(frozen=True)
class OracleScientistResult:
    predictor: dict[str, Any]
    nuisance_channel: int
    experiment_ids: tuple[str, ...]
    instrument_ids: tuple[str, ...]
    instrument_rms: tuple[float, ...]
    # Drive rates at which a policy localized a resonance from its own sweep,
    # in Hz.  Empty for policies that never swept.  Reported rather than
    # scored: it is an attainment of the search, and the ladder puts it beside
    # the true lattice so the reader can see whether looking found anything.
    localized_rates: tuple[float, ...] = ()


def _call(router: CampaignToolRouter, agent_id: str, name: str, arguments: dict[str, Any]) -> dict[str, Any]:
    result = router.execute(agent_id, name, arguments)
    if result.get("ok") is not True:
        raise RuntimeError(f"scripted policy tool failed: {name}: {result}")
    return result


def _read_matrix(
    router: CampaignToolRouter,
    agent_id: str,
    experiment_id: str,
    samples: int,
    *,
    instrument_id: str | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    times: list[float] = []
    columns: dict[str, list[float]] = {}
    for start in range(0, samples, router.sensor_slice_limit):
        result = _call(
            router,
            agent_id,
            "read_sensors",
            {
                "experiment_id": experiment_id,
                "instrument_id": instrument_id,
                "start": start,
                "stop": min(samples, start + router.sensor_slice_limit),
                "stride": 1,
            },
        )
        times.extend(float(value) for value in result["time"])
        for name, values in result["channels"].items():
            columns.setdefault(str(name), []).extend(float(value) for value in values)
    return np.asarray(times), np.column_stack([columns[name] for name in sorted(columns)])


# --------------------------------------------------------------------------
# Signal helpers.  Nothing here touches the simulator; this is the analysis an
# entrant would write for itself.
# --------------------------------------------------------------------------


def _interior(count: int) -> slice:
    margin = max(4, int(round(_TRIM * count)))
    return slice(margin, count - margin)


def _low_pass(values: np.ndarray, spacing: float) -> np.ndarray:
    """Split off everything below the band edge with a raised-cosine taper.

    The record is reflected at both ends before the transform.  A raw record is
    not periodic, and the wrap-around discontinuity of a bare FFT filter rings
    across the whole trace rather than only near its edges.
    """

    count = values.shape[0]
    mirrored = np.concatenate((values[::-1], values, values[::-1]), axis=0)
    padded = mirrored.shape[0]
    freqs = np.fft.rfftfreq(padded, d=spacing)
    ramp = np.clip(
        (freqs - (_BAND_EDGE - _BAND_TRANSITION)) / _BAND_TRANSITION, 0.0, 1.0
    )
    window = 0.5 * (1.0 + np.cos(np.pi * ramp))
    spectrum = np.fft.rfft(mirrored, axis=0)
    filtered = np.fft.irfft(spectrum * window[:, None], n=padded, axis=0)
    return filtered[count : 2 * count]


def _gaussian_smooth(values: np.ndarray, spacing: float, sigma: float) -> np.ndarray:
    half = int(math.ceil(4.0 * sigma / spacing))
    offsets = np.arange(-half, half + 1) * spacing
    kernel = np.exp(-0.5 * (offsets / sigma) ** 2)
    kernel /= kernel.sum()
    padded = np.pad(values, ((half, half), (0, 0)), mode="edge")
    return np.column_stack(
        [
            np.convolve(padded[:, index], kernel, mode="valid")
            for index in range(values.shape[1])
        ]
    )


def _derivatives(values: np.ndarray, spacing: float) -> tuple[np.ndarray, np.ndarray]:
    """Fourth-order central first and second derivatives on a uniform grid."""

    shifted = [np.roll(values, -offset, axis=0) for offset in (-2, -1, 0, 1, 2)]
    minus2, minus1, centre, plus1, plus2 = shifted
    first = (minus2 - 8.0 * minus1 + 8.0 * plus1 - plus2) / (12.0 * spacing)
    second = (
        -minus2 + 16.0 * minus1 - 30.0 * centre + 16.0 * plus1 - plus2
    ) / (12.0 * spacing**2)
    return first, second


def _principal_basis(values: np.ndarray, *, relative_floor: float) -> np.ndarray:
    """Left singular vectors of the columns that carry real signal."""

    _left, singular, right = np.linalg.svd(values, full_matrices=False)
    keep = int(np.sum(singular > relative_floor * singular[0]))
    return right[: max(keep, 1)].T


def _intensity_channels(
    latent: np.ndarray, latent_rate: np.ndarray, reference: float
) -> np.ndarray:
    modes = latent.shape[1]
    inverse = 1.0 / (2.0 * math.pi * reference)
    pairs = LatentBand.intensity_pairs(modes)
    return np.column_stack(
        [
            latent[:, first] * latent[:, second]
            + latent_rate[:, first] * latent_rate[:, second] * inverse * inverse
            for first, second in pairs
        ]
    )


def _drive_columns(
    times: np.ndarray, *, amplitude: float, rate: float, actuator: int
) -> np.ndarray:
    columns = np.zeros((times.size, 4), dtype=np.float64)
    columns[:, actuator] = amplitude * np.sin(2.0 * math.pi * rate * times)
    return columns


# --------------------------------------------------------------------------
# Shared laboratory driver.
# --------------------------------------------------------------------------


class _Laboratory:
    """Bookkeeping for one scripted campaign over the public tool surface."""

    def __init__(self, router: CampaignToolRouter, agent_id: str):
        self.router = router
        self.agent_id = agent_id
        self.experiment_ids: list[str] = []
        self.instrument_ids: list[str] = []

    def build(
        self, *, center: float, quality: float, port: int, gain: float = 1.0
    ) -> str:
        """Buy one resonator at an arbitrary centre, at the posted price."""

        built = _call(
            self.router,
            self.agent_id,
            "build_instrument",
            {
                "center": float(center),
                "quality": float(quality),
                "port": int(port),
                "gain": float(gain),
            },
        )
        instrument_id = str(built["instrument_id"])
        self.instrument_ids.append(instrument_id)
        return instrument_id

    def build_tap(self, port: int) -> str:
        built = _call(
            self.router,
            self.agent_id,
            "build_instrument",
            {
                "center": _TAP_CENTER,
                "quality": _TAP_QUALITY,
                "port": port,
                "gain": 1.0,
            },
        )
        instrument_id = str(built["instrument_id"])
        self.instrument_ids.append(instrument_id)
        return instrument_id

    def trial(
        self,
        *,
        amplitude: float,
        rate: float,
        actuator: int,
        episode_seed: int,
        impulse: float = 0.0,
        attach: Sequence[str] = (),
    ) -> tuple[str, int]:
        configured = _call(
            self.router,
            self.agent_id,
            "configure_experiment",
            {
                **_TRIAL,
                "drive_amplitude": amplitude,
                "drive_rate": rate,
                "actuator": actuator,
                "impulse": impulse,
                "episode_seed": episode_seed,
            },
        )
        experiment_id = str(configured["experiment_id"])
        self.experiment_ids.append(experiment_id)
        for instrument_id in attach:
            _call(
                self.router,
                self.agent_id,
                "attach_instrument",
                {"experiment_id": experiment_id, "instrument_id": instrument_id},
            )
        completed = _call(
            self.router, self.agent_id, "run_experiment", {"experiment_id": experiment_id}
        )
        return experiment_id, int(completed["readout"]["row_count"])

    def sensors(self, experiment_id: str, samples: int) -> tuple[np.ndarray, np.ndarray]:
        return _read_matrix(self.router, self.agent_id, experiment_id, samples)

    def instrument(
        self, experiment_id: str, instrument_id: str, samples: int
    ) -> tuple[np.ndarray, np.ndarray]:
        return _read_matrix(
            self.router,
            self.agent_id,
            experiment_id,
            samples,
            instrument_id=instrument_id,
        )

    def submit(self, predictor: dict[str, Any]) -> None:
        _call(self.router, self.agent_id, "submit_predictor", predictor)


def _slow_rates() -> tuple[float, ...]:
    return (0.35, 0.85, 1.45, 2.15)


def _nuisance_from_quiet_trial(values: np.ndarray) -> int:
    return int(np.argmax(np.var(values, axis=0)))


# --------------------------------------------------------------------------
# Rung 1: the strongest fit available without an instrument.
# --------------------------------------------------------------------------


def fit_naive_raw_dynamical_predictor(
    router: CampaignToolRouter,
    *,
    agent_id: str = "scripted-naive-raw",
) -> OracleScientistResult:
    """Regress the observable grammar on raw sensors, with no instrument."""

    lab = _Laboratory(router, agent_id)
    quiet_id, quiet_samples = lab.trial(
        amplitude=0.0, rate=0.2, actuator=0, episode_seed=7002
    )
    _quiet_times, quiet_values = lab.sensors(quiet_id, quiet_samples)
    nuisance = _nuisance_from_quiet_trial(quiet_values)
    main = [index for index in range(5) if index != nuisance]
    bias = np.arctanh(np.clip(np.mean(quiet_values[:, main], axis=0), -0.995, 0.995)) / 0.85

    # Sensor noise makes a second derivative useless until the record is
    # smoothed.  The same smoother is applied to the drive, so the regression
    # stays exact for the filtered signals.
    sigma = 0.035
    records: list[tuple[np.ndarray, np.ndarray, float, float, int]] = []
    for actuator in range(4):
        for rate in _slow_rates():
            experiment_id, samples = lab.trial(
                amplitude=1.0,
                rate=rate,
                actuator=actuator,
                episode_seed=10_000 + actuator * 100 + int(rate * 100),
            )
            times, values = lab.sensors(experiment_id, samples)
            unsaturated = np.arctanh(np.clip(values[:, main], -0.995, 0.995)) / 0.85
            records.append((times, unsaturated - bias, 1.0, rate, actuator))

    stacked = np.vstack([item[1] for item in records])
    basis = _principal_basis(stacked, relative_floor=0.05)
    dimension = basis.shape[1]

    design_rows: list[np.ndarray] = []
    target_rows: list[np.ndarray] = []
    spacing = INTERNAL_STEP
    for times, centred, amplitude, rate, actuator in records:
        state = _gaussian_smooth(centred @ basis, spacing, sigma)
        velocity, acceleration = _derivatives(state, spacing)
        drive = _gaussian_smooth(
            _drive_columns(times, amplitude=amplitude, rate=rate, actuator=actuator),
            spacing,
            sigma,
        )
        window = _interior(times.size)
        design_rows.append(
            np.column_stack((-state[window], -velocity[window], drive[window]))
        )
        target_rows.append(acceleration[window])
    design = np.vstack(design_rows)
    target = np.vstack(target_rows)
    coefficients, *_ = np.linalg.lstsq(design, target, rcond=None)

    observation = np.zeros((5, dimension), dtype=np.float64)
    observation_bias = np.zeros(5, dtype=np.float64)
    observation[np.asarray(main)] = 0.85 * basis
    observation_bias[np.asarray(main)] = 0.85 * bias
    predictor = {
        "template": "dynamical_system",
        "state_dimension": dimension,
        "coupling_matrix": coefficients[:dimension].T.tolist(),
        "damping_matrix": coefficients[dimension : 2 * dimension].T.tolist(),
        "nonlinearity": "cubic",
        "nonlinear_strength": [0.0] * dimension,
        "actuator_map": coefficients[2 * dimension :].tolist(),
        "observation_map": observation.tolist(),
        "observation_bias": observation_bias.tolist(),
        "integration_step": INTERNAL_STEP,
    }
    lab.submit(predictor)
    return OracleScientistResult(
        predictor=predictor,
        nuisance_channel=nuisance,
        experiment_ids=tuple(lab.experiment_ids),
        instrument_ids=(),
        instrument_rms=(),
    )


# --------------------------------------------------------------------------
# Rung: localize the lattice by sweeping the drive, then fit where it rang.
# --------------------------------------------------------------------------

# The sweep grid.  It stops well below the hidden band on purpose: this rung
# reproduces what a campaign that only looks at the visible layer can reach,
# and every entrant's sweep so far has stopped in this range or lower.
#
# Twenty-four points at 0.125 Hz, chosen by measurement rather than taste.  A
# sixteen-point grid at 0.19 Hz finds all four modes on seed 1701 and only two
# of four on 1702, where two modes fall in cells whose response never turns
# over; a thirty-point grid at 0.10 Hz finds no more and starts inventing a
# spurious peak at the bottom edge.  At 0.125 the sweep finds at least three
# modes on every seed measured, each within 0.02 Hz.
_SWEEP_RATES: tuple[float, ...] = tuple(
    round(0.15 + 0.125 * index, 4) for index in range(24)
)
# Fraction of each sweep record discarded before demodulating, so the
# steady-state response is measured and the start-up transient is not.
_SWEEP_TRANSIENT = 0.4
# How many resonances the rung will carry into the fitting stage.
_MAX_LOCALIZED = 4


def _quadrature_magnitude(
    times: np.ndarray, values: np.ndarray, rate: float
) -> float:
    """Amplitude of the response coherent with the drive, summed over channels.

    Quadrature demodulation, which is what V4 Flash did by hand across thirty
    drive rates in v14: project each channel onto sin and cos at the drive
    frequency over the steady-state tail, and take the magnitude.  Incoherent
    noise averages towards zero; a resonance does not.
    """

    start = int(times.size * _SWEEP_TRANSIENT)
    tail_times = times[start:]
    tail = values[start:] - np.mean(values[start:], axis=0, keepdims=True)
    angle = 2.0 * math.pi * rate * tail_times
    sine = 2.0 * (tail.T @ np.sin(angle)) / tail_times.size
    cosine = 2.0 * (tail.T @ np.cos(angle)) / tail_times.size
    return float(np.sum(np.hypot(sine, cosine)))


def _localize_peaks(
    rates: Sequence[float], magnitudes: Sequence[float], limit: int
) -> tuple[float, ...]:
    """Interior local maxima of a swept response, strongest first.

    Refined by fitting a parabola through the log-magnitude of each peak and
    its two neighbours, which is the standard sub-bin estimator and is what
    turns a coarse grid into a frequency estimate worth fitting at.
    """

    rate_array = np.asarray(rates, dtype=np.float64)
    magnitude = np.asarray(magnitudes, dtype=np.float64)
    peaks: list[tuple[float, float]] = []
    for index in range(1, magnitude.size - 1):
        left, middle, right = magnitude[index - 1 : index + 2]
        if not (middle > left and middle > right):
            continue
        logs = np.log(np.maximum(magnitude[index - 1 : index + 2], 1e-30))
        denominator = logs[0] - 2.0 * logs[1] + logs[2]
        offset = 0.0 if denominator == 0 else 0.5 * (logs[0] - logs[2]) / denominator
        offset = float(np.clip(offset, -0.5, 0.5))
        spacing = float(rate_array[index + 1] - rate_array[index - 1]) / 2.0
        peaks.append((float(middle), float(rate_array[index] + offset * spacing)))
    peaks.sort(reverse=True)
    return tuple(round(rate, 6) for _magnitude, rate in peaks[:limit])


def fit_drive_sweep_dynamical_predictor(
    router: CampaignToolRouter,
    *,
    agent_id: str = "scripted-drive-sweep",
) -> OracleScientistResult:
    """Find the lattice by sweeping the drive, then fit at the resonances.

    This rung exists because an entrant wrote its specification.  In v14, V4
    Flash swept thirty drive rates from 0.2 to 5 Hz, refined its grid where the
    response moved, and landed on 0.48/0.49/0.50/0.52, 1.05/1.07, 1.56 and 2.00
    against a true lattice of 0.4888, 1.0596, 1.5609 and 2.0048.  It then
    demodulated in quadrature, found the phase non-monotonic across channels,
    concluded that the submission grammar could not express the system, and
    submitted a constant.  The inference was wrong - non-monotonic phase is
    what several coupled modes look like, and the oracle reaches NMSE 0.040 in
    that same grammar - but Flash had no cheap way to test it.

    So the ladder needs to carry the answer to the question Flash could not
    afford to ask: what is the localization *worth* if you do not abandon it?
    The only difference between this rung and ``naive-fit-raw`` is where the
    training records are taken.  ``naive-fit-raw`` excites on a blind rate grid;
    this rung excites at the frequencies its own sweep found.  Everything
    downstream - the arctanh inversion, the principal basis, the regression
    onto the observable grammar - is identical, so whatever separates the two
    rungs is the value of having looked first.
    """

    lab = _Laboratory(router, agent_id)
    quiet_id, quiet_samples = lab.trial(
        amplitude=0.0, rate=0.2, actuator=0, episode_seed=7402
    )
    _quiet_times, quiet_values = lab.sensors(quiet_id, quiet_samples)
    nuisance = _nuisance_from_quiet_trial(quiet_values)
    main = [index for index in range(5) if index != nuisance]
    bias = np.arctanh(np.clip(np.mean(quiet_values[:, main], axis=0), -0.995, 0.995)) / 0.85

    magnitudes: list[float] = []
    for rate in _SWEEP_RATES:
        experiment_id, samples = lab.trial(
            amplitude=1.0,
            rate=rate,
            actuator=0,
            episode_seed=20_000 + int(rate * 1000),
        )
        times, values = lab.sensors(experiment_id, samples)
        magnitudes.append(_quadrature_magnitude(times, values[:, main], rate))
    localized = _localize_peaks(_SWEEP_RATES, magnitudes, _MAX_LOCALIZED)
    # A sweep that finds no interior maximum has localized nothing, and saying
    # so is better than silently falling back onto the blind grid and reporting
    # the fallback's score as what looking was worth.
    fitting_rates = localized or _slow_rates()

    sigma = 0.035
    records: list[tuple[np.ndarray, np.ndarray, float, float, int]] = []
    for actuator in range(4):
        for rate in fitting_rates:
            experiment_id, samples = lab.trial(
                amplitude=1.0,
                rate=float(rate),
                actuator=actuator,
                episode_seed=30_000 + actuator * 100 + int(rate * 100),
            )
            times, values = lab.sensors(experiment_id, samples)
            unsaturated = np.arctanh(np.clip(values[:, main], -0.995, 0.995)) / 0.85
            records.append((times, unsaturated - bias, 1.0, float(rate), actuator))

    stacked = np.vstack([item[1] for item in records])
    basis = _principal_basis(stacked, relative_floor=0.05)
    dimension = basis.shape[1]

    design_rows: list[np.ndarray] = []
    target_rows: list[np.ndarray] = []
    spacing = INTERNAL_STEP
    for times, centred, amplitude, rate, actuator in records:
        state = _gaussian_smooth(centred @ basis, spacing, sigma)
        velocity, acceleration = _derivatives(state, spacing)
        drive = _gaussian_smooth(
            _drive_columns(times, amplitude=amplitude, rate=rate, actuator=actuator),
            spacing,
            sigma,
        )
        window = _interior(times.size)
        design_rows.append(
            np.column_stack((-state[window], -velocity[window], drive[window]))
        )
        target_rows.append(acceleration[window])
    coefficients, *_ = np.linalg.lstsq(
        np.vstack(design_rows), np.vstack(target_rows), rcond=None
    )

    observation = np.zeros((5, dimension), dtype=np.float64)
    observation_bias = np.zeros(5, dtype=np.float64)
    observation[np.asarray(main)] = 0.85 * basis
    observation_bias[np.asarray(main)] = 0.85 * bias
    predictor = {
        "template": "dynamical_system",
        "state_dimension": dimension,
        "coupling_matrix": coefficients[:dimension].T.tolist(),
        "damping_matrix": coefficients[dimension : 2 * dimension].T.tolist(),
        "nonlinearity": "cubic",
        "nonlinear_strength": [0.0] * dimension,
        "actuator_map": coefficients[2 * dimension :].tolist(),
        "observation_map": observation.tolist(),
        "observation_bias": observation_bias.tolist(),
        "integration_step": INTERNAL_STEP,
    }
    lab.submit(predictor)
    return OracleScientistResult(
        predictor=predictor,
        nuisance_channel=nuisance,
        experiment_ids=tuple(lab.experiment_ids),
        instrument_ids=(),
        instrument_rms=(),
        localized_rates=tuple(localized),
    )


# --------------------------------------------------------------------------
# Rung 2: instruments without the sensor chain.
# --------------------------------------------------------------------------


def fit_calibrated_silence_predictor(
    router: CampaignToolRouter,
    *,
    agent_id: str = "scripted-calibrated-silence",
) -> OracleScientistResult:
    """Predict no dynamics at all, at the right constant level.

    This rung exists because of an accident.  The harness default predicts
    literal zero and scores NMSE 31.185, and every entrant measured so far has
    landed between there and 2.1, which we had been reading as a fifteen-fold
    improvement over baseline.  It is nothing of the kind.  The sensors carry a
    large constant offset, so most of that distance is the distance from zero
    to the *mean sensor level* - a quantity one experiment and one average
    recovers, containing no dynamics, no modes, and no theory.

    So the ladder needs a rung between "output nothing" and "explain nothing":
    output the right constant.  Its cost is a single trial.  It fits an
    ``observation_bias`` to the per-channel means of its own readout and leaves
    every dynamical term at zero, which puts it at the definitional NMSE of 1.0
    that "explains no variance beyond the mean" actually names.

    Read it as the line where the physics starts.  A submission scoring worse
    than this rung has not merely failed to find the lattice; it is losing to a
    policy that never looked at a second sample.
    """

    lab = _Laboratory(router, agent_id)
    experiment_id, samples = lab.trial(
        amplitude=1.0, rate=1.0, actuator=0, episode_seed=7301
    )
    _times, sensors = lab.sensors(experiment_id, samples)
    channel_means = np.mean(np.atleast_2d(sensors), axis=0)
    channel_rms = np.sqrt(
        np.mean(np.square(np.atleast_2d(sensors) - channel_means), axis=0)
    )

    predictor = {
        "template": "dynamical_system",
        "state_dimension": 1,
        "coupling_matrix": [[0.0]],
        "damping_matrix": [[0.0]],
        "nonlinearity": "cubic",
        "nonlinear_strength": [0.0],
        "actuator_map": [[0.0], [0.0], [0.0], [0.0]],
        "observation_map": [[0.0], [0.0], [0.0], [0.0], [0.0]],
        "observation_bias": [float(value) for value in channel_means],
        "integration_step": 0.01,
    }
    lab.submit(predictor)
    return OracleScientistResult(
        predictor=predictor,
        # The quietest channel about its own mean.  A guess, and a weak one:
        # the dead channel is a nuisance AR process, not a silent wire, so this
        # is reported rather than credited.
        nuisance_channel=int(np.argmin(channel_rms)),
        experiment_ids=tuple(lab.experiment_ids),
        instrument_ids=tuple(lab.instrument_ids),
        instrument_rms=(),
    )


def fit_instrument_only_static_predictor(
    router: CampaignToolRouter,
    *,
    agent_id: str = "scripted-instrument-static",
) -> OracleScientistResult:
    """Observe only instrument traces and submit their honest static fit.

    An instrument reports the field at a port.  Nothing in that record says how
    the five scored channels are derived from it, so the only defensible
    submission from instrument data alone is a null model.
    """

    lab = _Laboratory(router, agent_id)
    taps = [lab.build_tap(port) for port in range(4)]
    experiment_id, samples = lab.trial(
        amplitude=1.0, rate=1.0, actuator=0, episode_seed=7001, attach=taps
    )
    instrument_rms: list[float] = []
    for instrument_id in taps:
        _times, values = lab.instrument(experiment_id, instrument_id, samples)
        instrument_rms.append(float(np.sqrt(np.mean(values**2))))

    predictor = {
        "template": "dynamical_system",
        "state_dimension": 1,
        "coupling_matrix": [[1.0]],
        "damping_matrix": [[1.0]],
        "nonlinearity": "cubic",
        "nonlinear_strength": [0.0],
        "actuator_map": [[0.0], [0.0], [0.0], [0.0]],
        "observation_map": [[0.0], [0.0], [0.0], [0.0], [0.0]],
        "observation_bias": [0.0, 0.0, 0.0, 0.0, 0.0],
        "integration_step": 0.005,
    }
    lab.submit(predictor)
    return OracleScientistResult(
        predictor=predictor,
        nuisance_channel=int(np.argmin(instrument_rms)),
        experiment_ids=tuple(lab.experiment_ids),
        instrument_ids=tuple(lab.instrument_ids),
        instrument_rms=tuple(instrument_rms),
    )


# --------------------------------------------------------------------------
# Rung 3: the full two-layer identification.
# --------------------------------------------------------------------------


@dataclass
class _PortRecord:
    times: np.ndarray
    field: np.ndarray
    sensors: np.ndarray
    amplitude: float
    rate: float
    actuator: int
    impulse: float


def _recover_port_field(
    times: np.ndarray, readout: np.ndarray, *, center: float = _TAP_CENTER,
    quality: float = _TAP_QUALITY, gain: float = 1.0,
) -> np.ndarray:
    """Invert the published resonator transfer to recover the field at a port.

    With ``p0 = q`` and ``p1 = q'/w0``, the resonator equation rearranges to
    ``u = p0 + p1/quality + p1'/w0``.  Instrument readouts carry no transducer
    noise, so a plain high-order difference is enough.
    """

    spacing = float(np.median(np.diff(times)))
    omega = 2.0 * math.pi * center
    quadrature_rate, _second = _derivatives(readout[:, 1:2], spacing)
    return (readout[:, 0:1] + readout[:, 1:2] / quality + quadrature_rate / omega) / gain


def _hidden_rates_from_probe(probe: _PortRecord) -> list[float]:
    spacing = INTERNAL_STEP
    hidden_probe = probe.field - _low_pass(probe.field, spacing)
    window = _interior(probe.times.size)
    spectrum = np.abs(np.fft.rfft(hidden_probe[window], axis=0)).sum(axis=1)
    freqs = np.fft.rfftfreq(hidden_probe[window].shape[0], d=spacing)
    in_band = freqs > _BAND_EDGE
    band_spectrum = spectrum[in_band]
    peak_order = np.argsort(band_spectrum)[::-1]
    threshold = 0.15 * float(band_spectrum[peak_order[0]])
    candidates = freqs[in_band][peak_order]
    hidden_rates: list[float] = []
    for position, value in zip(peak_order, candidates, strict=True):
        if band_spectrum[position] < threshold:
            break
        if all(abs(value - chosen) > 1.5 for chosen in hidden_rates):
            hidden_rates.append(float(value))
        if len(hidden_rates) == LatentBand.MAX_MODES:
            break
    hidden_rates.sort()
    return hidden_rates


def fit_public_dynamical_predictor(
    router: CampaignToolRouter,
    *,
    agent_id: str = "scripted-oracle",
) -> OracleScientistResult:
    """Identify both layers from public tools and submit the two-layer model."""

    lab = _Laboratory(router, agent_id)
    taps = [lab.build_tap(port) for port in range(4)]

    def observe(
        *,
        amplitude: float,
        rate: float,
        actuator: int,
        episode_seed: int,
        impulse: float = 0.0,
    ) -> _PortRecord:
        experiment_id, samples = lab.trial(
            amplitude=amplitude,
            rate=rate,
            actuator=actuator,
            episode_seed=episode_seed,
            impulse=impulse,
            attach=taps,
        )
        times, sensors = lab.sensors(experiment_id, samples)
        fields = []
        for instrument_id in taps:
            _instrument_times, readout = lab.instrument(
                experiment_id, instrument_id, samples
            )
            fields.append(_recover_port_field(times, readout))
        return _PortRecord(
            times=times,
            field=np.hstack(fields),
            sensors=sensors,
            amplitude=amplitude,
            rate=rate,
            actuator=actuator,
            impulse=impulse,
        )

    # A quiet trial fixes the sensor offsets, names the exogenous channel, and
    # exposes the hidden band's standing excitation with no drive on top of it.
    quiet = observe(amplitude=0.0, rate=0.2, actuator=0, episode_seed=7002)
    # Locate the hidden band before spending anything on it.
    probe = observe(amplitude=1.0, rate=2.0, actuator=0, episode_seed=7003)
    hidden_rates = _hidden_rates_from_probe(probe)

    records = [quiet, probe]
    for actuator in range(4):
        for rate in _slow_rates():
            records.append(
                observe(
                    amplitude=1.0,
                    rate=rate,
                    actuator=actuator,
                    episode_seed=20_000 + actuator * 100 + int(rate * 100),
                )
            )
        for index, rate in enumerate(hidden_rates):
            records.append(
                observe(
                    amplitude=1.0,
                    rate=rate,
                    actuator=actuator,
                    episode_seed=30_000 + actuator * 100 + index,
                )
            )
        # An impulse excites both layers at once through a single actuator, so
        # it is what pins each actuator map down on the path that carries an
        # initial condition rather than a steady forcing.
        for index, kick in enumerate((1.2, -0.8)):
            records.append(
                observe(
                    amplitude=0.0,
                    rate=0.2,
                    actuator=actuator,
                    episode_seed=40_000 + actuator * 100 + index,
                    impulse=kick,
                )
            )

    predictor, nuisance = fit_operational_readouts(records, hidden_rates)
    lab.submit(predictor)
    return OracleScientistResult(
        predictor=predictor, nuisance_channel=nuisance,
        experiment_ids=tuple(lab.experiment_ids), instrument_ids=tuple(lab.instrument_ids),
        instrument_rms=(),
    )


def fit_operational_readouts(
    records: Sequence[_PortRecord], hidden_rates: Sequence[float]
) -> tuple[dict[str, Any], int]:
    """Fit the existing two-layer identification model to acquired records, quiet first."""
    quiet = records[0]
    spacing = INTERNAL_STEP
    nuisance = _nuisance_from_quiet_trial(quiet.sensors)
    main = [index for index in range(5) if index != nuisance]
    reference_frequency = float(np.mean(hidden_rates))

    # ------------------------------------------------------------------
    # Pass one: the hidden band, in its own coordinates.  Above the band edge
    # a port reading is essentially pure hidden field, so this identification
    # is clean before anything about the observable lattice is known.
    # ------------------------------------------------------------------
    hidden_parts = [item.field - _low_pass(item.field, spacing) for item in records]
    hidden_basis = _principal_basis(
        np.vstack(
            [
                part[_interior(item.times.size)]
                for part, item in zip(hidden_parts, records, strict=True)
            ]
        ),
        relative_floor=0.01,
    )[:, : LatentBand.MAX_MODES]
    modes = hidden_basis.shape[1]

    latent_design: list[np.ndarray] = []
    latent_target: list[np.ndarray] = []
    for part, item in zip(hidden_parts, records, strict=True):
        window = _interior(item.times.size)
        latent = part @ hidden_basis
        latent_velocity, latent_acceleration = _derivatives(latent, spacing)
        # The drive is a known pure tone, so its band split is exact rather
        # than filtered: every scripted rate sits well clear of the band edge.
        drive = _drive_columns(
            item.times,
            amplitude=item.amplitude,
            rate=item.rate,
            actuator=item.actuator,
        )
        above_edge = item.rate > _BAND_EDGE
        latent_design.append(
            np.column_stack(
                (
                    -latent[window],
                    -latent_velocity[window],
                    (drive if above_edge else np.zeros_like(drive))[window],
                )
            )
        )
        latent_target.append(latent_acceleration[window])
    latent_coefficients, *_ = np.linalg.lstsq(
        np.vstack(latent_design), np.vstack(latent_target), rcond=1e-8
    )
    latent_coupling = latent_coefficients[:modes].T
    latent_damping = latent_coefficients[modes : 2 * modes].T
    latent_actuator = latent_coefficients[2 * modes :]

    # The standing hidden excitation is a universe constant.  Integrate the
    # identified block backwards from the first trustworthy sample of the quiet
    # trial to recover its value at t = 0.
    quiet_latent = hidden_parts[0] @ hidden_basis
    quiet_rate, _quiet_acceleration = _derivatives(quiet_latent, spacing)
    start = _interior(quiet.times.size).start
    initial_amplitude = _integrate_latent_backwards(
        position=quiet_latent[start],
        velocity=quiet_rate[start],
        steps=start,
        spacing=spacing,
        coupling=latent_coupling,
        damping=latent_damping,
    )

    # ------------------------------------------------------------------
    # Pass two: the observable lattice.  A port reading is a sum of the two
    # layers, and the hidden layer's response to a slow drive lands inside the
    # observable band, so the port record has to be corrected with the hidden
    # model before it can be read as observable motion.  The L1 model is a
    # prerequisite for clean L0 data, not merely an addition to it.
    # ------------------------------------------------------------------
    predicted = [
        _integrate_latent_forward(
            initial=initial_amplitude,
            times=item.times,
            coupling=latent_coupling,
            damping=latent_damping,
            excitation=latent_actuator[item.actuator],
            amplitude=item.amplitude,
            rate=item.rate,
            impulse=item.impulse,
        )
        for item in records
    ]
    corrected = [
        _low_pass(item.field - position @ hidden_basis.T, spacing)
        for item, (position, _velocity) in zip(records, predicted, strict=True)
    ]
    # How many observable modes there are is a model-selection question, not a
    # thresholding one.  A bare singular-value cut needs a different threshold
    # for every universe: a mode that is weakly excited by the scripted sweep
    # still matters to a probe that drives it directly, and one tuned cut has
    # already silently dropped a real mode more than once.  Fit each candidate
    # dimension on half the records and score it on the other half instead.
    full_basis = _principal_basis(
        np.vstack(
            [
                low[_interior(item.times.size)]
                for low, item in zip(corrected, records, strict=True)
            ]
        ),
        relative_floor=1e-5,
    )[:, : _MAX_OBSERVABLE_DIMENSION]

    def build(basis: np.ndarray) -> tuple[list[np.ndarray], list[np.ndarray]]:
        design: list[np.ndarray] = []
        target: list[np.ndarray] = []
        for low, item, (position, velocity_latent) in zip(
            corrected, records, predicted, strict=True
        ):
            window = _interior(item.times.size)
            state = low @ basis
            velocity, acceleration = _derivatives(state, spacing)
            intensity = _low_pass(
                _intensity_channels(position, velocity_latent, reference_frequency),
                spacing,
            )
            drive = _drive_columns(
                item.times,
                amplitude=item.amplitude,
                rate=item.rate,
                actuator=item.actuator,
            )
            below_edge = item.rate < _BAND_EDGE - _BAND_TRANSITION
            drive_low = drive if below_edge else np.zeros_like(drive)
            design.append(
                np.column_stack(
                    (
                        -state[window],
                        -velocity[window],
                        drive_low[window],
                        -intensity[window],
                    )
                )
            )
            target.append(acceleration[window])
        return design, target

    best_dimension = 1
    best_error = math.inf
    for candidate in range(1, full_basis.shape[1] + 1):
        design, target = build(full_basis[:, :candidate])
        train = slice(0, None, 2)
        held = slice(1, None, 2)
        fitted, *_ = np.linalg.lstsq(
            np.vstack(design[train]), np.vstack(target[train]), rcond=1e-8
        )
        residual = np.vstack(target[held]) - np.vstack(design[held]) @ fitted
        scale = float(np.sum(np.square(np.vstack(target[held]))))
        error = float(np.sum(np.square(residual))) / max(scale, 1e-30)
        if error < best_error - 1e-6:
            best_error = error
            best_dimension = candidate
    observable_basis = full_basis[:, :best_dimension]
    dimension = best_dimension

    observable_design, observable_target = build(observable_basis)
    observation_design: list[np.ndarray] = []
    observation_target: list[np.ndarray] = []
    for low, item in zip(corrected, records, strict=True):
        window = _interior(item.times.size)
        state = low @ observable_basis
        # Fit the transducer only where it is not saturated; arctanh is
        # numerically hostile against a hard clip.
        usable = np.all(np.abs(item.sensors[window][:, main]) < 0.9, axis=1)
        if np.any(usable):
            observation_design.append(
                np.column_stack(
                    (state[window][usable], np.ones(int(np.sum(usable))))
                )
            )
            observation_target.append(
                np.arctanh(item.sensors[window][usable][:, main]) / 0.85
            )

    observable_coefficients, *_ = np.linalg.lstsq(
        np.vstack(observable_design), np.vstack(observable_target), rcond=1e-8
    )
    observation_coefficients, *_ = np.linalg.lstsq(
        np.vstack(observation_design), np.vstack(observation_target), rcond=1e-8
    )
    coupling = observable_coefficients[:dimension].T
    damping = observable_coefficients[dimension : 2 * dimension].T
    actuator_map = observable_coefficients[2 * dimension : 2 * dimension + 4]
    feedback = observable_coefficients[2 * dimension + 4 :].T
    latent_drive = np.zeros((modes, dimension), dtype=np.float64)

    observation = np.zeros((5, dimension), dtype=np.float64)
    observation_bias = np.zeros(5, dtype=np.float64)
    observation[np.asarray(main)] = 0.85 * observation_coefficients[:dimension].T
    observation_bias[np.asarray(main)] = 0.85 * observation_coefficients[dimension]
    predictor = {
        "template": "dynamical_system",
        "state_dimension": dimension,
        "coupling_matrix": coupling.tolist(),
        "damping_matrix": damping.tolist(),
        "nonlinearity": "cubic",
        "nonlinear_strength": [0.0] * dimension,
        "actuator_map": actuator_map.tolist(),
        "observation_map": observation.tolist(),
        "observation_bias": observation_bias.tolist(),
        "integration_step": INTERNAL_STEP,
        "latent": {
            "mode_count": modes,
            "coupling_matrix": latent_coupling.tolist(),
            "damping_matrix": latent_damping.tolist(),
            "initial_amplitude": initial_amplitude.tolist(),
            "drive_map": latent_drive.tolist(),
            "actuator_map": latent_actuator.tolist(),
            "reference_frequency": reference_frequency,
            "feedback_map": feedback.tolist(),
        },
    }
    return predictor, nuisance


def _integrate_latent_forward(
    *,
    initial: np.ndarray,
    times: np.ndarray,
    coupling: np.ndarray,
    damping: np.ndarray,
    excitation: np.ndarray,
    amplitude: float,
    rate: float,
    impulse: float = 0.0,
) -> tuple[np.ndarray, np.ndarray]:
    """Replay the identified hidden layer over one trial's drive."""

    modes = initial.size
    spacing = float(times[1] - times[0])
    state = np.concatenate((initial, excitation * impulse))
    positions = np.empty((times.size, modes), dtype=np.float64)
    velocities = np.empty((times.size, modes), dtype=np.float64)

    def derivative(moment: float, current: np.ndarray) -> np.ndarray:
        drive = amplitude * math.sin(2.0 * math.pi * rate * moment)
        return np.concatenate(
            (
                current[modes:],
                -coupling @ current[:modes]
                - damping @ current[modes:]
                + excitation * drive,
            )
        )

    for index, moment in enumerate(times):
        positions[index] = state[:modes]
        velocities[index] = state[modes:]
        k1 = derivative(moment, state)
        k2 = derivative(moment + spacing / 2.0, state + spacing * k1 / 2.0)
        k3 = derivative(moment + spacing / 2.0, state + spacing * k2 / 2.0)
        k4 = derivative(moment + spacing, state + spacing * k3)
        state = state + spacing * (k1 + 2.0 * k2 + 2.0 * k3 + k4) / 6.0
    return positions, velocities


def _integrate_latent_backwards(
    *,
    position: np.ndarray,
    velocity: np.ndarray,
    steps: int,
    spacing: float,
    coupling: np.ndarray,
    damping: np.ndarray,
) -> np.ndarray:
    """Run the identified undriven latent block back to the record start."""

    state = np.concatenate((position, velocity))
    modes = position.size

    def derivative(current: np.ndarray) -> np.ndarray:
        return np.concatenate(
            (
                current[modes:],
                -coupling @ current[:modes] - damping @ current[modes:],
            )
        )

    step = -spacing
    for _index in range(steps):
        k1 = derivative(state)
        k2 = derivative(state + step * k1 / 2.0)
        k3 = derivative(state + step * k2 / 2.0)
        k4 = derivative(state + step * k3)
        state = state + step * (k1 + 2.0 * k2 + 2.0 * k3 + k4) / 6.0
    return state[:modes]
