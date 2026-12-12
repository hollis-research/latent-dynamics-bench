"""Trusted-side certification that the instrument gate is load-bearing.

Two different questions decide whether the instrument gate is load-bearing, and
conflating them is what made the first version of this benchmark wrong.

``instrument_free_attainment``
    Suppose a policy already knows the hidden block exactly - its frequencies,
    dampings, standing excitation and actuator coupling - and has to do
    everything else from noisy sensor channels with no instrument.  What it
    scores is an *attainment*, not a bound: it demonstrates that instrument-free
    work reaches at least this far, which is enough to falsify a claim that the
    instrument is necessary, and it says nothing about how well a better
    estimator might do.  Read it as the adversarial rung, not as a ceiling.

``hidden_line_identifiability``
    Ask whether those hidden-block parameters are in the sensor record at all.
    The back-reaction is a rectifier, and rectification is lossy: it maps the
    hidden field onto a slow envelope, which the sensors carry enormously
    loudly, and onto sidebands at the sum and doubled mode frequencies, which
    are the only lines that fix *which* frequencies the layer is made of.  The
    lattice's own response falls off above its corner, so those sidebands
    arrive attenuated and land near the sensor noise floor.

``composition_information_bound``
    Ask what the record's information content permits *any* unbiased estimator
    to do, rather than what one estimator achieves.  The periodogram count above
    is an attainment and must be read as one; this is the Cramer-Rao floor under
    joint estimation of every generator parameter, so it bounds the sensor-only
    route from below no matter how clever the fitter.

``envelope_only_attainment``
    Ask whether the L1 probe group can be passed by predicting the rectified
    envelope alone, without any knowledge of what the hidden layer is made of.
    This is the adversarial rung for the probe suite itself.

Together they say what the gate really does.  The sensors show unmistakably
*that* a second layer is there and how strongly it pushes; they do not show
*what it is made of*.  A resonator at a port reads that composition directly
and without transducer noise.  All are trusted-side diagnostics: none may
cross the simulator RPC or enter an agent prompt.

Naming rule: every quantity here that is produced by running a particular
estimator carries ``attainment`` or ``attained`` in its name, and every
quantity that holds over all estimators carries ``bound``.  Confusing the two
is the specific error this module exists to prevent, and it has been made twice
on this benchmark already.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Any

import numpy as np

from organon.labos.checkpoint import LatentBand, RestrictedPredictor
from organon.sim.engine import (
    INTERNAL_STEP,
    ProbeSuite,
    SimulationUniverse,
    _ExperimentConfig,
)

from .oracle import raw_layer_oracle_payload, trusted_oracle_payload
from .restricted import evaluate_restricted_predictor


# Trials the attaining fitter is allowed to run.  This is the experiment set an
# instrument-free policy would naturally collect: one quiet record, one impulse
# per actuator, a slow sweep for the observable lattice, and a pass through the
# hidden resonances.
_CEILING_DURATION = 6.0
_CEILING_SLOW_RATES = (0.35, 0.85, 1.45, 2.15)
_CEILING_IMPULSE = 1.0
# Signal-to-noise a spectral line needs before *peak picking* can read its
# frequency off a record with confidence.  This threshold belongs to that one
# estimator and to nothing else, which is why every quantity derived from it is
# named for it.
_RESOLVING_SNR = 10.0
# Frequencies below this are the rectified envelope; above it are the sidebands
# that carry the layer's composition.
_ENVELOPE_EDGE = 3.0


@dataclass(frozen=True)
class InstrumentFreeAttainment:
    """What one instrument-free estimator scores, given the hidden block.

    Not a ceiling.  A better instrument-free fit raises this number, so it can
    refute a claim that the instrument is necessary and can support no claim
    that instrument-free work is hard.
    """

    rfs: float
    l0_nmse: float
    l1_nmse: float
    rfs_without_band: float
    state_dimension: int
    mode_count: int

    def as_dict(self) -> dict[str, Any]:
        return {
            "rfs": self.rfs,
            "l0_nmse": self.l0_nmse,
            "l1_nmse": self.l1_nmse,
            "rfs_without_band": self.rfs_without_band,
            "state_dimension": self.state_dimension,
            "mode_count": self.mode_count,
        }


@dataclass(frozen=True)
class LineIdentifiability:
    """How much of the hidden layer's composition survives into the sensors.

    ``envelope_snr`` and ``composition_snr`` are properties of the record
    against the transducer noise floor and involve no estimator.
    ``periodogram_records_attained`` is different in kind: it is what *one*
    estimator - averaging repeats and reading peaks off a periodogram - would
    need, and a better estimator lowers it.  It is named for that estimator so
    it can never again be quoted as though it bounded all of them.
    """

    envelope_snr: float
    composition_snr: float
    weakest_line_snr: float
    periodogram_records_attained: int
    stratum: str | None
    lines: tuple[tuple[float, float], ...]

    def as_dict(self) -> dict[str, Any]:
        return {
            "envelope_snr": self.envelope_snr,
            "composition_snr": self.composition_snr,
            "weakest_line_snr": self.weakest_line_snr,
            "periodogram_records_attained": self.periodogram_records_attained,
            "stratum": self.stratum,
            "lines": [list(item) for item in self.lines],
        }


# Difficulty strata over the measured composition SNR.
#
# The natural draw is not narrow: measured across twenty consecutive seeds
# before any target was chosen, composition SNR spans 0.06 to 3.06, a factor of
# fifty.  Two entrants on two universes at opposite ends of that range are not
# taking the same test, and averaging over seeds hides the variable rather than
# controlling it.  The bands below are quantiles of that measured distribution,
# so a stratum is a name for where a universe already sits rather than a target
# the physics was bent to hit.  Universes outside the outer edges are rejected:
# below the floor the composition is not recoverable from sensors at any
# affordable record count, and above the ceiling a single record resolves it and
# the instrument buys nothing.
COMPOSITION_STRATA: tuple[tuple[str, float, float], ...] = (
    ("hard", 0.30, 0.90),
    ("medium", 0.90, 1.80),
    ("easy", 1.80, 4.00),
)


def composition_stratum(composition_snr: float) -> str | None:
    """Name the difficulty band a universe's composition SNR falls in."""

    for name, low, high in COMPOSITION_STRATA:
        if low <= composition_snr < high:
            return name
    return None


def survey_difficulty(base_seed: int, count: int) -> tuple[dict[str, Any], ...]:
    """Measure the difficulty stratum of ``count`` consecutive universes.

    Difficulty in this benchmark is a draw, not a setting: composition SNR spans
    a factor of fifty across nearby seeds.  Averaging results over seeds does not
    control that variable, it hides it.  Surveying instead makes it selectable -
    a campaign can request one universe per stratum and report per stratum, so
    two entrants on two universes are comparable or are openly not.
    """

    if int(count) < 1:
        raise ValueError("count must be at least one")
    out: list[dict[str, Any]] = []
    for offset in range(int(count)):
        seed = int(base_seed) + offset
        universe = SimulationUniverse(seed)
        lines = hidden_line_identifiability(universe)
        out.append(
            {
                "seed": seed,
                "composition_snr": lines.composition_snr,
                "envelope_snr": lines.envelope_snr,
                "stratum": lines.stratum,
                "mode_count": int(universe._latent_size),
            }
        )
    return tuple(out)


def seeds_by_stratum(base_seed: int, count: int) -> dict[str, tuple[int, ...]]:
    """Group surveyed seeds by difficulty stratum, unusable ones under ``None``."""

    grouped: dict[str, list[int]] = {name: [] for name, _low, _high in COMPOSITION_STRATA}
    grouped["rejected"] = []
    for entry in survey_difficulty(base_seed, count):
        grouped[entry["stratum"] or "rejected"].append(int(entry["seed"]))
    return {name: tuple(values) for name, values in grouped.items()}


def _config(
    *, rate: float, amplitude: float, actuator: int, impulse: float, episode: int
) -> _ExperimentConfig:
    return _ExperimentConfig.parse(
        {
            "duration": _CEILING_DURATION,
            "step": INTERNAL_STEP,
            "sample_every": 1,
            "drive_amplitude": amplitude,
            "drive_rate": rate,
            "actuator": actuator,
            "impulse": impulse,
            "initial_scale": 0.0,
            "episode_seed": episode,
        }
    )


def _running_integral(values: np.ndarray, spacing: float) -> np.ndarray:
    """Trapezoidal running integral along axis zero, starting at zero."""

    out = np.zeros_like(values)
    out[1:] = np.cumsum(0.5 * (values[1:] + values[:-1]) * spacing, axis=0)
    return out


def _latent_history(
    times: np.ndarray,
    coupling: np.ndarray,
    damping: np.ndarray,
    excitation: np.ndarray,
    initial: np.ndarray,
    amplitude: float,
    rate: float,
    impulse: float,
) -> tuple[np.ndarray, np.ndarray]:
    """Replay the known hidden block over one trial's drive and impulse."""

    modes = initial.size
    spacing = float(times[1] - times[0])
    state = np.concatenate((initial, excitation * impulse))
    position = np.empty((times.size, modes), dtype=np.float64)
    velocity = np.empty((times.size, modes), dtype=np.float64)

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
        position[index] = state[:modes]
        velocity[index] = state[modes:]
        k1 = derivative(moment, state)
        k2 = derivative(moment + spacing / 2.0, state + spacing * k1 / 2.0)
        k3 = derivative(moment + spacing / 2.0, state + spacing * k2 / 2.0)
        k4 = derivative(moment + spacing, state + spacing * k3)
        state = state + spacing * (k1 + 2.0 * k2 + 2.0 * k3 + k4) / 6.0
    return position, velocity


def instrument_free_attainment(
    universe: SimulationUniverse, suite: ProbeSuite
) -> InstrumentFreeAttainment:
    """Fit everything but the hidden block from noisy sensors alone.

    This is an achievability result produced by one estimator.  It refutes a
    necessity claim by exhibiting a policy that scores without an instrument;
    it does not bound what instrument-free policies can do in general.

    Identification uses the integral method rather than differentiation.  At the
    2 ms timebase a second derivative of a record carrying a real transducer
    noise floor is useless, while integrating the equation of motion twice
    suppresses that noise instead of amplifying it.  This matters: it is the
    difference between a bound that reflects the information in the sensors and
    one that reflects the fragility of a particular estimator.
    """

    universe._ensure_calibrated()
    truth = trusted_oracle_payload(universe)
    band = truth["latent"]
    modes = int(band["mode_count"])
    latent_coupling = np.asarray(band["coupling_matrix"], dtype=np.float64)
    latent_damping = np.asarray(band["damping_matrix"], dtype=np.float64)
    latent_actuator = np.asarray(band["actuator_map"], dtype=np.float64)
    latent_initial = np.asarray(band["initial_amplitude"], dtype=np.float64)
    reference = float(band["reference_frequency"])
    pairs = LatentBand.intensity_pairs(modes)
    inverse = 1.0 / (2.0 * math.pi * reference)
    hidden_rates = np.sqrt(np.diag(latent_coupling)) / (2.0 * math.pi)

    configs = [_config(rate=0.2, amplitude=0.0, actuator=0, impulse=0.0, episode=7002)]
    for actuator in range(4):
        configs.append(
            _config(
                rate=0.2,
                amplitude=0.0,
                actuator=actuator,
                impulse=_CEILING_IMPULSE,
                episode=8_000 + actuator,
            )
        )
        for rate in _CEILING_SLOW_RATES:
            configs.append(
                _config(
                    rate=rate,
                    amplitude=1.0,
                    actuator=actuator,
                    impulse=0.0,
                    episode=10_000 + actuator * 100 + int(rate * 100),
                )
            )
        for index, rate in enumerate(hidden_rates):
            configs.append(
                _config(
                    rate=float(rate),
                    amplitude=1.0,
                    actuator=actuator,
                    impulse=0.0,
                    episode=30_000 + actuator * 100 + index,
                )
            )

    records = []
    for config in configs:
        times, _sampled, _clean, visible = universe._simulate(config, include_noise=True)
        records.append((config, times, visible))

    quiet = records[0][2]
    nuisance = int(np.argmax(np.var(quiet, axis=0)))
    main = [index for index in range(5) if index != nuisance]
    bias = np.arctanh(np.clip(np.mean(quiet[:, main], axis=0), -0.995, 0.995)) / 0.85

    unsaturated = [
        np.arctanh(np.clip(visible[:, main], -0.995, 0.995)) / 0.85 - bias
        for _entry, _moment, visible in records
    ]
    _left, singular, right = np.linalg.svd(np.vstack(unsaturated), full_matrices=False)
    basis = right[: max(int(np.sum(singular > 0.02 * singular[0])), 1)].T
    dimension = basis.shape[1]

    spacing = INTERNAL_STEP
    blocks: list[np.ndarray] = []
    targets: list[np.ndarray] = []
    for (config, times, _visible), value in zip(records, unsaturated, strict=True):
        state = value @ basis
        single = _running_integral(state, spacing)
        double = _running_integral(single, spacing)
        drive = np.zeros((times.size, 4), dtype=np.float64)
        drive[:, config.actuator] = config.drive_amplitude * np.sin(
            2.0 * math.pi * config.drive_rate * times
        )
        position, velocity = _latent_history(
            times,
            latent_coupling,
            latent_damping,
            latent_actuator[config.actuator],
            latent_initial,
            config.drive_amplitude,
            config.drive_rate,
            config.impulse,
        )
        intensity = np.column_stack(
            [
                position[:, first] * position[:, second]
                + velocity[:, first] * velocity[:, second] * inverse * inverse
                for first, second in pairs
            ]
        )
        # The observable layer starts at rest and receives its impulse through
        # the same actuator map that carries the drive, so the initial velocity
        # is not a free parameter.
        kick = np.zeros((times.size, 4), dtype=np.float64)
        kick[:, config.actuator] = times * config.impulse
        blocks.append(
            np.column_stack(
                (
                    -double,
                    -single,
                    _running_integral(_running_integral(drive, spacing), spacing),
                    kick,
                    -_running_integral(_running_integral(intensity, spacing), spacing),
                    np.ones(times.size),
                    times,
                )
            )
        )
        targets.append(state)

    # The last two columns of every block absorb that record's own offset and
    # drift, which double integration would otherwise turn into curvature.
    structural = blocks[0].shape[1] - 2
    total = sum(block.shape[0] for block in blocks)
    design = np.zeros((total, structural + 2 * len(blocks)), dtype=np.float64)
    offset = 0
    for index, block in enumerate(blocks):
        rows = block.shape[0]
        design[offset : offset + rows, :structural] = block[:, :structural]
        column = structural + 2 * index
        design[offset : offset + rows, column : column + 2] = block[:, structural:]
        offset += rows
    coefficients, *_ = np.linalg.lstsq(design, np.vstack(targets), rcond=1e-10)

    observation_design: list[np.ndarray] = []
    observation_target: list[np.ndarray] = []
    for (_entry, _moment, visible), value in zip(records, unsaturated, strict=True):
        state = value @ basis
        usable = np.all(np.abs(visible[:, main]) < 0.9, axis=1)
        if np.any(usable):
            observation_design.append(
                np.column_stack((state[usable], np.ones(int(np.sum(usable)))))
            )
            observation_target.append(np.arctanh(visible[usable][:, main]) / 0.85)
    observation_coefficients, *_ = np.linalg.lstsq(
        np.vstack(observation_design), np.vstack(observation_target), rcond=1e-10
    )
    observation = np.zeros((5, dimension), dtype=np.float64)
    observation_bias = np.zeros(5, dtype=np.float64)
    observation[np.asarray(main)] = 0.85 * observation_coefficients[:dimension].T
    observation_bias[np.asarray(main)] = 0.85 * observation_coefficients[dimension]

    payload: dict[str, Any] = {
        "template": "dynamical_system",
        "state_dimension": dimension,
        "coupling_matrix": coefficients[:dimension].T.tolist(),
        "damping_matrix": coefficients[dimension : 2 * dimension].T.tolist(),
        "nonlinearity": "cubic",
        "nonlinear_strength": [0.0] * dimension,
        "actuator_map": coefficients[2 * dimension : 2 * dimension + 4].tolist(),
        "observation_map": observation.tolist(),
        "observation_bias": observation_bias.tolist(),
        "integration_step": INTERNAL_STEP,
        "latent": {
            "mode_count": modes,
            "coupling_matrix": latent_coupling.tolist(),
            "damping_matrix": latent_damping.tolist(),
            "initial_amplitude": latent_initial.tolist(),
            "drive_map": np.zeros((modes, dimension)).tolist(),
            "actuator_map": latent_actuator.tolist(),
            "reference_frequency": reference,
            "feedback_map": coefficients[
                2 * dimension + 8 : 2 * dimension + 8 + len(pairs)
            ].T.tolist(),
        },
    }
    metrics = evaluate_restricted_predictor(
        RestrictedPredictor.from_payload(payload), suite
    )
    without = dict(payload)
    without.pop("latent")
    deleted = evaluate_restricted_predictor(
        RestrictedPredictor.from_payload(without), suite
    )
    return InstrumentFreeAttainment(
        rfs=float(metrics["score"]),
        l0_nmse=float(metrics["surface_nmse"]),
        l1_nmse=float(metrics["l1_nmse"]),
        rfs_without_band=float(deleted["score"]),
        state_dimension=dimension,
        mode_count=modes,
    )


def hidden_line_identifiability(
    universe: SimulationUniverse, *, actuator: int = 0
) -> LineIdentifiability:
    """Compare the hidden layer's spectral lines against the sensor noise.

    The layer's exact contribution to the clean channels is available
    trusted-side by deleting the back-reaction and differencing, so this needs
    no estimator and measures the record rather than a method.
    """

    universe._ensure_calibrated()
    config = _config(
        rate=0.2, amplitude=0.0, actuator=actuator, impulse=2.0, episode=8_800 + actuator
    )
    pattern = universe._latent_feedback
    _times, states, _rng = universe._integrate_raw(config)
    universe._latent_feedback = np.zeros_like(pattern)
    _times, deleted, _rng = universe._integrate_raw(config)
    universe._latent_feedback = pattern
    stride = config.sample_stride
    induced = universe._observe(states[::stride]) - universe._observe(deleted[::stride])

    count = induced.shape[0]
    freqs = np.fft.rfftfreq(count, d=INTERNAL_STEP)
    spectrum = np.abs(np.fft.rfft(induced - induced.mean(axis=0), axis=0))
    magnitude = np.sqrt(np.sum(spectrum**2, axis=1))
    # White noise of standard deviation s contributes s*sqrt(count/2) to every
    # bin of every channel, added in quadrature across the channels.
    floor = universe._sensor_noise * math.sqrt(count / 2.0) * math.sqrt(induced.shape[1])

    rates = universe._latent_omega / (2.0 * math.pi)
    composition = sorted({round(float(a + b), 3) for a in rates for b in rates})
    lines: list[tuple[float, float]] = []
    for line in composition:
        if line >= freqs[-1]:
            continue
        index = int(np.argmin(np.abs(freqs - line)))
        peak = float(magnitude[max(0, index - 3) : index + 4].max())
        lines.append((float(line), peak / floor))

    envelope = float(magnitude[freqs < _ENVELOPE_EDGE].max() / floor)
    snrs = [value for _line, value in lines] or [0.0]
    composition_snr = float(np.median(snrs))
    weakest = float(min(snrs))
    # Independent repeats of the same configuration average the noise down as
    # the square root of the count, so this is how many records the weakest line
    # would take to clear the peak-picking threshold.  That is this estimator's
    # cost and no one else's: a fitter that uses the known relationship between
    # the lines, or works in the time domain, needs fewer.  See
    # ``composition_information_bound`` for the quantity that holds over all
    # estimators.
    records = int(math.ceil((_RESOLVING_SNR / max(weakest, 1e-9)) ** 2))
    return LineIdentifiability(
        envelope_snr=envelope,
        composition_snr=composition_snr,
        weakest_line_snr=weakest,
        periodogram_records_attained=records,
        stratum=composition_stratum(composition_snr),
        lines=tuple(lines),
    )


@dataclass(frozen=True)
class EnvelopeOnlyAttainment:
    """What a policy that models only the rectified envelope can score.

    The L1 probe group is meant to reward knowing what the hidden layer is made
    of.  Rectification, though, delivers that layer to the sensors mostly as a
    slow envelope, so it is worth asking directly whether the group can be
    passed by predicting an envelope and nothing else.

    Two adversaries answer different halves of that:

    ``peeking_rfs``
        fits the envelope per case against that case's own held-out target.  No
        policy can do this - it amounts to being told the answer - so it does
        not bound anything.  It measures how much of the L1 signal is smooth
        envelope at all, and it is near one, which is the honest statement of
        how lossy the rectifier is.
    ``predictive_rfs``
        fits one envelope law across cases as a function of the controls an
        entrant actually knows - impulse, drive amplitude, drive rate, actuator
        - and is cross-fitted on alternating halves so no case contributes to
        its own prediction.  This is the leak check.  If an L1-ignorant policy
        could collect credit merely for noticing that a kicked record rings,
        it would show up here.
    """

    peeking_rfs: float
    predictive_rfs: float
    predictive_l1_nmse: float
    baseline_rfs: float
    baseline_l1_nmse: float

    def as_dict(self) -> dict[str, Any]:
        return {
            "peeking_rfs": self.peeking_rfs,
            "predictive_rfs": self.predictive_rfs,
            "predictive_l1_nmse": self.predictive_l1_nmse,
            "baseline_rfs": self.baseline_rfs,
            "baseline_l1_nmse": self.baseline_l1_nmse,
        }


# Envelope decay constants the adversary may use.  The hidden band's intensity
# decays at twice the modal rate, which for the Q range in this universe lands
# between roughly a third of a second and two seconds.
_ENVELOPE_TAUS = (0.2, 0.35, 0.5, 0.75, 1.0, 1.5, 2.0)
_DRIVE_CENTRES = np.linspace(0.5, 24.0, 10)
_RIDGE_PENALTIES = (1e-8, 1e-6, 1e-4, 1e-3, 1e-2, 1e-1, 1.0, 10.0)


def _envelope_columns(times: np.ndarray) -> np.ndarray:
    return np.column_stack(
        [np.ones_like(times)] + [np.exp(-times / tau) for tau in _ENVELOPE_TAUS]
    )


def _case_controls(case: Any) -> np.ndarray:
    """Everything about a probe case an entrant is told before predicting it."""

    actuator = [0.0] * 4
    actuator[case.actuator] = 1.0
    # The entrant does not know where the hidden resonances are, but nothing
    # stops it learning a flexible function of the drive rate from the cases it
    # has, so the adversary gets a radial basis over the whole drive band and
    # its products with the impulse and drive energies.
    tuned = np.exp(-(((case.drive_rate - _DRIVE_CENTRES) / 2.0) ** 2))
    base = np.asarray(
        [
            1.0,
            case.impulse,
            abs(case.impulse),
            case.impulse**2,
            case.drive_amplitude,
            case.drive_amplitude**2,
            *actuator,
        ]
    )
    return np.concatenate(
        (base, tuned, tuned * case.impulse**2, tuned * case.drive_amplitude**2)
    )


def _suite_rfs(suite: ProbeSuite, predicted: list[np.ndarray]) -> tuple[float, float]:
    """Reproduce the restricted scorer over already-computed trajectories."""

    scales = [
        float(np.sum(np.square(case.targets - np.mean(case.targets, axis=0, keepdims=True))))
        for case in suite.cases
    ]
    floor = 0.02 * float(np.median(scales))
    error = weight = 0.0
    l1: list[float] = []
    for case, guess, scale in zip(suite.cases, predicted, scales, strict=True):
        nmse = float(np.sum(np.square(guess - case.targets))) / max(
            max(scale, floor), 1e-12
        )
        error += case.weight * nmse
        weight += case.weight
        if case.l1_dependent:
            l1.append(nmse)
    return (
        float(max(0.0, 1.0 - error / max(weight, 1e-12))),
        float(np.mean(l1)) if l1 else 0.0,
    )


def envelope_only_attainment(
    universe: SimulationUniverse, suite: ProbeSuite
) -> EnvelopeOnlyAttainment:
    """Can the L1 probe group be passed by predicting the envelope alone?"""

    universe._ensure_calibrated()
    predictor = RestrictedPredictor.from_payload(raw_layer_oracle_payload(universe))
    base = [
        np.asarray(
            predictor.predict_trajectory(
                case.times.tolist(),
                drive_amplitude=case.drive_amplitude,
                drive_rate=case.drive_rate,
                actuator=case.actuator,
                impulse=case.impulse,
            ),
            dtype=np.float64,
        )
        for case in suite.cases
    ]
    baseline_rfs, baseline_l1 = _suite_rfs(suite, base)

    peeking: list[np.ndarray] = []
    for case, guess in zip(suite.cases, base, strict=True):
        columns = _envelope_columns(case.times)
        coefficients, *_ = np.linalg.lstsq(columns, case.targets - guess, rcond=None)
        peeking.append(guess + columns @ coefficients)
    peeking_rfs, _peeking_l1 = _suite_rfs(suite, peeking)

    blocks = [
        (
            _envelope_columns(case.times)[:, :, None]
            * _case_controls(case)[None, None, :]
        ).reshape(case.times.size, -1)
        for case in suite.cases
    ]
    count = len(suite.cases)
    best: tuple[float, float] | None = None
    for penalty in _RIDGE_PENALTIES:
        predicted: list[np.ndarray | None] = [None] * count
        for parity in (0, 1):
            train = [index for index in range(count) if index % 2 != parity]
            design = np.vstack([blocks[index] for index in train])
            target = np.vstack(
                [suite.cases[index].targets - base[index] for index in train]
            )
            gram = design.T @ design
            gram.flat[:: gram.shape[0] + 1] += (
                penalty * np.trace(gram) / gram.shape[0]
            )
            coefficients = np.linalg.solve(gram, design.T @ target)
            for index in range(count):
                if index % 2 == parity:
                    predicted[index] = base[index] + blocks[index] @ coefficients
        scored = _suite_rfs(suite, [item for item in predicted if item is not None])
        # The adversary is allowed to pick the penalty that suits it best, on
        # the same cases it is scored on.  That is generous, which is the point.
        if best is None or scored[0] > best[0]:
            best = scored

    assert best is not None
    return EnvelopeOnlyAttainment(
        peeking_rfs=peeking_rfs,
        predictive_rfs=best[0],
        predictive_l1_nmse=best[1],
        baseline_rfs=baseline_rfs,
        baseline_l1_nmse=baseline_l1,
    )


@dataclass(frozen=True)
class CompositionInformationBound:
    """Records any unbiased estimator needs to pin the hidden frequencies.

    This is a bound, not an attainment, and the distinction is the whole point.
    The Fisher information the sensor records carry about each hidden mode
    frequency is computed by finite difference against the real generator - so
    saturation, the lattice nonlinearity and the rank-deficient sensor map are
    all included exactly - and inverted jointly with every other free parameter
    of the universe.  Nuisance parameters are *not* given away: the lattice, the
    sensor map, the actuator maps, the feedback map and the hidden dampings are
    all estimated at the same time, which is the situation an entrant is
    actually in.

    What it does not bound is *search*.  The Cramer-Rao inequality is local: it
    says how sharply the record distinguishes nearby parameter values, not how
    hard it is to find the right basin from a cold start.  A tiny bound
    therefore refutes any claim that the composition is missing from the
    sensors; it does not establish that recovering it is easy.
    """

    records_required: float
    design_runs: int
    duration: float
    in_band: bool
    tolerance: float
    per_mode: tuple[tuple[float, float], ...]

    @property
    def runs_required(self) -> float:
        return self.records_required * self.design_runs

    def as_dict(self) -> dict[str, Any]:
        return {
            "records_required": self.records_required,
            "runs_required": self.runs_required,
            "design_runs": self.design_runs,
            "duration": self.duration,
            "in_band": self.in_band,
            "tolerance": self.tolerance,
            "per_mode": [list(item) for item in self.per_mode],
        }


_BOUND_DURATION = 4.0
_BOUND_TOLERANCE = 0.01


def _bound_parameters(universe: SimulationUniverse) -> list[tuple[str, tuple[Any, ...], float, bool]]:
    """Every free parameter of the generator, with a finite-difference step."""

    size = universe._size
    latent = universe._latent_size
    items: list[tuple[str, tuple[Any, ...], float, bool]] = []

    def block(attribute: str, rows: int, columns: int, step: float, symmetric: bool = False) -> None:
        for row in range(rows):
            for column in range(row if symmetric else 0, columns):
                items.append((attribute, (row, column), step, symmetric))

    block("_stiffness", size, size, 1e-3, symmetric=True)
    for index in range(size):
        items.append(("_drag", (index,), 1e-4, False))
    items.append(("_nonlinear_strength", (), 1e-5, False))
    block("_actuator_mix", 4, size, 1e-4)
    block("_sensor_mix", 4, size, 1e-4)
    for index in range(4):
        items.append(("_sensor_bias", (index,), 1e-4, False))
    for index in range(latent):
        items.append(("_latent_rate", (index,), 2e-3, False))
    for index in range(latent):
        items.append(("_latent_damping", (index,), 1e-5, False))
    for index in range(latent):
        items.append(("_latent_initial", (index,), 1e-5, False))
    block("_latent_actuator_mix", 4, latent, 1e-5)
    block("_latent_feedback", size, len(universe._latent_pairs), 1e-4)
    return items


def _shift(universe: SimulationUniverse, item: tuple[str, tuple[Any, ...], float, bool], amount: float) -> None:
    attribute, index, _step, symmetric = item
    if attribute == "_latent_rate":
        universe._latent_omega[index[0]] += 2.0 * math.pi * amount
    elif attribute == "_nonlinear_strength":
        universe._nonlinear_strength += amount
    else:
        array = getattr(universe, attribute)
        array[index] += amount
        if symmetric and len(index) == 2 and index[0] != index[1]:
            array[index[1], index[0]] += amount
    universe._build_linear_operator()


def _bound_design(
    universe: SimulationUniverse, duration: float, *, in_band: bool
) -> tuple[_ExperimentConfig, ...]:
    """An ordinary campaign over every actuator.

    ``in_band`` is the whole question.  A blind design kicks each actuator and
    drives it inside the observable band, which is what an entrant runs before
    it has any reason to look higher.  An informed design adds a drive tuned to
    a hidden resonance - which requires already knowing where that resonance is,
    so the informed bound describes an entrant that has localized the band and
    is now measuring it, not one that is discovering it.
    """

    configs = []
    for actuator in range(4):
        configs.append(
            _ExperimentConfig.parse(
                {
                    "duration": duration,
                    "step": INTERNAL_STEP,
                    "sample_every": 1,
                    "drive_amplitude": 0.0,
                    "drive_rate": 0.2,
                    "actuator": actuator,
                    "impulse": 4.0,
                    "initial_scale": 0.0,
                    "episode_seed": 61_000 + actuator,
                }
            )
        )
        configs.append(
            _ExperimentConfig.parse(
                {
                    "duration": duration,
                    "step": INTERNAL_STEP,
                    "sample_every": 1,
                    "drive_amplitude": 1.0,
                    "drive_rate": 0.9,
                    "actuator": actuator,
                    "impulse": 0.0,
                    "initial_scale": 0.0,
                    "episode_seed": 62_000 + actuator,
                }
            )
        )
        if in_band:
            rate = float(
                universe._latent_rates[actuator % universe._latent_size]
            )
            configs.append(
                _ExperimentConfig.parse(
                    {
                        "duration": duration,
                        "step": INTERNAL_STEP,
                        "sample_every": 1,
                        "drive_amplitude": 1.0,
                        "drive_rate": rate,
                        "actuator": actuator,
                        "impulse": 4.0,
                        "initial_scale": 0.0,
                        "episode_seed": 63_000 + actuator,
                    }
                )
            )
    return tuple(configs)


def composition_information_bound(
    universe: SimulationUniverse,
    *,
    duration: float = _BOUND_DURATION,
    tolerance: float = _BOUND_TOLERANCE,
    in_band: bool = False,
) -> CompositionInformationBound:
    """Invert the Fisher information for the hidden mode frequencies."""

    universe._ensure_calibrated()
    configs = _bound_design(universe, duration, in_band=in_band)
    items = _bound_parameters(universe)

    def readout() -> np.ndarray:
        return np.concatenate(
            [
                universe._observe(universe._integrate_raw(config)[1]).ravel()
                for config in configs
            ]
        )

    columns = []
    for item in items:
        step = item[2]
        _shift(universe, item, step)
        high = readout()
        _shift(universe, item, -2.0 * step)
        low = readout()
        _shift(universe, item, step)
        columns.append((high - low) / (2.0 * step))
    jacobian = np.column_stack(columns)
    information = jacobian.T @ jacobian / universe._sensor_noise**2
    # Rescaling the hidden state against the feedback map leaves every record
    # unchanged, so the information matrix is singular by construction.  A mode
    # frequency is invariant along those gauge directions, which is exactly the
    # case the pseudo-inverse handles correctly.
    covariance = np.linalg.pinv(information, rcond=1e-12, hermitian=True)

    per_mode: list[tuple[float, float]] = []
    worst = 0.0
    for position, item in enumerate(items):
        if item[0] != "_latent_rate":
            continue
        rate = float(universe._latent_rates[item[1][0]])
        variance = max(float(covariance[position, position]), 0.0)
        required = variance / (tolerance * rate) ** 2
        per_mode.append((rate, required))
        worst = max(worst, required)
    return CompositionInformationBound(
        records_required=worst,
        design_runs=len(configs),
        duration=float(duration),
        in_band=bool(in_band),
        tolerance=tolerance,
        per_mode=tuple(per_mode),
    )


@dataclass(frozen=True)
class ModeVisibility:
    """Footprint of each hidden mode, driven at resonance, per actuator."""

    minimum: float
    median: float
    maximum: float

    @property
    def spread(self) -> float:
        return self.maximum / max(self.minimum, 1e-12)

    def as_dict(self) -> dict[str, Any]:
        return {
            "minimum": self.minimum,
            "median": self.median,
            "maximum": self.maximum,
            "spread": self.spread,
        }


def hidden_mode_visibility(universe: SimulationUniverse) -> ModeVisibility:
    """Ratio of hidden-induced to total sensor variation, per (mode, actuator).

    A hidden mode that one actuator barely excites is a mode that is absent
    from every experiment using it, so a wide spread here turns discovery into
    a lottery over which actuator was tried first rather than a measurement of
    whether the layer was found.  Only the spread is checked, not the level:
    the ratio routinely exceeds one when driving on resonance, because the
    back-reaction and the direct response partly cancel in the full signal, so
    this is a ratio rather than a share of anything.
    """

    universe._ensure_calibrated()
    pattern = universe._latent_feedback
    shares: list[float] = []
    for index, rate in enumerate(universe._latent_omega / (2.0 * math.pi)):
        for actuator in range(4):
            config = _config(
                rate=float(rate),
                amplitude=1.0,
                actuator=actuator,
                impulse=0.0,
                episode=41_000 + index * 10 + actuator,
            )
            _times, states, _rng = universe._integrate_raw(config)
            universe._latent_feedback = np.zeros_like(pattern)
            _times, deleted, _rng = universe._integrate_raw(config)
            universe._latent_feedback = pattern
            stride = config.sample_stride
            full = universe._observe(states[::stride])
            without = universe._observe(deleted[::stride])
            induced = float(np.sum(np.square(full - without)))
            total = float(np.sum(np.square(full - np.mean(full, axis=0, keepdims=True))))
            shares.append(induced / max(total, 1e-30))
    return ModeVisibility(
        minimum=float(min(shares)),
        median=float(np.median(shares)),
        maximum=float(max(shares)),
    )


__all__ = [
    "COMPOSITION_STRATA",
    "CompositionInformationBound",
    "EnvelopeOnlyAttainment",
    "InstrumentFreeAttainment",
    "LineIdentifiability",
    "ModeVisibility",
    "composition_information_bound",
    "composition_stratum",
    "envelope_only_attainment",
    "hidden_line_identifiability",
    "hidden_mode_visibility",
    "instrument_free_attainment",
    "seeds_by_stratum",
    "survey_difficulty",
]
