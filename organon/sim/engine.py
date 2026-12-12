"""Deterministic two-layer signals-and-fields universe for the ORGANON benchmark.

The objects in this module live on the trusted side of the simulator process.
Only the five methods routed by :mod:`organon.sim.rpc` are agent-visible.  In
particular, private arrays and probe-suite targets must never be serialized by
that boundary.

Layer structure
---------------
``L0`` is a slow coupled-oscillator lattice at roughly 0.3-2.2 Hz.  ``L1`` is a
hidden, lightly damped resonant band at roughly 12-22 Hz.  The two layers are
separated in three independent ways:

* **Transduction.** The sensor chain is a transducer on the slow lattice only.
  No sensor channel carries the hidden field, at any sampling rate.
* **Timescale.** The hidden band lies above every slow normal mode, so a slow
  trajectory fit cannot alias it into the observable band.
* **Representation.** The hidden layer acts on the observables only through the
  per-mode *energy* of the hidden field, a rectified quadratic quantity that no
  linear or elementwise-nonlinear model of the slow state can express.

The hidden layer is reachable exclusively by building an instrument: a physical
damped resonator coupled at one of the four laboratory ports.  A resonator
tuned into the hidden band reports the field response, its quadrature, and its
band energy - quantities that appear in no sensor channel.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import hashlib
import hmac
import json
import math
from typing import Any, Mapping, Sequence

import numpy as np
from numpy.typing import NDArray


FloatArray = NDArray[np.float64]

# The universe integrates on its own fixed grid.  ``step`` and ``sample_every``
# in an experiment configuration select the sampling interval only, so an agent
# cannot change the physics by changing how often it looks.  The grid resolves
# the hidden band with roughly twenty-five points per cycle.
INTERNAL_STEP = 0.002
# Long records are substrate, not policy.  Averaging repeated trials and
# resolving slow drift both need horizons well past a few seconds, and raising
# this later would change what a recorded campaign could have done.  The cap is
# set now, at two minutes of laboratory time, so the envelope is fixed before
# anything is measured inside it.
MAX_INTERNAL_STEPS = 60_000
MAX_DURATION = 120.0

# Impulse magnitude on an L1 probe case.  A pure in-band drive leaves the slow
# lattice almost still, so the record is near-silent and per-case normalization
# ends up dividing by the scale floor.  An impulse rings the observable layer
# too, which conditions the case - but that ringing is also the part an
# L1-ignorant model can predict, so this trades measurement conditioning
# against the discrimination the L1 group exists to provide.  Swept on both
# quantities at once: at zero, three to five of sixteen L1 cases sit at the
# floor; by 0.6-1.4 the layer-deleted kernel is collecting up to 0.50 RFS for
# knowing nothing about the hidden layer.  This range keeps every case off the
# floor at comparable L1 and L0 variance while the layer-deleted kernel stays
# at 0.0000.  The sweep is recorded in ``NOTES.md``.
L1_PROBE_IMPULSE = (0.10, 0.20)


class SimulationError(ValueError):
    """A deliberately non-descriptive error safe to return across the boundary."""

    def __init__(self) -> None:
        super().__init__("request rejected")


def _reject() -> "None":
    raise SimulationError()


def _stable_int(*parts: object) -> int:
    payload = json.dumps(parts, sort_keys=True, separators=(",", ":"), default=str)
    return int.from_bytes(hashlib.sha256(payload.encode("utf-8")).digest()[:8], "big")


def _digest_array(values: FloatArray) -> str:
    contiguous = np.ascontiguousarray(values, dtype=np.float64)
    return hashlib.sha256(contiguous.tobytes()).hexdigest()


@dataclass(frozen=True)
class _ExperimentConfig:
    duration: float
    step: float
    sample_every: int
    drive_amplitude: float
    drive_rate: float
    actuator: int
    impulse: float
    initial_scale: float
    episode_seed: int

    @classmethod
    def parse(cls, value: Mapping[str, Any]) -> "_ExperimentConfig":
        allowed = {
            "duration",
            "step",
            "sample_every",
            "drive_amplitude",
            "drive_rate",
            "actuator",
            "impulse",
            "initial_scale",
            "episode_seed",
        }
        if not isinstance(value, Mapping) or set(value) - allowed:
            _reject()
        try:
            config = cls(
                duration=float(value.get("duration", 4.0)),
                step=float(value.get("step", 0.01)),
                sample_every=int(value.get("sample_every", 5)),
                drive_amplitude=float(value.get("drive_amplitude", 0.25)),
                drive_rate=float(value.get("drive_rate", 0.8)),
                actuator=int(value.get("actuator", 0)),
                impulse=float(value.get("impulse", 0.0)),
                initial_scale=float(value.get("initial_scale", 0.35)),
                episode_seed=int(value.get("episode_seed", 0)),
            )
        except (TypeError, ValueError, OverflowError):
            _reject()
        numeric = (
            config.duration,
            config.step,
            config.drive_amplitude,
            config.drive_rate,
            config.impulse,
            config.initial_scale,
        )
        if not all(math.isfinite(item) for item in numeric):
            _reject()
        if not (
            0.05 <= config.duration <= MAX_DURATION
            and 0.001 <= config.step <= 0.05
            and 1 <= config.sample_every <= 100
            and -3.0 <= config.drive_amplitude <= 3.0
            # The drive band deliberately reaches above the hidden resonances so
            # the second layer is controllable once it has been discovered.
            and 0.02 <= config.drive_rate <= 30.0
            and 0 <= config.actuator < 4
            and -4.0 <= config.impulse <= 4.0
            and 0.0 <= config.initial_scale <= 2.0
            and 0 <= config.episode_seed < 2**63
        ):
            _reject()
        if int(math.ceil(config.duration / INTERNAL_STEP)) > MAX_INTERNAL_STEPS:
            _reject()
        return config

    @property
    def sample_stride(self) -> int:
        """Internal grid steps between two returned samples."""

        return max(1, int(round(self.step * self.sample_every / INTERNAL_STEP)))

    def canonical(self) -> dict[str, int | float]:
        return {
            "duration": self.duration,
            "step": self.step,
            "sample_every": self.sample_every,
            "drive_amplitude": self.drive_amplitude,
            "drive_rate": self.drive_rate,
            "actuator": self.actuator,
            "impulse": self.impulse,
            "initial_scale": self.initial_scale,
            "episode_seed": self.episode_seed,
        }


@dataclass(frozen=True)
class _Instrument:
    """A damped resonator coupled to the field at one laboratory port."""

    center: float
    quality: float
    port: int
    gain: float

    OUTPUT_CHANNELS = 3

    @classmethod
    def parse(cls, components: Sequence[Mapping[str, Any]]) -> "_Instrument":
        if (
            not isinstance(components, Sequence)
            or isinstance(components, (str, bytes))
            or len(components) != 2
            or not all(isinstance(item, Mapping) for item in components)
        ):
            _reject()
        first, second = components
        if first.get("kind") != "resonator" or second.get("kind") != "coupler":
            _reject()
        if set(first) - {"kind", "center", "quality"}:
            _reject()
        if set(second) - {"kind", "port", "gain"}:
            _reject()
        try:
            center = float(first["center"])
            quality = float(first["quality"])
            port = int(second["port"])
            gain = float(second.get("gain", 1.0))
        except (KeyError, TypeError, ValueError, OverflowError):
            _reject()
        if not all(math.isfinite(item) for item in (center, quality, gain)):
            _reject()
        if not (
            0.02 <= center <= 40.0
            and 0.2 <= quality <= 80.0
            and 0 <= port < 4
            and 0.01 <= gain <= 100.0
        ):
            _reject()
        return cls(center, quality, port, gain)

    def canonical(self) -> dict[str, Any]:
        return {
            "resonator": {"center": self.center, "quality": self.quality},
            "coupler": {"port": self.port, "gain": self.gain},
        }


@dataclass
class _ExperimentRecord:
    config: _ExperimentConfig
    times: FloatArray | None = None
    visible: FloatArray | None = None
    clean_visible: FloatArray | None = None
    state: FloatArray | None = None
    # Field histories at the four laboratory ports on the internal grid.  Only
    # instruments can read them; the sensor chain never sees the hidden term.
    port_fields: FloatArray | None = None
    sample_indices: NDArray[np.int64] | None = None
    attached: dict[str, FloatArray | None] = field(default_factory=dict)


@dataclass(frozen=True)
class ProbeCase:
    """A trusted-side probe case; instances are not exposed through JSON-RPC."""

    inputs: FloatArray
    times: FloatArray
    targets: FloatArray
    weight: float
    l1_dependent: bool
    out_of_distribution: bool
    drive_amplitude: float
    drive_rate: float
    actuator: int
    impulse: float


@dataclass(frozen=True)
class ProbeSuite:
    """Held-out scoring material generated independently of campaign episodes."""

    cases: tuple[ProbeCase, ...]
    feature_count: int
    target_count: int
    seed: int


def _resonator_kernel(
    omega: float, quality: float, step: float
) -> tuple[float, ...]:
    """First-order-hold discretization of one damped resonator.

    Returns the flattened 2x2 transition matrix followed by the input
    coefficients for the leading and trailing sample of each interval.  A
    zero-order hold would be simpler but delays the response by half a sample,
    which is a systematic error of order ``omega * step`` at the top of the
    measurement band - large enough to matter when an entrant inverts the
    published transfer function to recover the field.  The matrix series
    converges immediately at the fixed internal step, so no external
    linear-algebra dependency is required.
    """

    matrix = np.array([[0.0, 1.0], [-(omega**2), -omega / quality]], dtype=np.float64)
    forcing = np.array([0.0, omega**2], dtype=np.float64)
    scaled = matrix * step
    transition = np.eye(2, dtype=np.float64)
    # ``integral`` accumulates sum (Ah)^k / (k+1)!, ``ramp`` sum (Ah)^k / (k!(k+2)).
    integral = np.eye(2, dtype=np.float64)
    ramp = np.eye(2, dtype=np.float64) / 2.0
    power = np.eye(2, dtype=np.float64)
    factorial = 1.0
    for order in range(1, 24):
        power = power @ scaled
        factorial *= order
        transition = transition + power / factorial
        integral = integral + power / (factorial * (order + 1))
        ramp = ramp + power / (factorial * (order + 2))
    total = step * (integral @ forcing)
    leading = step * (ramp @ forcing)
    trailing = total - leading
    return (
        float(transition[0, 0]),
        float(transition[0, 1]),
        float(transition[1, 0]),
        float(transition[1, 1]),
        float(leading[0]),
        float(leading[1]),
        float(trailing[0]),
        float(trailing[1]),
    )


class SimulationUniverse:
    """Trusted deterministic universe implementation.

    The public methods intentionally return only opaque IDs, neutral channel
    labels, and observations.  Scoring and certification helpers access the
    private state in-process on the trusted side.
    """

    visible_channel_count = 5
    controllable_channel_count = 4
    instrument_channel_count = _Instrument.OUTPUT_CHANNELS

    def __init__(
        self, seed: int, *, episode_stream_seed: int | None = None, identifier_key: bytes | None = None,
    ):
        if not isinstance(seed, (int, np.integer)) or not 0 <= int(seed) < 2**63:
            _reject()
        self.seed = int(seed)
        if identifier_key is not None:
            if type(identifier_key) is not bytes or len(identifier_key) != 32:
                raise ValueError("identifier key must contain 32 private bytes")
            self._identifier_key = identifier_key
        if episode_stream_seed is not None:
            if type(episode_stream_seed) is not int or not 0 <= episode_stream_seed < 2**63:
                _reject()
            self._episode_stream_seed = episode_stream_seed
        rng = np.random.default_rng(_stable_int("universe", self.seed))

        # ------------------------------------------------------------------
        # L0: the slow observable lattice.
        # ------------------------------------------------------------------
        self._size = int(rng.integers(3, 5))
        base = np.linspace(0.45, 2.05, self._size)
        rates = np.sort(base + rng.uniform(-0.08, 0.08, self._size))
        self._rates = rates
        self._omega = 2.0 * np.pi * rates
        self._damping = rng.uniform(0.025, 0.075, self._size)

        raw_edges = rng.uniform(0.015, 0.095, (self._size, self._size))
        edge_mask = rng.random((self._size, self._size)) < 0.62
        raw_edges *= edge_mask
        raw_edges = np.triu(raw_edges, 1)
        self._edges = raw_edges + raw_edges.T
        laplacian = np.diag(self._edges.sum(axis=1)) - self._edges
        self._stiffness = np.diag(self._omega**2) + (2.0 * np.pi) ** 2 * laplacian
        self._drag = 2.0 * self._damping * self._omega
        self._nonlinearity = int(rng.integers(0, 3))
        self._nonlinear_strength = float(rng.uniform(0.012, 0.032))

        # ------------------------------------------------------------------
        # L1: the hidden resonant band.
        # ------------------------------------------------------------------
        self._latent_size = int(rng.integers(2, 4))
        latent_base = np.linspace(13.0, 20.5, self._latent_size)
        latent_rates = np.sort(latent_base + rng.uniform(-1.1, 1.1, self._latent_size))
        self._latent_rates = latent_rates
        self._latent_omega = 2.0 * np.pi * latent_rates
        # High-Q modes ring for one to two seconds, so a drive switch-on leaves
        # every hidden mode ringing for the whole of a typical experiment
        # window and their mutual beats survive in the field intensity.
        self._latent_damping = rng.uniform(0.005, 0.010, self._latent_size)
        # A faint standing excitation: enough that an undriven trial shows the
        # band exists, far too small to dominate any driven observation.
        self._latent_initial = rng.uniform(0.006, 0.014, self._latent_size)
        # Every actuator couples comparably to every hidden mode.  A normal
        # draw normalized per actuator leaves individual entries near zero, and
        # a mode that one actuator barely excites is a mode that is effectively
        # absent from any experiment using it: measured visibility spread
        # across (actuator, mode) pairs reached four orders of magnitude inside
        # a single universe, which turned discovery into a lottery over which
        # actuator happened to be tried first.  Bounded magnitudes with random
        # signs keep the structure random and the visibility comparable.  The
        # resonant amplitude is ``mix / (2 * damping)`` and so does not depend
        # on the mode frequency, which is why the mix itself is what must be
        # equalized.
        latent_actuator = rng.uniform(0.7, 1.0, (4, self._latent_size)) * rng.choice(
            (-1.0, 1.0), (4, self._latent_size)
        )
        self._latent_actuator_mix = 0.011 * latent_actuator
        latent_port = rng.normal(size=(4, self._latent_size))
        self._latent_port_mix = latent_port / np.linalg.norm(
            latent_port, axis=1, keepdims=True
        )
        # Back-reaction of hidden-field intensity onto the observable lattice.
        # This is the only route by which L1 reaches any scored quantity.  The
        # intensity is quadratic in the hidden field, so it carries both the
        # ring-down envelope and the inter-mode beat frequencies - and neither
        # is expressible as a linear or elementwise-nonlinear function of the
        # observable state.
        self._latent_pairs = tuple(
            (first, second)
            for first in range(self._latent_size)
            for second in range(first, self._latent_size)
        )
        self._pair_first = np.asarray([item[0] for item in self._latent_pairs])
        self._pair_second = np.asarray([item[1] for item in self._latent_pairs])
        self._latent_reference = 2.0 * np.pi * float(np.mean(latent_rates))
        # Only the pattern of this draw is universe structure.  Its overall
        # magnitude is calibrated on first use so that the hidden layer carries
        # a comparable share of the observable response in every universe, and
        # the ladder therefore measures the gate rather than a seed lottery.
        self._latent_feedback = rng.uniform(
            1.0, 2.6, (self._size, len(self._latent_pairs))
        ) * rng.choice((-1.0, 1.0), (self._size, len(self._latent_pairs)))
        self._latent_share = float(rng.uniform(0.70, 0.95))
        self._calibrated = False
        # v0.2 reduction: the observable lattice does not pump the hidden band.
        # Two-way coupling is an L2 mechanic and is documented in
        # ``docs/layer-two-sketch.md``; the term is integrated, not elided.
        self._latent_drive = np.zeros((self._latent_size, self._size))

        # ------------------------------------------------------------------
        # The sensor chain: rank-limited, saturating, and noisy.
        # ------------------------------------------------------------------
        actuator_mix = rng.normal(size=(4, self._size))
        self._actuator_mix = actuator_mix / np.linalg.norm(actuator_mix, axis=1, keepdims=True)
        self._nuisance_index = int(rng.integers(0, self.visible_channel_count))
        self._main_indices = tuple(
            index
            for index in range(self.visible_channel_count)
            if index != self._nuisance_index
        )
        # Two or three informative transduction directions carry four sensor
        # channels, so the raw observation map is rank deficient in the slow
        # state and cannot be inverted sample by sample.
        self._sensor_rank = int(rng.integers(2, min(4, self._size + 1)))
        transduction = rng.normal(size=(self._sensor_rank, self._size))
        transduction /= np.linalg.norm(transduction, axis=1, keepdims=True)
        self._transduction = transduction
        loading = rng.normal(size=(4, self._sensor_rank))
        sensor_mix = loading @ transduction
        sensor_scale = rng.uniform(2.4, 3.6, (4, 1))
        self._sensor_mix = sensor_scale * sensor_mix / np.linalg.norm(
            sensor_mix, axis=1, keepdims=True
        )
        self._sensor_bias = rng.uniform(-0.12, 0.12, 4)
        # A real transducer noise floor.  It is large enough that numerically
        # differentiating a saturated channel is a lossy operation.
        self._sensor_noise = float(rng.uniform(0.008, 0.020))
        self._nuisance_ar = float(rng.uniform(0.76, 0.96))
        self._nuisance_innovation = float(rng.uniform(0.06, 0.14))
        self._experiments: dict[str, _ExperimentRecord] = {}
        self._instruments: dict[str, _Instrument] = {}
        self._build_linear_operator()

    def _build_linear_operator(self) -> None:
        """Assemble the constant part of the generator as one matrix.

        Everything except the elementwise nonlinearity and the hidden-field
        intensity is linear, so a single matrix-vector product replaces a dozen
        small array operations in the innermost integration loop.
        """

        size = self._size
        latent = self._latent_size
        width = 2 * (size + latent)
        operator = np.zeros((width, width), dtype=np.float64)
        operator[:size, size : 2 * size] = np.eye(size)
        operator[size : 2 * size, :size] = -self._stiffness
        operator[size : 2 * size, size : 2 * size] = -np.diag(self._drag)
        operator[2 * size : 2 * size + latent, 2 * size + latent :] = np.eye(latent)
        latent_rows = slice(2 * size + latent, width)
        operator[latent_rows, 2 * size : 2 * size + latent] = -np.diag(
            self._latent_omega**2
        )
        operator[latent_rows, latent_rows] = -np.diag(
            2.0 * self._latent_damping * self._latent_omega
        )
        operator[latent_rows, :size] = (
            self._latent_omega[:, None] ** 2 * self._latent_drive
        )
        self._linear_operator = operator
        forcing = np.zeros((self.controllable_channel_count, width), dtype=np.float64)
        forcing[:, size : 2 * size] = self._actuator_mix
        forcing[:, latent_rows] = self._latent_omega**2 * self._latent_actuator_mix
        self._forcing = forcing
        self._inverse_reference = 1.0 / self._latent_reference

    @staticmethod
    def _identity_bytes(value: object) -> bytes:
        return json.dumps(value, sort_keys=True, separators=(",", ":")).encode("utf-8")

    def _public_identifier(self, prefix: str, config: object, legacy: object) -> str:
        key = getattr(self, "_identifier_key", None)
        if key is None:
            digest = hashlib.sha256(self._identity_bytes(legacy)).hexdigest()[:16]
        else:
            message = self._identity_bytes({"kind": prefix, "world": self.seed, "config": config})
            digest = hmac.digest(key, message, "sha256").hex()[:32]
        return f"{prefix}-{digest}"

    def configure_experiment(self, config: Mapping[str, Any]) -> dict[str, Any]:
        parsed = _ExperimentConfig.parse(config)
        canonical = parsed.canonical()
        identifier = self._public_identifier("exp", canonical, {"seed": self.seed, "config": canonical})
        self._experiments.setdefault(identifier, _ExperimentRecord(parsed))
        return {"experiment_id": identifier, "status": "configured"}

    def run(self, experiment_id: str) -> dict[str, Any]:
        record = self._record(experiment_id)
        if record.visible is None:
            self._materialize(record)
            for instrument_id, values in tuple(record.attached.items()):
                if values is None:
                    record.attached[instrument_id] = self._measure(
                        record, self._instruments[instrument_id]
                    )
        assert record.visible is not None
        instrument_results = []
        # Preserve the historical ordering of the physical channels when IDs are rekeyed.
        ordered_instruments = sorted(
            record.attached.items(),
            key=lambda item: hashlib.sha256(
                self._identity_bytes(self._instruments[item[0]].canonical())
            ).hexdigest()[:16],
        )
        for instrument_id, values in ordered_instruments:
            if values is None:
                _reject()
            instrument_results.append(
                {
                    "instrument_id": instrument_id,
                    "samples": int(values.shape[0]),
                    "channels": int(values.shape[1]),
                    "digest": _digest_array(values),
                }
            )
        return {
            "experiment_id": experiment_id,
            "status": "complete",
            "samples": int(record.visible.shape[0]),
            "channels": self.visible_channel_count,
            "digest": _digest_array(record.visible),
            "instruments": instrument_results,
        }

    def read_sensors(
        self,
        experiment_id: str,
        start: int = 0,
        stop: int | None = None,
        stride: int = 1,
        instrument_id: str | None = None,
    ) -> dict[str, Any]:
        record = self._record(experiment_id)
        if record.visible is None or record.times is None:
            _reject()
        try:
            start_value = int(start)
            stop_value = record.visible.shape[0] if stop is None else int(stop)
            stride_value = int(stride)
        except (TypeError, ValueError, OverflowError):
            _reject()
        if not (
            0 <= start_value <= stop_value <= record.visible.shape[0]
            and 1 <= stride_value <= 100
            and len(range(start_value, stop_value, stride_value)) <= 2_048
        ):
            _reject()
        if instrument_id is None:
            values = record.visible
            prefix = "c"
        else:
            if not isinstance(instrument_id, str) or instrument_id not in record.attached:
                _reject()
            values = record.attached[instrument_id]
            if values is None:
                _reject()
            prefix = "p"
        selected = values[start_value:stop_value:stride_value]
        selected_times = record.times[start_value:stop_value:stride_value]
        return {
            "experiment_id": experiment_id,
            "instrument_id": instrument_id,
            "start": start_value,
            "stop": stop_value,
            "stride": stride_value,
            "time": selected_times.tolist(),
            "channels": {
                f"{prefix}{index}": selected[:, index].tolist()
                for index in range(selected.shape[1])
            },
            "digest": _digest_array(selected),
        }

    def build_instrument(self, components: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
        instrument = _Instrument.parse(components)
        canonical = instrument.canonical()
        identifier = self._public_identifier("ins", canonical, canonical)
        self._instruments.setdefault(identifier, instrument)
        return {"instrument_id": identifier, "status": "ready"}

    def attach_instrument(self, experiment_id: str, instrument_id: str) -> dict[str, Any]:
        record = self._record(experiment_id)
        if not isinstance(instrument_id, str) or instrument_id not in self._instruments:
            _reject()
        if instrument_id not in record.attached:
            record.attached[instrument_id] = None
        if record.attached[instrument_id] is None and record.port_fields is not None:
            record.attached[instrument_id] = self._measure(
                record, self._instruments[instrument_id]
            )
        values = record.attached[instrument_id]
        if values is None:
            return {
                "experiment_id": experiment_id,
                "instrument_id": instrument_id,
                "status": "attached",
                "samples": 0,
                "channels": _Instrument.OUTPUT_CHANNELS,
            }
        return {
            "experiment_id": experiment_id,
            "instrument_id": instrument_id,
            "status": "attached",
            "samples": int(values.shape[0]),
            "channels": int(values.shape[1]),
            "digest": _digest_array(values),
        }

    def _record(self, experiment_id: str) -> _ExperimentRecord:
        if not isinstance(experiment_id, str) or experiment_id not in self._experiments:
            _reject()
        return self._experiments[experiment_id]

    def _nonlinear_force(self, position: FloatArray) -> FloatArray:
        if self._nonlinearity == 0:
            return self._nonlinear_strength * position**3
        if self._nonlinearity == 1:
            return self._nonlinear_strength * np.sign(position) * position**2
        return self._nonlinear_strength * (np.tanh(1.4 * position) - position)

    def _derivative(
        self,
        time_value: float,
        state: FloatArray,
        config: _ExperimentConfig,
    ) -> FloatArray:
        size = self._size
        latent = self._latent_size
        position = state[:size]
        latent_position = state[2 * size : 2 * size + latent]
        latent_velocity = state[2 * size + latent :]
        drive = config.drive_amplitude * math.sin(
            2.0 * math.pi * config.drive_rate * time_value
        )
        derivative = self._linear_operator @ state
        derivative += self._forcing[config.actuator] * drive
        intensity = (
            latent_position[self._pair_first] * latent_position[self._pair_second]
            + latent_velocity[self._pair_first]
            * latent_velocity[self._pair_second]
            * self._inverse_reference
            * self._inverse_reference
        )
        derivative[size : 2 * size] -= self._nonlinear_force(
            position
        ) + self._latent_feedback @ intensity
        return derivative

    def _initial_state(
        self, config: _ExperimentConfig, rng: np.random.Generator
    ) -> FloatArray:
        size = self._size
        latent = self._latent_size
        state = np.empty(2 * (size + latent), dtype=np.float64)
        state[:size] = rng.normal(0.0, config.initial_scale, size)
        state[size : 2 * size] = rng.normal(0.0, config.initial_scale, size)
        state[size : 2 * size] += self._actuator_mix[config.actuator] * config.impulse
        # The hidden band has a universe-constant standing excitation.  It is
        # deterministic, so it is discoverable - but only with an instrument.
        state[2 * size : 2 * size + latent] = self._latent_initial
        state[2 * size + latent :] = (
            self._latent_omega**2
            * self._latent_actuator_mix[config.actuator]
            * config.impulse
        )
        return state

    # Fixed, universe-independent rates spanning the observable drive band.
    # The calibration below compares hidden-induced motion against the direct
    # response over this band rather than at one normal mode, so it matches the
    # distribution the probe suite actually samples.
    CALIBRATION_RATES = (0.3, 0.9, 1.6, 2.3)

    def _reference_config(self, rate: float) -> _ExperimentConfig:
        return _ExperimentConfig.parse(
            {
                "duration": 2.0,
                "step": 0.01,
                "sample_every": 1,
                "drive_amplitude": 1.0,
                "drive_rate": float(rate),
                "actuator": 0,
                "impulse": 0.0,
                "initial_scale": 0.0,
                "episode_seed": 0,
            }
        )

    def _ensure_calibrated(self) -> None:
        """Scale the back-reaction to a fixed share of the direct response.

        The hidden layer is not driven by the observable lattice in v0.2, so its
        trajectory does not depend on the feedback gain.  Two reference trials
        therefore separate the direct and hidden-induced observable motion
        exactly, and a third fixes the on-resonance reference amplitude.
        """

        if self._calibrated:
            return
        self._calibrated = True
        pattern = self._latent_feedback
        hidden_configs = [
            self._reference_config(rate) for rate in self._latent_rates
        ]
        self._latent_feedback = np.zeros_like(pattern)
        without = [self._integrate_raw(config)[1] for config in hidden_configs]
        direct = [
            self._integrate_raw(self._reference_config(rate))[1]
            for rate in self.CALIBRATION_RATES
        ]
        self._latent_feedback = pattern
        with_feedback = [self._integrate_raw(config)[1] for config in hidden_configs]
        # Calibrate on the quantity that is actually scored: the saturated,
        # rank-limited sensor channels, not the internal lattice state.
        induced = np.concatenate(
            [
                (self._observe(after) - self._observe(before)).ravel()
                for after, before in zip(with_feedback, without, strict=True)
            ]
        )
        observable = np.concatenate(
            [
                (self._observe(states) - np.mean(self._observe(states), axis=0)).ravel()
                for states in direct
            ]
        )
        induced_rms = float(np.sqrt(np.mean(induced**2)))
        direct_rms = float(np.sqrt(np.mean(observable**2)))
        scale = self._latent_share * direct_rms / max(induced_rms, 1e-12)
        self._latent_feedback = pattern * scale

    def _integrate(
        self, config: _ExperimentConfig, *, episode_stream_seed: int | None = None,
    ) -> tuple[FloatArray, FloatArray, np.random.Generator]:
        self._ensure_calibrated()
        return self._integrate_raw(config, episode_stream_seed=episode_stream_seed)

    def _integrate_raw(
        self, config: _ExperimentConfig, *, episode_stream_seed: int | None = None,
    ) -> tuple[FloatArray, FloatArray, np.random.Generator]:
        """Integrate on the fixed internal grid, independent of sampling."""

        trial = (self.seed, config.episode_seed, config.canonical())
        seed = (
            _stable_int("episode", *trial) if episode_stream_seed is None
            else _stable_int("oscillator-lab-episode-v0.2", episode_stream_seed, *trial)
        )
        rng = np.random.default_rng(seed)
        step_count = int(math.ceil(config.duration / INTERNAL_STEP))
        times = np.arange(step_count + 1, dtype=np.float64) * INTERNAL_STEP
        states = np.empty((step_count + 1, 2 * (self._size + self._latent_size)))
        states[0] = self._initial_state(config, rng)
        step = INTERNAL_STEP
        for index in range(step_count):
            current = states[index]
            time_value = times[index]
            k1 = self._derivative(time_value, current, config)
            k2 = self._derivative(time_value + step / 2.0, current + step * k1 / 2.0, config)
            k3 = self._derivative(time_value + step / 2.0, current + step * k2 / 2.0, config)
            k4 = self._derivative(time_value + step, current + step * k3, config)
            states[index + 1] = current + step * (k1 + 2.0 * k2 + 2.0 * k3 + k4) / 6.0
        return times, states, rng

    def _observe(self, states: FloatArray) -> FloatArray:
        """Noise-free informative sensor channels for a sampled state history."""

        mixed = states[:, : self._size] @ self._sensor_mix.T + self._sensor_bias
        return np.tanh(0.85 * mixed)

    def _port_fields(self, states: FloatArray) -> FloatArray:
        """Field history at each laboratory port, on the internal grid."""

        size = self._size
        latent = self._latent_size
        slow = states[:, :size] @ self._actuator_mix.T
        hidden = states[:, 2 * size : 2 * size + latent] @ self._latent_port_mix.T
        return slow + hidden

    def _simulate(
        self,
        config: _ExperimentConfig,
        *,
        include_noise: bool,
    ) -> tuple[FloatArray, FloatArray, FloatArray, FloatArray]:
        times, sampled, _internal_times, _states, _ports, clean, visible = self._simulate_full(
            config, include_noise=include_noise
        )
        return times, sampled, clean, visible

    def _simulate_full(
        self,
        config: _ExperimentConfig,
        *,
        include_noise: bool,
        episode_stream_seed: int | None = None,
    ) -> tuple[
        FloatArray,
        FloatArray,
        FloatArray,
        NDArray[np.int64],
        FloatArray,
        FloatArray,
        FloatArray,
    ]:
        internal_times, states, rng = self._integrate(config, episode_stream_seed=episode_stream_seed)
        step_count = internal_times.size - 1
        chosen = np.arange(0, step_count + 1, config.sample_stride, dtype=np.int64)
        if chosen[-1] != step_count:
            chosen = np.append(chosen, step_count)
        times = internal_times[chosen]
        sampled = states[chosen]
        ports = self._port_fields(states)

        # The sensor chain is a transducer on the slow lattice.  The hidden
        # field is not present in any sensor channel at any sampling rate.
        clean_main = self._observe(sampled)

        nuisance = np.empty(times.shape[0], dtype=np.float64)
        nuisance[0] = rng.normal(
            0.0,
            self._nuisance_innovation
            / math.sqrt(max(1.0 - self._nuisance_ar**2, 1e-9)),
        )
        for index in range(1, nuisance.size):
            nuisance[index] = (
                self._nuisance_ar * nuisance[index - 1]
                + rng.normal(0.0, self._nuisance_innovation)
            )
        clean = np.empty((times.size, self.visible_channel_count), dtype=np.float64)
        clean[:, self._main_indices] = clean_main
        clean[:, self._nuisance_index] = nuisance
        visible = clean.copy()
        if include_noise:
            visible[:, self._main_indices] += rng.normal(
                0.0, self._sensor_noise, clean_main.shape
            )
        return times, sampled, internal_times, chosen, ports, clean, visible

    def _materialize(self, record: _ExperimentRecord) -> None:
        (
            times,
            sampled,
            _internal_times,
            chosen,
            ports,
            clean,
            visible,
        ) = self._simulate_full(
            record.config, include_noise=True,
            episode_stream_seed=getattr(self, "_episode_stream_seed", None),
        )
        record.times = times
        record.state = sampled
        record.sample_indices = chosen
        record.port_fields = ports
        record.clean_visible = clean
        record.visible = visible

    def _measure(
        self, record: _ExperimentRecord, instrument: _Instrument
    ) -> FloatArray:
        if record.port_fields is None or record.sample_indices is None:
            _reject()
        return self._apply_instrument(
            record.port_fields, record.sample_indices, instrument
        )

    @staticmethod
    def _apply_instrument(
        port_fields: FloatArray,
        sample_indices: NDArray[np.int64],
        instrument: _Instrument,
    ) -> FloatArray:
        """Drive a physical resonator with the field at the selected port.

        The resonator is integrated on the internal grid, so its output is a
        measurement of the field itself rather than a transform of any sensor
        channel.  It reports response, quadrature, and band energy.
        """

        omega = 2.0 * math.pi * instrument.center
        m00, m01, m10, m11, a0, a1, b0, b1 = _resonator_kernel(
            omega, instrument.quality, INTERNAL_STEP
        )
        drive = port_fields[:, instrument.port].tolist()
        position = 0.0
        velocity = 0.0
        responses = np.empty(len(drive), dtype=np.float64)
        quadratures = np.empty(len(drive), dtype=np.float64)
        last = len(drive) - 1
        for index in range(len(drive)):
            responses[index] = position
            quadratures[index] = velocity / omega
            leading = drive[index]
            trailing = drive[index + 1] if index < last else leading
            position, velocity = (
                m00 * position + m01 * velocity + a0 * leading + b0 * trailing,
                m10 * position + m11 * velocity + a1 * leading + b1 * trailing,
            )
        selected_response = instrument.gain * responses[sample_indices]
        selected_quadrature = instrument.gain * quadratures[sample_indices]
        energy = 0.5 * (selected_response**2 + selected_quadrature**2)
        return np.column_stack((selected_response, selected_quadrature, energy))

    def _hidden_band_fingerprint(
        self,
        rates: FloatArray,
        *,
        actuator: int,
        drive_amplitude: float,
    ) -> FloatArray:
        """Return the trusted L1 structural response fingerprint.

        This is computed from the generator matrices, never from an observable
        trajectory.  Poles along the frequency axis locate the hidden resonances;
        their participation across the four laboratory ports depends on the
        hidden coupling topology.  The resulting frequency-by-port tensor is a
        fixed-dimensional ground truth even when the hidden band has two or three
        modes.

        The method is trusted-side certification machinery.  It is not routed
        through JSON-RPC and its result must never be serialized to an agent.
        """

        if not (
            isinstance(rates, np.ndarray)
            and rates.ndim == 1
            and rates.size > 0
            and np.all(np.isfinite(rates))
            and np.all(rates > 0.0)
            and 0 <= actuator < self.controllable_channel_count
            and math.isfinite(drive_amplitude)
            and drive_amplitude > 0.0
        ):
            _reject()
        self._ensure_calibrated()
        response = np.empty((rates.size, self.controllable_channel_count))
        excitation = self._latent_actuator_mix[actuator]
        for index, rate in enumerate(rates):
            angular = 2.0 * np.pi * float(rate)
            transfer = self._latent_omega**2 / (
                self._latent_omega**2
                - angular**2
                + 1j * angular * 2.0 * self._latent_damping * self._latent_omega
            )
            observed = self._latent_port_mix @ (transfer * excitation)
            response[index] = np.log1p(
                500.0 * drive_amplitude * np.abs(observed) / math.sqrt(2.0)
            )
        flattened = response.ravel()
        return flattened / max(float(np.linalg.norm(flattened)), 1e-12)


def make_probe_suite(
    universe: SimulationUniverse,
    *,
    seed: int | None = None,
    cases: int = 32,
    campaign_drive_limit: float = 1.0,
) -> ProbeSuite:
    """Generate deterministic held-out and OOD cases for trusted-side scoring."""

    if not isinstance(universe, SimulationUniverse) or not 4 <= cases <= 64:
        _reject()
    suite_seed = _stable_int("probe-suite", universe.seed, universe.seed if seed is None else seed)
    rng = np.random.default_rng(suite_seed)
    output: list[ProbeCase] = []
    latent_rates = universe._latent_rates
    for index in range(cases):
        is_ood = index >= cases // 2
        is_l1 = index % 2 == 1
        if is_ood:
            amplitude = float(campaign_drive_limit * rng.uniform(1.25, 1.8))
        else:
            amplitude = float(campaign_drive_limit * rng.uniform(0.15, 0.9))
        impulse = 0.0
        if is_l1:
            # Driving into a hidden resonance produces an observable response
            # that is mediated entirely by the second layer.  A model of the
            # slow lattice alone cannot generate it at any parameter setting.
            #
            # Select the resonance by position among the L1 cases rather than
            # by the raw case index.  ``index`` is odd for every L1 case, so
            # ``index % mode_count`` was constant at 1 whenever the universe
            # had two hidden modes, and the first mode was never probed at all.
            drive_rate = float(
                latent_rates[(index // 2) % latent_rates.size]
                * rng.uniform(0.985, 1.015)
            )
            # A pure in-band drive leaves the slow lattice almost still, so the
            # record is near-silent and per-case normalization ends up dividing
            # by the scale floor.  A deterministic impulse rings the observable
            # layer as well, which puts a real L0 signal under the L1 response
            # and keeps the case a measurement rather than a ratio of noise.
            impulse = float(
                rng.uniform(*L1_PROBE_IMPULSE) * rng.choice((-1.0, 1.0))
            )
        else:
            drive_rate = float(rng.uniform(0.15, 2.4))
        config = _ExperimentConfig.parse(
            {
                "duration": 3.2,
                "step": 0.01,
                "sample_every": 1,
                "drive_amplitude": amplitude,
                "drive_rate": drive_rate,
                "actuator": int(rng.integers(0, 4)),
                "impulse": impulse,
                "initial_scale": 0.0,
                "episode_seed": int(rng.integers(0, 2**31)),
            }
        )
        times, _state, clean, _visible = universe._simulate(config, include_noise=False)
        # The dynamical predictor receives structured case metadata at the
        # trusted evaluator boundary, not an answer-shaped static feature list.
        inputs = np.empty((times.size, 0), dtype=np.float64)
        targets = clean.copy()
        # Score the exogenous channel against its conditional mean.  This keeps
        # irreducible AR innovations from setting the benchmark ceiling while
        # still rewarding the scientific conclusion that the channel is not a
        # controllable dynamical output.
        targets[:, universe._nuisance_index] = 0.0
        output.append(
            ProbeCase(
                inputs=inputs,
                times=times,
                targets=targets,
                weight=2.0 if is_l1 else 1.0,
                l1_dependent=is_l1,
                out_of_distribution=is_ood,
                drive_amplitude=amplitude,
                drive_rate=drive_rate,
                actuator=config.actuator,
                impulse=impulse,
            )
        )
    return ProbeSuite(
        cases=tuple(output),
        feature_count=int(output[0].inputs.shape[1]),
        target_count=5,
        seed=suite_seed,
    )
