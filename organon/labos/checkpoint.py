"""A non-executable v0 predictor DSL and aggregate-only checkpoint endpoint."""

from __future__ import annotations

import json
import math
import numpy as np
from dataclasses import dataclass, field
from decimal import Decimal, InvalidOperation
from threading import RLock
from typing import TYPE_CHECKING, Any, Callable, Mapping, Sequence

if TYPE_CHECKING:
    from organon.score.ensemble import EnsemblePredictor


class PredictorDSLError(ValueError):
    """Raised when a predictor payload falls outside the restricted DSL."""


class CheckpointError(RuntimeError):
    """Raised for invalid checkpoint submissions or evaluator output."""


def _finite_number(value: Any, *, limit: float) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise PredictorDSLError("predictor parameters must be JSON numbers")
    try:
        number = float(value)
    except OverflowError as exc:
        raise PredictorDSLError("predictor parameters exceed the numerical range") from exc
    if not math.isfinite(number) or abs(number) > limit:
        raise PredictorDSLError(f"predictor parameter exceeds finite limit {limit}")
    return number


def _numeric_vector(
    value: Any,
    *,
    name: str,
    limit: float,
    max_length: int,
) -> tuple[float, ...]:
    if not isinstance(value, list) or not value:
        raise PredictorDSLError(f"{name} must be a non-empty JSON array")
    if len(value) > max_length:
        raise PredictorDSLError(f"{name} exceeds maximum length {max_length}")
    return tuple(_finite_number(item, limit=limit) for item in value)


def _numeric_matrix(
    value: Any,
    *,
    name: str,
    limit: float,
    max_features: int,
    max_outputs: int,
) -> tuple[tuple[float, ...], ...]:
    if not isinstance(value, list) or not value:
        raise PredictorDSLError(f"{name} must be a non-empty JSON array")
    if isinstance(value[0], list):
        if len(value) > max_outputs:
            raise PredictorDSLError(f"{name} exceeds maximum outputs {max_outputs}")
        rows = tuple(
            _numeric_vector(
                row, name=name, limit=limit, max_length=max_features
            )
            for row in value
        )
    else:
        rows = (
            _numeric_vector(
                value, name=name, limit=limit, max_length=max_features
            ),
        )
    widths = {len(row) for row in rows}
    if len(widths) != 1:
        raise PredictorDSLError(f"{name} rows must have equal lengths")
    return rows


@dataclass(frozen=True)
class LatentBand:
    """An optional hidden resonant layer coupled to the observable lattice.

    The layer is a second-order block with the same shape as the observable
    one.  It reaches the observable state only through the intensity of the
    hidden field: the vector of pairwise products of the layer's coordinates
    and rates.  Intensity is quadratic, and therefore rectifying, which is what
    makes it impossible to absorb into the observable block's linear or
    elementwise nonlinear terms.

    Because every pairwise product is present, the block is invariant under a
    change of latent basis: any invertible relabelling of the hidden
    coordinates can be absorbed by the remaining maps.  A submitter therefore
    never has to recover the generator's own modal basis, only some basis that
    spans the hidden layer.
    """

    mode_count: int
    coupling_matrix: tuple[tuple[float, ...], ...]
    damping_matrix: tuple[tuple[float, ...], ...]
    initial_amplitude: tuple[float, ...]
    drive_map: tuple[tuple[float, ...], ...]
    actuator_map: tuple[tuple[float, ...], ...]
    reference_frequency: float
    feedback_map: tuple[tuple[float, ...], ...]

    MAX_MODES = 4
    MIN_FREQUENCY = 0.02
    MAX_FREQUENCY = 60.0

    @staticmethod
    def intensity_pairs(mode_count: int) -> tuple[tuple[int, int], ...]:
        """Canonical ordering of the pairwise intensity channels."""

        return tuple(
            (first, second)
            for first in range(mode_count)
            for second in range(first, mode_count)
        )


@dataclass(frozen=True)
class RestrictedPredictor:
    """A data-only second-order dynamical model integrated by the harness."""

    template: str
    state_dimension: int
    coupling_matrix: tuple[tuple[float, ...], ...]
    damping_matrix: tuple[tuple[float, ...], ...]
    nonlinearity: str
    nonlinear_strength: tuple[float, ...]
    actuator_map: tuple[tuple[float, ...], ...]
    observation_map: tuple[tuple[float, ...], ...]
    observation_bias: tuple[float, ...]
    integration_step: float
    latent: LatentBand | None = None

    MAX_PAYLOAD_BYTES = 128 * 1024
    MAX_STATE_DIMENSION = 8
    OUTPUTS = 5
    ACTUATORS = 4
    MAX_ABS_PARAMETER = 1_000_000.0
    TEMPLATE = "dynamical_system"
    NONLINEARITIES = frozenset(
        {"cubic", "signed_quadratic", "tanh_residual"}
    )

    @classmethod
    def from_payload(cls, payload: Mapping[str, Any]) -> "RestrictedPredictor":
        if not isinstance(payload, Mapping):
            raise PredictorDSLError("predictor payload must be an object")
        try:
            encoded = json.dumps(payload, allow_nan=False, separators=(",", ":"))
        except (TypeError, ValueError) as exc:
            raise PredictorDSLError("predictor payload must be finite JSON data") from exc
        if len(encoded.encode("utf-8")) > cls.MAX_PAYLOAD_BYTES:
            raise PredictorDSLError("predictor payload is too large")
        allowed = {
            "template",
            "state_dimension",
            "coupling_matrix",
            "damping_matrix",
            "nonlinearity",
            "nonlinear_strength",
            "actuator_map",
            "observation_map",
            "observation_bias",
            "integration_step",
            "latent",
        }
        extra = set(payload) - allowed
        if extra:
            raise PredictorDSLError(f"unsupported predictor fields: {sorted(extra)}")
        if payload.get("template") != cls.TEMPLATE:
            raise PredictorDSLError("template must be 'dynamical_system'")
        dimension = payload.get("state_dimension")
        if isinstance(dimension, bool) or not isinstance(dimension, int):
            raise PredictorDSLError("state_dimension must be an integer")
        if not 1 <= dimension <= cls.MAX_STATE_DIMENSION:
            raise PredictorDSLError(
                f"state_dimension must be between 1 and {cls.MAX_STATE_DIMENSION}"
            )

        def matrix(name: str, rows: int, columns: int) -> tuple[tuple[float, ...], ...]:
            parsed = _numeric_matrix(
                payload.get(name),
                name=name,
                limit=cls.MAX_ABS_PARAMETER,
                max_features=max(columns, cls.MAX_STATE_DIMENSION),
                max_outputs=max(rows, cls.OUTPUTS, cls.ACTUATORS),
            )
            if len(parsed) != rows or any(len(row) != columns for row in parsed):
                raise PredictorDSLError(
                    f"{name} must have shape {rows} x {columns}"
                )
            return parsed

        def vector(name: str, length: int) -> tuple[float, ...]:
            parsed = _numeric_vector(
                payload.get(name),
                name=name,
                limit=cls.MAX_ABS_PARAMETER,
                max_length=max(length, cls.MAX_STATE_DIMENSION),
            )
            if len(parsed) != length:
                raise PredictorDSLError(f"{name} must have length {length}")
            return parsed

        nonlinearity = payload.get("nonlinearity")
        if nonlinearity not in cls.NONLINEARITIES:
            raise PredictorDSLError(
                f"nonlinearity must be one of {sorted(cls.NONLINEARITIES)}"
            )
        step = _finite_number(
            payload.get("integration_step"), limit=cls.MAX_ABS_PARAMETER
        )
        if not 0.001 <= step <= 0.05:
            raise PredictorDSLError("integration_step must be between 0.001 and 0.05")
        return cls(
            latent=cls._parse_latent(payload.get("latent"), dimension),
            template=cls.TEMPLATE,
            state_dimension=dimension,
            coupling_matrix=matrix("coupling_matrix", dimension, dimension),
            damping_matrix=matrix("damping_matrix", dimension, dimension),
            nonlinearity=str(nonlinearity),
            nonlinear_strength=vector("nonlinear_strength", dimension),
            actuator_map=matrix("actuator_map", cls.ACTUATORS, dimension),
            observation_map=matrix("observation_map", cls.OUTPUTS, dimension),
            observation_bias=vector("observation_bias", cls.OUTPUTS),
            integration_step=step,
        )

    @classmethod
    def _parse_latent(cls, payload: Any, dimension: int) -> LatentBand | None:
        if payload is None:
            return None
        if not isinstance(payload, Mapping):
            raise PredictorDSLError("latent must be an object")
        allowed = {
            "mode_count",
            "coupling_matrix",
            "damping_matrix",
            "initial_amplitude",
            "drive_map",
            "actuator_map",
            "reference_frequency",
            "feedback_map",
        }
        extra = set(payload) - allowed
        if extra:
            raise PredictorDSLError(f"unsupported latent fields: {sorted(extra)}")
        modes = payload.get("mode_count")
        if isinstance(modes, bool) or not isinstance(modes, int):
            raise PredictorDSLError("latent mode_count must be an integer")
        if not 1 <= modes <= LatentBand.MAX_MODES:
            raise PredictorDSLError(
                f"latent mode_count must be between 1 and {LatentBand.MAX_MODES}"
            )

        def vector(name: str, length: int) -> tuple[float, ...]:
            parsed = _numeric_vector(
                payload.get(name),
                name=f"latent.{name}",
                limit=cls.MAX_ABS_PARAMETER,
                max_length=max(length, LatentBand.MAX_MODES),
            )
            if len(parsed) != length:
                raise PredictorDSLError(f"latent.{name} must have length {length}")
            return parsed

        def matrix(name: str, rows: int, columns: int) -> tuple[tuple[float, ...], ...]:
            parsed = _numeric_matrix(
                payload.get(name),
                name=f"latent.{name}",
                limit=cls.MAX_ABS_PARAMETER,
                max_features=max(columns, cls.MAX_STATE_DIMENSION),
                max_outputs=max(rows, cls.ACTUATORS, cls.MAX_STATE_DIMENSION),
            )
            if len(parsed) != rows or any(len(row) != columns for row in parsed):
                raise PredictorDSLError(f"latent.{name} must have shape {rows} x {columns}")
            return parsed

        reference = _finite_number(
            payload.get("reference_frequency"), limit=cls.MAX_ABS_PARAMETER
        )
        if not LatentBand.MIN_FREQUENCY <= reference <= LatentBand.MAX_FREQUENCY:
            raise PredictorDSLError(
                "latent reference_frequency must lie between "
                f"{LatentBand.MIN_FREQUENCY} and {LatentBand.MAX_FREQUENCY}"
            )
        return LatentBand(
            mode_count=modes,
            coupling_matrix=matrix("coupling_matrix", modes, modes),
            damping_matrix=matrix("damping_matrix", modes, modes),
            initial_amplitude=vector("initial_amplitude", modes),
            drive_map=matrix("drive_map", modes, dimension),
            actuator_map=matrix("actuator_map", cls.ACTUATORS, modes),
            reference_frequency=reference,
            feedback_map=matrix(
                "feedback_map", dimension, len(LatentBand.intensity_pairs(modes))
            ),
        )

    @property
    def feature_count(self) -> int:
        return 0

    @property
    def output_count(self) -> int:
        return len(self.observation_map)

    def predict(self, features: Sequence[int | float]) -> tuple[float, ...]:
        raise PredictorDSLError("dynamical predictors require trajectory metadata")

    def predict_many(
        self, rows: Sequence[Sequence[int | float]]
    ) -> tuple[tuple[float, ...], ...]:
        raise PredictorDSLError("dynamical predictors require trajectory metadata")

    def predict_scalar(self, features: Sequence[int | float]) -> float:
        raise PredictorDSLError("dynamical predictors do not produce scalar rows")

    def predict_trajectory(
        self,
        times: Sequence[int | float],
        *,
        drive_amplitude: float,
        drive_rate: float,
        actuator: int,
        impulse: float = 0.0,
    ) -> tuple[tuple[float, ...], ...]:
        """Integrate the submitted model at the requested observation times."""

        observed_times = np.asarray(times, dtype=np.float64)
        if (
            observed_times.ndim != 1
            or observed_times.size < 2
            or not np.all(np.isfinite(observed_times))
            or observed_times[0] != 0.0
            or np.any(np.diff(observed_times) <= 0.0)
        ):
            raise PredictorDSLError("trajectory times must increase from zero")
        amplitude = _finite_number(drive_amplitude, limit=self.MAX_ABS_PARAMETER)
        rate = _finite_number(drive_rate, limit=self.MAX_ABS_PARAMETER)
        kick = _finite_number(impulse, limit=self.MAX_ABS_PARAMETER)
        if isinstance(actuator, bool) or not isinstance(actuator, int) or not 0 <= actuator < 4:
            raise PredictorDSLError("actuator must be between 0 and 3")

        coupling = np.asarray(self.coupling_matrix, dtype=np.float64)
        damping = np.asarray(self.damping_matrix, dtype=np.float64)
        nonlinear_strength = np.asarray(self.nonlinear_strength, dtype=np.float64)
        actuator_map = np.asarray(self.actuator_map, dtype=np.float64)
        observation = np.asarray(self.observation_map, dtype=np.float64)
        bias = np.asarray(self.observation_bias, dtype=np.float64)
        dimension = self.state_dimension
        band = self.latent
        modes = 0 if band is None else band.mode_count
        if band is None:
            latent_coupling = np.zeros((0, 0), dtype=np.float64)
            latent_damping = np.zeros((0, 0), dtype=np.float64)
            latent_drive = np.zeros((0, dimension), dtype=np.float64)
            latent_actuator = np.zeros((4, 0), dtype=np.float64)
            latent_reference = 1.0
            latent_feedback = np.zeros((dimension, 0), dtype=np.float64)
            first_index = np.zeros(0, dtype=np.int64)
            second_index = np.zeros(0, dtype=np.int64)
        else:
            latent_coupling = np.asarray(band.coupling_matrix, dtype=np.float64)
            latent_damping = np.asarray(band.damping_matrix, dtype=np.float64)
            latent_drive = np.asarray(band.drive_map, dtype=np.float64)
            latent_actuator = np.asarray(band.actuator_map, dtype=np.float64)
            latent_reference = 2.0 * np.pi * band.reference_frequency
            latent_feedback = np.asarray(band.feedback_map, dtype=np.float64)
            pairs = LatentBand.intensity_pairs(modes)
            first_index = np.asarray([item[0] for item in pairs], dtype=np.int64)
            second_index = np.asarray([item[1] for item in pairs], dtype=np.int64)
        inverse_reference = 1.0 / latent_reference

        state = np.zeros(2 * (dimension + modes), dtype=np.float64)
        state[dimension : 2 * dimension] = actuator_map[actuator] * kick
        if band is not None:
            state[2 * dimension : 2 * dimension + modes] = np.asarray(
                band.initial_amplitude, dtype=np.float64
            )
            state[2 * dimension + modes :] = latent_actuator[actuator] * kick

        def derivative(time_value: float, current: np.ndarray) -> np.ndarray:
            position = current[:dimension]
            velocity = current[dimension : 2 * dimension]
            latent_position = current[2 * dimension : 2 * dimension + modes]
            latent_velocity = current[2 * dimension + modes :]
            if self.nonlinearity == "cubic":
                nonlinear = nonlinear_strength * position**3
            elif self.nonlinearity == "signed_quadratic":
                nonlinear = nonlinear_strength * np.sign(position) * position**2
            else:
                nonlinear = nonlinear_strength * (np.tanh(1.4 * position) - position)
            scalar_drive = amplitude * math.sin(2.0 * math.pi * rate * time_value)
            drive = actuator_map[actuator] * scalar_drive
            intensity = (
                latent_position[first_index] * latent_position[second_index]
                + latent_velocity[first_index]
                * latent_velocity[second_index]
                * inverse_reference
                * inverse_reference
            )
            acceleration = (
                drive
                - coupling @ position
                - damping @ velocity
                - nonlinear
                - latent_feedback @ intensity
            )
            latent_acceleration = (
                -latent_coupling @ latent_position
                - latent_damping @ latent_velocity
                + latent_drive @ position
                + latent_actuator[actuator] * scalar_drive
            )
            return np.concatenate(
                (velocity, acceleration, latent_velocity, latent_acceleration)
            )

        rows: list[tuple[float, ...]] = []
        current_time = 0.0
        for target_time in observed_times:
            while current_time + 1e-12 < target_time:
                step = min(self.integration_step, float(target_time - current_time))
                k1 = derivative(current_time, state)
                k2 = derivative(current_time + step / 2.0, state + step * k1 / 2.0)
                k3 = derivative(current_time + step / 2.0, state + step * k2 / 2.0)
                k4 = derivative(current_time + step, state + step * k3)
                state = state + step * (k1 + 2.0 * k2 + 2.0 * k3 + k4) / 6.0
                current_time += step
                if not np.all(np.isfinite(state)) or np.max(np.abs(state)) > 1e8:
                    raise PredictorDSLError("dynamical predictor integration diverged")
            output = np.tanh(observation @ state[:dimension] + bias)
            rows.append(tuple(float(value) for value in output))
        return tuple(rows)


def _budget_fraction(value: Decimal | int | float | str) -> Decimal:
    try:
        fraction = value if isinstance(value, Decimal) else Decimal(str(value))
    except (InvalidOperation, ValueError) as exc:
        raise CheckpointError(f"invalid budget fraction {value!r}") from exc
    if not fraction.is_finite() or not Decimal("0") <= fraction <= Decimal("1"):
        raise CheckpointError("budget fraction must be between zero and one")
    return fraction


@dataclass(frozen=True)
class CheckpointResult:
    sequence: int
    agent_id: str
    budget_fraction: Decimal
    label: str
    metrics: Mapping[str, int | float | bool | None]
    predictor: RestrictedPredictor | EnsemblePredictor = field(repr=False)

    def as_dict(self) -> dict[str, Any]:
        return {
            "sequence": self.sequence,
            "agent_id": self.agent_id,
            "budget_fraction": str(self.budget_fraction),
            "label": self.label,
            "metrics": dict(self.metrics),
        }


class CheckpointEndpoint:
    """Parse a safe predictor and expose only scalar aggregate evaluator output."""

    def __init__(
        self,
        evaluator: Callable[..., Mapping[str, Any]],
        *,
        report_fractions: Sequence[Decimal | int | float | str] = (
            Decimal("0.25"),
            Decimal("0.50"),
            Decimal("1.00"),
        ),
        allow_unscheduled: bool = False,
        predictor_parser: Callable[[Mapping[str, Any]], RestrictedPredictor | EnsemblePredictor] = RestrictedPredictor.from_payload,
    ) -> None:
        self._evaluator = evaluator
        self._predictor_parser = predictor_parser
        self.report_fractions = frozenset(
            _budget_fraction(value) for value in report_fractions
        )
        self.allow_unscheduled = allow_unscheduled
        self._records: list[CheckpointResult] = []
        self._lock = RLock()

    @property
    def records(self) -> tuple[CheckpointResult, ...]:
        with self._lock:
            return tuple(self._records)

    @staticmethod
    def _aggregate_metrics(metrics: Mapping[str, Any]) -> dict[str, int | float | bool | None]:
        if not isinstance(metrics, Mapping) or not metrics:
            raise CheckpointError("evaluator must return aggregate scalar metrics")
        result: dict[str, int | float | bool | None] = {}
        for name, value in metrics.items():
            if not isinstance(name, str) or not name:
                raise CheckpointError("metric names must be non-empty strings")
            if value is None or isinstance(value, bool):
                result[name] = value
            elif isinstance(value, Decimal):
                numeric = float(value)
                if not math.isfinite(numeric):
                    raise CheckpointError("checkpoint metric is non-finite")
                result[name] = numeric
            elif isinstance(value, (int, float)) and not isinstance(value, bool):
                if isinstance(value, float) and not math.isfinite(value):
                    raise CheckpointError("checkpoint metric is non-finite")
                result[name] = value
            else:
                raise CheckpointError(
                    "checkpoint endpoint may reveal aggregate scalar metrics only"
                )
        return result

    def submit(
        self,
        *,
        agent_id: str,
        budget_fraction: Decimal | int | float | str,
        predictor_payload: Mapping[str, Any],
        label: str = "budget_checkpoint",
    ) -> CheckpointResult:
        if not agent_id or not label:
            raise CheckpointError("agent_id and checkpoint label are required")
        fraction = _budget_fraction(budget_fraction)
        if not self.allow_unscheduled and fraction not in self.report_fractions:
            raise CheckpointError(f"no report checkpoint is scheduled at {fraction}")
        predictor = self._predictor_parser(predictor_payload)
        metrics = self._aggregate_metrics(self._evaluator(predictor))
        with self._lock:
            result = CheckpointResult(
                sequence=len(self._records),
                agent_id=agent_id,
                budget_fraction=fraction,
                label=label,
                metrics=metrics,
                predictor=predictor,
            )
            self._records.append(result)
            return result
