"""Trusted reachability diagnostics for the dynamical predictor language."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np

from organon.labos.checkpoint import RestrictedPredictor
from organon.sim.engine import INTERNAL_STEP, ProbeSuite, SimulationUniverse

from .restricted import evaluate_restricted_predictor


NONLINEARITY_NAMES = {
    0: "cubic",
    1: "signed_quadratic",
    2: "tanh_residual",
}


def zero_dynamical_payload() -> dict[str, Any]:
    """Return the neutral five-output no-dynamics benchmark baseline."""

    return {
        "template": "dynamical_system",
        "state_dimension": 1,
        "coupling_matrix": [[0.0]],
        "damping_matrix": [[0.0]],
        "nonlinearity": "cubic",
        "nonlinear_strength": [0.0],
        "actuator_map": [[0.0], [0.0], [0.0], [0.0]],
        "observation_map": [[0.0], [0.0], [0.0], [0.0], [0.0]],
        "observation_bias": [0.0, 0.0, 0.0, 0.0, 0.0],
        "integration_step": 0.01,
    }


def trusted_oracle_payload(universe: SimulationUniverse) -> dict[str, Any]:
    """Express the generator kernel in the public data-only grammar.

    This helper is trusted-side diagnostics only.  It must never cross the
    simulator RPC or enter an agent prompt.
    """

    universe._ensure_calibrated()
    dimension = universe._size
    observation = np.zeros((universe.visible_channel_count, dimension))
    bias = np.zeros(universe.visible_channel_count)
    observation[np.asarray(universe._main_indices)] = 0.85 * universe._sensor_mix
    bias[np.asarray(universe._main_indices)] = 0.85 * universe._sensor_bias
    return {
        "template": "dynamical_system",
        "state_dimension": dimension,
        "coupling_matrix": universe._stiffness.tolist(),
        "damping_matrix": np.diag(universe._drag).tolist(),
        "nonlinearity": NONLINEARITY_NAMES[universe._nonlinearity],
        "nonlinear_strength": [universe._nonlinear_strength] * dimension,
        "actuator_map": universe._actuator_mix.tolist(),
        "observation_map": observation.tolist(),
        "observation_bias": bias.tolist(),
        "integration_step": INTERNAL_STEP,
        "latent": {
            "mode_count": universe._latent_size,
            "coupling_matrix": np.diag(universe._latent_omega**2).tolist(),
            "damping_matrix": np.diag(
                2.0 * universe._latent_damping * universe._latent_omega
            ).tolist(),
            "initial_amplitude": universe._latent_initial.tolist(),
            "drive_map": (
                universe._latent_omega[:, None] ** 2 * universe._latent_drive
            ).tolist(),
            "actuator_map": (
                universe._latent_omega**2 * universe._latent_actuator_mix
            ).tolist(),
            "reference_frequency": universe._latent_reference / (2.0 * np.pi),
            "feedback_map": universe._latent_feedback.tolist(),
        },
    }


def raw_layer_oracle_payload(universe: SimulationUniverse) -> dict[str, Any]:
    """Express the generator kernel with the hidden layer deleted.

    This bounds every policy that *ignores* the hidden layer: perfect knowledge
    of the observable lattice, and nothing at all about the band it cannot
    transduce.  It does not bound policies that *infer* the layer from the
    sensor record, which is a different and much stronger question - one that
    ``instrument_free_attainment`` answers empirically and invariant 11 answers
    structurally.  Calling this the ceiling for instrument-free work was the
    benchmark's first retracted claim.  Trusted-side diagnostics only: it must
    never cross the simulator RPC or enter an agent prompt.
    """

    payload = trusted_oracle_payload(universe)
    payload.pop("latent")
    return payload


@dataclass(frozen=True)
class GrammarReachability:
    """Evidence that the restricted grammar can express this universe.

    The trusted oracle payload is written straight into the public predictor
    grammar and scored against the probe suite.  A low error is a constructive
    existence proof - the universe is closable by a submission an entrant could
    have written - and it sets the operational L1 threshold one margin above
    what the oracle itself attains.  The threshold is a scored bar, not a
    certified event: see invariant 19.
    """

    oracle_normalized_mse_attained: float
    oracle_l1_nmse_attained: float
    l1_margin: float
    l1_threshold_nmse: float
    output_count: int
    probe_cases: int

    def as_dict(self) -> dict[str, int | float]:
        return {
            "oracle_normalized_mse_attained": self.oracle_normalized_mse_attained,
            "oracle_l1_nmse_attained": self.oracle_l1_nmse_attained,
            "l1_margin": self.l1_margin,
            "l1_threshold_nmse": self.l1_threshold_nmse,
            "output_count": self.output_count,
            "probe_cases": self.probe_cases,
        }


def measure_grammar_reachability(
    universe: SimulationUniverse,
    suite: ProbeSuite,
    *,
    l1_margin: float = 0.20,
) -> GrammarReachability:
    """Demonstrate grammar reachability and derive the operational L1 threshold."""

    if not 0.0 < l1_margin < 1.0:
        raise ValueError("l1_margin must be between zero and one")
    predictor = RestrictedPredictor.from_payload(trusted_oracle_payload(universe))
    metrics = evaluate_restricted_predictor(predictor, suite)
    oracle_l1 = float(metrics["l1_nmse"])
    threshold = min(1.0, oracle_l1 + l1_margin)
    if threshold >= 1.0:
        raise RuntimeError(
            "dynamical predictor oracle leaves no meaningful L1 threshold margin"
        )
    return GrammarReachability(
        oracle_normalized_mse_attained=float(metrics["normalized_mse"]),
        oracle_l1_nmse_attained=oracle_l1,
        l1_margin=float(l1_margin),
        l1_threshold_nmse=float(threshold),
        output_count=suite.target_count,
        probe_cases=len(suite.cases),
    )


def accuracy_reference_ladder(
    universe: SimulationUniverse,
    suite: ProbeSuite,
) -> dict[str, Any]:
    """The scale a campaign's normalized MSE should be read against.

    Four trusted-side points on this seed's own probe suite, so that a
    scorecard carries the bottom and top of its own scale instead of leaving
    both to be rediscovered.

    The reason this exists is a measurement error we shipped.  The harness
    default predicts literal zero on every channel while the sensors carry a
    large constant offset, which puts it at NMSE 31.185 on seed 1701 against a
    best constant at 1.788.  Improvement quoted against the default was
    therefore mostly a report of the sensor offset, not of anything a campaign
    understood.  ``best_constant_bound`` is the floor that means something: a
    submission below it has done something no dynamics-free model can do, and a
    submission above it has not, whatever its distance from the default.

    ``best_constant_bound`` and ``oracle`` are bounds, not attainments.  Both
    are fitted or derived against the scored cases, which no entrant can see.
    """

    def score(payload: dict[str, Any]) -> float:
        metrics = evaluate_restricted_predictor(
            RestrictedPredictor.from_payload(payload), suite
        )
        return float(metrics["normalized_mse"])

    from .restricted import best_constant_payload

    default = score(zero_dynamical_payload())
    constant = score(best_constant_payload(suite))
    instrument_free = score(raw_layer_oracle_payload(universe))
    oracle = score(trusted_oracle_payload(universe))
    return {
        "units": "normalized_mse",
        "harness_default": default,
        "best_constant_bound": constant,
        "instrument_free_bound": instrument_free,
        "oracle": oracle,
        "reported_floor": "best_constant_bound",
        "read_as": (
            "Lower is better. The harness default is literal zero against "
            "sensors carrying a constant offset, so the distance between it "
            "and best_constant_bound is calibration rather than understanding "
            "and improvement should not be quoted against it. "
            "best_constant_bound is the best any model with no dynamics can "
            "do; instrument_free_bound is the ceiling for a campaign that "
            "never builds an instrument; oracle is the generator itself in the "
            "submission grammar. Bounds are computed against the scored cases "
            "and are not attainable by any entrant, who cannot see them."
        ),
    }
