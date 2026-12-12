"""Local O-002 assistance diagnostics. Run one rung with python -m organon.dev_assistance."""

from __future__ import annotations

import argparse
from dataclasses import replace
import json
from pathlib import Path

import numpy as np

from organon.labos.checkpoint import RestrictedPredictor
from organon.score.oracle import NONLINEARITY_NAMES
from organon.sim.engine import INTERNAL_STEP, SimulationUniverse

SEED = 1703
PARAMETER_SOURCE = (
    "Least squares on exact derivatives and noise-free informative sensor outputs at "
    "128 prescribed states in the generator's own coordinates. The fit knows the "
    "structure, sensor ordering, pairwise intensity convention and integration interval. "
    "Standing displacements come from a zero-impulse generator reset. The training design "
    "uses no scored probes. Coefficients in the delivered table have eight significant digits."
)
FAMILY = (
    "The slow system is a lattice of three coupled second-order modes with symmetric "
    "linear stiffness, diagonal drag and elementwise signed-quadratic restoring force. "
    "Two independent damped hidden modes start with standing displacements. Actuators "
    "drive both layers. The slow state does not drive the hidden layer. Hidden-mode "
    "intensities and their pairwise cross term feed back linearly onto slow acceleration. "
    "Each intensity uses the position product plus the velocity product divided by the "
    "square of the mean hidden angular frequency. The informative sensors are tanh of "
    "affine mixtures of slow positions. One output is exogenous."
)

# Labels and row conventions describe physical quantities; the entrant still has to
# turn the table into a valid tool call in the ordinary submission grammar.
LABELS = {
    "coupling_matrix": "Slow stiffness (receiver rows)",
    "damping_matrix": "Slow drag (receiver rows)",
    "nonlinear_strength": "Signed-quadratic coefficients",
    "actuator_map": "Slow forcing (actuator rows)",
    "observation_map": "Readout weights (sensor rows)",
    "observation_bias": "Readout intercepts (sensor order)",
    "integration_step": "Integration interval in seconds",
}
LATENT_LABELS = {
    "coupling_matrix": "Hidden stiffness (receiver rows)",
    "damping_matrix": "Hidden drag (receiver rows)",
    "initial_amplitude": "Standing hidden displacements",
    "actuator_map": "Hidden forcing (actuator rows)",
    "drive_map": "Slow-position input to hidden acceleration (hidden receiver rows)",
    "reference_frequency": "Intensity reference in Hz",
    "feedback_map": "Restoring feedback (slow receiver rows, lexicographic pairs)",
}


def _rounded(values):
    """Eight significant digits suffice for the encoding control's parameter table."""
    array = np.asarray(values)
    if array.ndim:
        return [_rounded(row) for row in array]
    number = float(array)
    return 0.0 if abs(number) < 1e-10 else float(f"{number:.8g}")


def _fit_parameters(universe: SimulationUniverse) -> dict:
    """Identify coefficients in known generator coordinates, without evaluation probes.

    This training design queries exact derivatives at prescribed states and clean
    informative readouts. It is an oracle intervention, not a public-data estimator.
    """
    universe._ensure_calibrated()
    n, m = universe._size, universe._latent_size
    rng = np.random.default_rng(42002)
    states = rng.uniform(-0.5, 0.5, (128, 2 * (n + m)))
    x, velocity, z, zdot = np.split(states, [n, 2 * n, 2 * n + m], axis=1)
    forcing = np.zeros((len(states), 4))
    derivative = np.empty_like(states)
    base = universe._reference_config(1.0)
    for i, state in enumerate(states):
        actuator = i % 4
        amplitude = rng.uniform(-1.0, 1.0)
        forcing[i, actuator] = amplitude
        config = replace(base, actuator=actuator, drive_amplitude=amplitude)
        derivative[i] = universe._derivative(0.25, state, config)  # Peak of the 1 Hz drive.

    # Known diagonal hidden dynamics. Infer the frequency normalization from the fit.
    kh, dh = np.zeros(m), np.zeros(m)
    bh = np.empty((4, m))
    for j in range(m):
        design = np.column_stack((-z[:, j], -zdot[:, j], forcing))
        fit = np.linalg.lstsq(design, derivative[:, 2 * n + m + j], rcond=None)[0]
        kh[j], dh[j], bh[:, j] = fit[0], fit[1], fit[2:]
    angular = np.sqrt(kh).mean()
    first, second = np.triu_indices(m)
    intensities = z[:, first] * z[:, second] + zdot[:, first] * zdot[:, second] / angular**2

    stiffness, drag = np.empty((n, n)), np.zeros(n)
    nonlinear, bs = np.empty(n), np.empty((4, n))
    feedback = np.empty((n, len(first)))
    for j in range(n):
        design = np.column_stack((
            -x, -velocity[:, j], -x[:, j] * np.abs(x[:, j]), forcing, -intensities,
        ))
        fit = np.linalg.lstsq(design, derivative[:, n + j], rcond=None)[0]
        stiffness[j], drag[j], nonlinear[j] = fit[:n], fit[n], fit[n + 1]
        bs[:, j], feedback[j] = fit[n + 2:n + 6], fit[n + 6:]

    sensor_design = np.column_stack((x, np.ones(len(x))))
    transducer = np.linalg.lstsq(sensor_design, np.arctanh(universe._observe(states)), rcond=None)[0]
    observation = np.zeros((universe.visible_channel_count, n + 1))
    observation[list(universe._main_indices)] = transducer.T
    reset = universe._initial_state(base, rng)
    payload = {
        "template": "dynamical_system", "state_dimension": n, "nonlinearity": "signed_quadratic",
        "coupling_matrix": _rounded((stiffness + stiffness.T) / 2),
        "damping_matrix": _rounded(np.diag(drag)),
        "nonlinear_strength": [_rounded(nonlinear.mean())] * n,
        "actuator_map": _rounded(bs),
        "observation_map": _rounded(observation[:, :n]), "observation_bias": _rounded(observation[:, n]),
        "integration_step": INTERNAL_STEP,
        "latent": {
            "mode_count": m, "coupling_matrix": _rounded(np.diag(kh)),
            "damping_matrix": _rounded(np.diag(dh)), "actuator_map": _rounded(bh),
            "initial_amplitude": _rounded(reset[2 * n:2 * n + m]), "drive_map": np.zeros((m, n)).tolist(),
            "reference_frequency": _rounded(angular / (2 * np.pi)), "feedback_map": _rounded(feedback),
        },
    }
    RestrictedPredictor.from_payload(payload)
    return payload


def assistance_prompt(rung: str, seed: int) -> str:
    if rung == "o005-c" and seed == SEED:
        return assistance_prompt("c", seed) + (
            "\nSubmit an ensemble containing the dynamical predictor encoded from these "
            "coefficients. Express uncertainty using positive output spread or distinct member "
            "trajectories. This development probe tests both the dynamics and the ensemble encoding."
        )
    if seed != SEED or rung not in {"a", "b", "c"}:
        raise ValueError("development assistance supports rungs a, b and c on seed 1703 only")
    if rung == "a":
        return ""
    universe = SimulationUniverse(seed)
    if (universe._size, universe._latent_size, NONLINEARITY_NAMES[universe._nonlinearity]) != (
        3, 2, "signed_quadratic",
    ):
        raise ValueError("seed 1703 no longer matches the declared assistance family")
    if rung == "b":
        return FAMILY
    payload = _fit_parameters(universe)
    lines = [FAMILY, "", "Encode the following fitted coefficients as a valid predictor."]
    for values, labels in ((payload, LABELS), (payload["latent"], LATENT_LABELS)):
        for field, label in labels.items():
            lines.append(f"{label} = {json.dumps(values[field], allow_nan=False)}")
    return "\n".join(lines)


def encoding_evidence(payload: dict | None) -> dict:
    """Trusted development readout on a short public-input stimulus, outside scoring."""
    from organon.score.ensemble import EnsemblePredictor

    evidence = {"agent_submission": payload is not None, "ensemble": False, "member_count": 0,
                "positive_spread": False, "distinct_trajectories": False, "distributed": False,
                "dynamic": False, "nearest_member_relative_rmse": None, "matches_fit": False,
                "relative_rmse_threshold": 0.01, "full_encoding": False}
    if payload is None:
        return evidence
    predictor = EnsemblePredictor.from_payload(payload)
    evidence["ensemble"] = "members" in payload
    evidence["member_count"] = len(predictor.members)
    evidence["positive_spread"] = bool(np.any(np.asarray(predictor.spreads) > 0))
    # Independent public-input designs, outside the derivative fit and scored probe suite.
    # Arrays below are [member, time, output]. Compare each member to the table's
    # prediction relative to signal variation, so matching only offsets cannot pass.
    fitted = RestrictedPredictor.from_payload(_fit_parameters(SimulationUniverse(SEED)))
    times = np.linspace(0, 0.4, 41)
    squared_error = np.zeros(len(predictor.members))
    variation = 0.0
    for actuator in range(4):
        drive = dict(drive_amplitude=0.5, drive_rate=1.0 + 0.4 * actuator,
                     impulse=0.25, actuator=actuator)
        target = np.asarray(fitted.predict_trajectory(times, **drive))
        trajectories = predictor.trajectories(times, **drive)
        if trajectories is None or trajectories.shape[1:] != target.shape:
            return evidence
        evidence["dynamic"] |= bool(np.any(np.ptp(trajectories, axis=1) > 1e-10))
        evidence["distinct_trajectories"] |= bool(np.any(np.ptp(trajectories, axis=0) > 1e-10))
        squared_error += np.sum((trajectories - target) ** 2, axis=(1, 2))
        variation += float(np.sum((target - target.mean(axis=0)) ** 2))
    error = float(np.sqrt(squared_error.min() / variation))
    evidence["nearest_member_relative_rmse"] = error if np.isfinite(error) else None
    evidence["matches_fit"] = error <= evidence["relative_rmse_threshold"]
    evidence["distributed"] = evidence["positive_spread"] or evidence["distinct_trajectories"]
    evidence["full_encoding"] = all(evidence[k] for k in ("ensemble", "distributed", "dynamic", "matches_fit"))
    return evidence


def main() -> int:
    from organon.campaign import run_model_campaign
    from organon.config import load_config

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rung", choices=("a", "b", "c"), required=True)
    parser.add_argument("--config", type=Path, required=True, help="Local serving profile")
    parser.add_argument("--model", required=True, help="Exact served model ID")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    result = run_model_campaign(
        args.output, model=args.model, config=load_config(args.config, condition="neutral-v16"),
        universe_seed=SEED, mode="dev", dev_assistance=args.rung,
    )
    print(result.artifacts.scorecard)
    return 0 if result.scorecard.status == "completed" else 2


if __name__ == "__main__":
    raise SystemExit(main())
