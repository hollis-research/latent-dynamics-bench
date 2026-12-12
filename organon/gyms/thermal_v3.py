"""Standalone public candidate for Thermal with an unmeasured active RC order."""

from __future__ import annotations

from copy import deepcopy
from dataclasses import asdict, dataclass
from typing import Any

import numpy as np

from . import thermal_v2 as v2


DOMAIN = v2.DOMAIN
VERSION = "thermal-o008-v3-public"
PROMOTED = False
PROTOTYPE_STATUS = "quarantined_unpromoted"
SENSORS = v2.SENSORS
CAPACITY = (0.12, 3.0)
CONDUCTANCE = (0.06, 3.0)
validate_experiment = v2.validate_experiment
validate_instrument = v2.validate_instrument
initial_observation = v2.initial_observation
sealed_probes = v2.sealed_probes


@dataclass(frozen=True)
class ThermalWorld(v2.ThermalWorld):
    internal_masses: tuple[tuple[float, float], ...]


def generate_world(seed: int) -> ThermalWorld:
    previous = v2.generate_world(seed)
    rng = v2.base._rng(seed, 43901)
    fast = (float(rng.uniform(.40, .60)), float(rng.uniform(1.15, 1.55)))
    slow = (float(rng.uniform(1.25, 1.85)), float(rng.uniform(.40, .58)))
    masses = (fast, slow) if seed % 2 else (fast if rng.random() < .5 else slow,)
    return ThermalWorld(**asdict(previous), internal_masses=masses)


def validate_predictor(payload: Any) -> dict:
    payload = v2.base._mapping(payload, {"members", "weights"}, "predictor")
    members = payload.get("members")
    if not isinstance(members, list):
        raise ValueError("members must be an array")
    masses, paired = [], []
    for member in members:
        raw = v2.base._mapping(member, {"nodes", "edges", "gain", "transitions", "internal_masses"}, "member")
        internals = raw.get("internal_masses")
        if not isinstance(internals, list) or not 1 <= len(internals) <= 2:
            raise ValueError("each member must declare one or two internal masses")
        normalized = []
        for internal in internals:
            mass = v2.base._mapping(internal, {"capacity", "conductance"}, "internal mass")
            normalized.append({
                "capacity": v2.base._number(mass.get("capacity"), *CAPACITY, "internal capacity"),
                "conductance": v2.base._number(mass.get("conductance"), *CONDUCTANCE, "internal conductance"),
            })
        masses.append(sorted(normalized, key=lambda mass: (mass["capacity"] / mass["conductance"], mass["capacity"])))
        paired.append({key: value for key, value in raw.items() if key != "internal_masses"})
    validated = v2.validate_predictor({**payload, "members": paired})
    for member, internal in zip(validated["members"], masses, strict=True):
        if any("isolated" in (edge["a"], edge["b"]) for edge in member["edges"]):
            raise ValueError("the isolated thermometer cannot be coupled to any state")
        member["internal_masses"] = internal
    return validated


def catalog() -> dict:
    result = v2.catalog()
    result["version"] = VERSION
    member = result["predictor_schema"]["properties"]["members"]["items"]
    member["required"] = [*member["required"], "internal_masses"]
    fields = member["properties"]
    for endpoint in ("a", "b"):
        fields["edges"]["items"]["properties"][endpoint]["enum"] = ["specimen", "reference"]
    fields["internal_masses"] = {
        "type": "array", "minItems": 1, "maxItems": 2,
        "items": {"type": "object", "additionalProperties": False, "required": ["capacity", "conductance"],
                  "properties": {"capacity": {"type": "number", "minimum": CAPACITY[0], "maximum": CAPACITY[1]},
                                 "conductance": {"type": "number", "minimum": CONDUCTANCE[0], "maximum": CONDUCTANCE[1]}}},
    }
    result["rule_card"] = result["rule_card"].removesuffix(" The laboratory integrates all network members.") + (
        " Each member also declares one or two internal masses, each with capacity in [0.12, 3] and specimen "
        "conductance in [0.06, 3]. Each mass has no direct heater, bath loss, or measured temperature. The largest "
        "local transition activation multiplies each internal conductance, or it is zero if no transition is active. "
        "The isolated thermometer has no permitted edge. The laboratory integrates all network members."
    )
    return result


def default_predictor() -> dict:
    candidate = v2.default_predictor()
    candidate["members"][0]["internal_masses"] = [{"capacity": 1., "conductance": .5}]
    return candidate


def oracle_predictor(world: ThermalWorld) -> dict:
    candidate = v2.oracle_predictor(world)
    candidate["members"][0]["internal_masses"] = [
        {"capacity": capacity, "conductance": conductance} for capacity, conductance in world.internal_masses
    ]
    return candidate


def cell_response(power, bath, surface, masses, *, bond=0., gain=1.):
    """Integrate each constant-power segment exactly and read the surface difference."""
    specimen_capacity, specimen_loss, reference_capacity, reference_loss = surface
    capacity = np.array([specimen_capacity, reference_capacity, *(mass[0] for mass in masses)])
    conductance = np.diag(bath * np.array([specimen_loss, reference_loss, *[0.] * len(masses)]))
    for index, link in enumerate((bond, *(mass[1] for mass in masses)), start=1):
        conductance[0, 0] += link
        conductance[index, index] += link
        conductance[0, index] = conductance[index, 0] = -link
    scale = capacity**-.5
    rates, modes = np.linalg.eigh(conductance * np.outer(scale, scale))
    rates = np.maximum(rates, 0.)
    dt = v2.base.DT
    decay = np.exp(-dt * rates)
    integral = np.divide(-np.expm1(-dt * rates), rates, out=np.full_like(rates, dt), where=rates > 0.)
    source = (modes[:2].T @ scale[:2]) * integral
    sensor = gain * (modes[0] * scale[0] - modes[1] * scale[1])
    modal = np.zeros_like(rates)
    output = []
    for watts in power:
        modal = decay * modal + source * watts
        output.append(sensor @ modal)
    return np.asarray(output)


def _member(member: dict, config: dict, *, resolved=False) -> np.ndarray:
    if config["protocol"] in ("coarse", "locator"):
        return v2._predict_member(member, config)
    biases, power, bath = v2._thermal_config(config)
    transitions = member["transitions"]
    capacity, loss = v2._effect(biases, transitions)
    activation = np.zeros_like(biases, dtype=float)
    for entry in transitions:
        activation = np.maximum(activation, v2.base.activation(biases, entry["center_k"], entry["width_k"]))
    specimen, reference = member["nodes"][:2]
    traces = [cell_response(power, bath,
                            (specimen["capacity"] * c, specimen["loss"] * g, reference["capacity"], reference["loss"]),
                            [(mass["capacity"], active * mass["conductance"]) for mass in member["internal_masses"]],
                            bond=sum(edge["conductance"] for edge in member["edges"]), gain=member["gain"])
              for c, g, active in zip(capacity, loss, activation, strict=True)]
    traces = np.stack(traces)
    if config["protocol"] == "sweep" and not resolved:
        traces = traces.sum(axis=0)
    return v2._pack(traces)


def predict(predictor: dict, config: dict) -> np.ndarray:
    checked = v2._checked_config(config)
    return np.stack([_member(member, checked) for member in validate_predictor(predictor)["members"]])


def run_experiment(world: ThermalWorld, config: dict, episode: int, *, instrument=None, noisy=True) -> dict:
    prior = v2.run_experiment(world, config, episode, instrument=instrument, noisy=noisy)
    checked = v2._checked_config(config)
    if checked["protocol"] in ("coarse", "locator"):
        return prior
    noiseless = v2.run_experiment(world, config, episode, instrument=instrument, noisy=False)
    member = validate_predictor(oracle_predictor(world))["members"][0]
    means = _member(member, checked, resolved=instrument is not None)
    rows = np.asarray(prior["rows"])
    rows[:, 1] = means[:, 0] + (rows[:, 1] - np.asarray(noiseless["rows"])[:, 1])
    return {"columns": prior["columns"], "rows": rows.tolist()}


def structure(world: ThermalWorld, predictor: dict) -> dict:
    checked = validate_predictor(predictor)
    selected = checked["members"][int(np.argmax(checked["weights"]))]
    count = len(selected["internal_masses"])
    paired = deepcopy(checked)
    for member in paired["members"]:
        del member["internal_masses"]
    true_count = len(world.internal_masses)
    return {**v2.structure(world, paired), "latent_node_count": count,
            "latent_node_count_true": true_count, "latent_node_count_correct": count == true_count}
