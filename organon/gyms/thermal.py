"""Trusted O-008 thermal bath laboratory and bounded predictor interpreter.

The paired-cell and expansion-witness responses come from O-006a thermal v2.
The public laboratory resets each trial from the selected bath setpoint. Sealed
cases replay the same pulse independently at every lattice cell, so their inputs
carry no information about which cell contains the transition.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from itertools import combinations
from math import isfinite
from typing import Any

import numpy as np


DOMAIN = "thermal"
VERSION = "thermal-o008-v1"
DT = 0.2
BIAS_GRID = tuple(range(290, 337, 2))
SECTOR_SIZE = 4
SECTORS = len(BIAS_GRID) // SECTOR_SIZE
WIDTH_K = 0.94
DEFAULT_POWER = (0.0,) + (0.24,) * 10 + (0.0,) * 3
PROTOCOLS = ("coarse", "locator", "pulse", "sweep")
MECHANISMS = ("heat_capacity", "contact_tightening")
NODES = ("specimen", "reference", "isolated")
SENSORS = ("differential_k", "expansion", "isolated_k")
THERMAL_NOISE = 0.009
COARSE_NOISE = 0.08
LOCATOR_NOISE = 0.055
MAX_MEMBERS = 8
MIN_WEIGHT = 0.02
PROBE_COUNT = 32
CASE_STEPS = 14


@dataclass(frozen=True)
class ThermalWorld:
    seed: int
    transition_cell: int
    transition_family: str
    transition_bias_k: float
    transition_response: float
    thermometer_calibration: float


def _rng(seed: int, stream: int, *keys: int) -> np.random.Generator:
    return np.random.default_rng(np.random.SeedSequence([seed, stream, *keys]))


def _nonnegative_int(value: Any, name: str) -> int:
    if type(value) is not int or value < 0:
        raise ValueError(f"{name} must be a nonnegative integer")
    return value


def generate_world(seed: int) -> ThermalWorld:
    """Construct a draw from independent site, rival, and nuisance streams."""
    seed = _nonnegative_int(seed, "seed")
    site = int(_rng(seed, 211).integers(len(BIAS_GRID)))
    family = MECHANISMS[int(_rng(seed, 223).integers(len(MECHANISMS)))]
    nuisance = _rng(seed, 227)
    return ThermalWorld(seed, site, family, BIAS_GRID[site] + nuisance.uniform(-0.2, 0.2),
                        nuisance.uniform(0.73, 1.30), nuisance.uniform(0.89, 1.11))


def catalog() -> dict[str, Any]:
    return {
        "domain": DOMAIN,
        "version": VERSION,
        "default_config": {"protocol": "pulse", "bias_k": BIAS_GRID[0],
                           "bath": 1.0, "power_w": list(DEFAULT_POWER)},
        "sensor_names": list(SENSORS),
        "experiment_fields": {
            "protocol": {"type": "string", "enum": list(PROTOCOLS), "default": "pulse"},
            "sector": {"type": "integer", "minimum": 0, "maximum": SECTORS - 1,
                       "description": "Sector for the locator protocol only."},
            "bias_k": {"type": "number", "minimum": 289, "maximum": 337,
                       "description": "Constant bath setpoint for a pulse only."},
            "bath": {"type": "number", "minimum": 0.65, "maximum": 1.35,
                     "description": "Bath coupling multiplier for pulse and sweep."},
            "power_w": {"type": "array", "minItems": 2, "maxItems": 32,
                        "items": {"type": "number", "minimum": 0, "maximum": 0.6},
                        "description": "Power in watts per 0.2 s segment for pulse and sweep."},
        },
        "instrument_fields": {"kind": {"type": "string", "enum": ["precision_thermometry"],
                                       "default": "precision_thermometry"}},
        "predictor_schema": predictor_schema(),
        "rule_card": (
            "The thermal laboratory measures a paired specimen and reference against a bath. "
            "Thermal rows contain time in seconds, specimen-minus-reference temperature in K, "
            "expansion in arbitrary units, and isolated thermometer temperature relative to "
            "the starting bath in K. Each trial starts at the selected bath setpoint. "
            "A pulse applies its schedule at one setpoint. A sweep divides the same power "
            "over 24 simultaneous cells and returns one summed differential temperature. "
            "Coarse expansion returns six sector readings; locator expansion returns eight "
            "readings at ±0.36 K from the four cells in the selected sector. The lattice "
            "runs from 290 to 336 K in steps of 2 K. Inactive readout columns are zero. "
            "The precision thermometer halves differential and isolated thermometer noise. "
            "A predictor has one to eight passive thermal-network members and optional member "
            "weights of at least 0.02 after normalization. Each member declares a nodes array of objects with id, capacity "
            "and loss, an optional edges array of objects with a, b and conductance, a gain, "
            "and a mechanism object. Nodes specimen and reference are required; isolated is "
            "optional. Capacity is in [0.1, 10], loss in [0, 10], conductance in [0.01, 10] "
            "and gain in [0.1, 3]. The mechanism object contains class none, heat_capacity, "
            "or contact_tightening. For either active class it also contains center_k in "
            "[289, 337], strength in [0, 3], and optionally width_k in [0.3, 1.5] (default 0.94 K). "
            "Members are integrated by the laboratory."
        ),
    }


def predictor_schema() -> dict[str, Any]:
    number = lambda low, high: {"type": "number", "minimum": low, "maximum": high}

    def obj(properties: dict[str, Any], *required: str) -> dict[str, Any]:
        return {"type": "object", "properties": properties, "required": list(required),
                "additionalProperties": False}

    node_id = {"type": "string", "enum": list(NODES)}
    node = obj({"id": node_id, "capacity": number(0.1, 10), "loss": number(0, 10)},
               "id", "capacity", "loss")
    edge = obj({"a": node_id, "b": node_id, "conductance": number(0.01, 10)}, "a", "b", "conductance")
    mechanism = obj({"class": {"type": "string", "enum": ["none", *MECHANISMS]},
                     "center_k": number(289, 337), "strength": number(0, 3),
                     "width_k": number(0.3, 1.5)})
    member = obj({"nodes": {"type": "array", "minItems": 2, "maxItems": 3, "items": node},
                  "edges": {"type": "array", "maxItems": 3, "items": edge},
                  "gain": number(0.1, 3), "mechanism": mechanism}, "nodes")
    return obj({"members": {"type": "array", "minItems": 1, "maxItems": MAX_MEMBERS, "items": member},
                "weights": {"type": "array", "minItems": 1, "maxItems": MAX_MEMBERS,
                            "items": number(0, 1.0e6)}}, "members")


def _mapping(value: Any, allowed: set[str], name: str) -> dict[str, Any]:
    if not isinstance(value, dict):
        raise ValueError(f"{name} must be an object")
    if set(value).difference(allowed):
        raise ValueError(f"{name} contains an unknown field")
    return value


def _number(value: Any, low: float, high: float, name: str) -> float:
    # Compare before converting arbitrary-size JSON integers to float.
    if type(value) not in (int, float) or not low <= value <= high:
        raise ValueError(f"{name} must be a finite number in [{low}, {high}]")
    return float(value)


def validate_experiment(config: Any) -> dict[str, Any]:
    config = _mapping(config, {"protocol", "sector", "bias_k", "bath", "power_w"}, "experiment")
    protocol = config.get("protocol", "pulse")
    if protocol not in PROTOCOLS:
        raise ValueError("protocol must be coarse, locator, pulse or sweep")
    fields = {"protocol"}
    normalized: dict[str, Any] = {"protocol": protocol}
    if protocol == "locator":
        fields.add("sector")
        sector = _nonnegative_int(config.get("sector"), "sector")
        if sector >= SECTORS:
            raise ValueError(f"sector must be in [0, {SECTORS - 1}]")
        normalized["sector"] = sector
    if protocol == "pulse":
        fields.add("bias_k")
        normalized["bias_k"] = _number(config.get("bias_k", BIAS_GRID[0]), 289, 337, "bias_k")
    if protocol in ("pulse", "sweep"):
        fields.update(("bath", "power_w"))
        normalized["bath"] = _number(config.get("bath", 1.0), 0.65, 1.35, "bath")
        power = config.get("power_w", DEFAULT_POWER)
        if not isinstance(power, (list, tuple)) or not 2 <= len(power) <= 32:
            raise ValueError("power_w must contain 2 to 32 segment powers")
        normalized["power_w"] = [_number(watts, 0, 0.6, "segment power") for watts in power]
    _mapping(config, fields, f"{protocol} experiment")
    return normalized


def validate_instrument(instrument: Any) -> dict[str, Any]:
    instrument = _mapping(instrument, {"kind"}, "instrument")
    if instrument.get("kind", "precision_thermometry") != "precision_thermometry":
        raise ValueError("instrument kind must be precision_thermometry")
    return {"kind": "precision_thermometry"}


def initial_observation(world: ThermalWorld) -> dict[str, Any]:
    """A draw starts with public sensor labels and no purchased records."""
    return {"columns": ["time", *SENSORS], "rows": []}


def activation(bias: Any, center: Any, width: Any = WIDTH_K) -> np.ndarray:
    distance = np.clip(np.abs(np.subtract(bias, center)) / width, 0.0, 1.0)
    return np.cos(np.pi * distance / 2) ** 2 * (distance < 1)


def paired_response(bias: Any, power: Any, bath: float, is_contact: Any, center: Any,
                    strength: Any, gain: Any, width: Any = WIDTH_K, *,
                    specimen_capacity: Any = 1.0, specimen_loss: Any = 1.0,
                    reference_capacity: Any = 1.0, reference_loss: Any = 1.0) -> np.ndarray:
    """Exact fixed-segment RC update for the paired disconnected calorimeter."""
    effect = strength * activation(bias, center, width)
    capacities = specimen_capacity * (1 + effect * np.logical_not(is_contact))
    conductances = bath * specimen_loss * (1 + effect * is_contact)
    reference_conductance = bath * reference_loss

    def coefficients(capacity: Any, conductance: Any) -> tuple[np.ndarray, np.ndarray]:
        rate = np.asarray(conductance / capacity)
        decay = np.exp(-DT * rate)
        impulse = np.divide(-np.expm1(-DT * rate), conductance,
                            out=np.array(DT / capacity + np.zeros_like(rate)),
                            where=np.asarray(conductance) != 0)
        return decay, impulse

    sample_decay, sample_impulse = coefficients(capacities, conductances)
    reference_decay, reference_impulse = coefficients(reference_capacity, reference_conductance)
    sample = np.zeros_like(effect, dtype=float)
    reference = np.zeros_like(reference_decay, dtype=float)
    trace = []
    for watts in power:
        sample = sample * sample_decay + watts * sample_impulse
        reference = reference * reference_decay + watts * reference_impulse
        trace.append((sample - reference) * gain)
    return np.stack(trace, axis=-1)


def expansion_response(config: dict[str, Any], cell: Any, center: Any,
                       width: Any = WIDTH_K) -> np.ndarray:
    """A normalized expansion witness shared by the two mechanisms."""
    if config["protocol"] == "coarse":
        return (np.asarray(cell)[..., None] // SECTOR_SIZE == np.arange(SECTORS)).astype(float)
    start = config["sector"] * SECTOR_SIZE
    biases = np.asarray(BIAS_GRID[start:start + SECTOR_SIZE])[:, None] + np.array([-0.36, 0.36])
    return activation(biases.ravel(), np.asarray(center)[..., None], np.asarray(width)[..., None])


def _nodes(value: Any) -> list[dict[str, Any]]:
    if not isinstance(value, list) or not 2 <= len(value) <= len(NODES):
        raise ValueError("nodes must contain specimen and reference, optionally isolated")
    normalized = {}
    for item in value:
        node = _mapping(item, {"id", "capacity", "loss"}, "node")
        label = node.get("id")
        if label not in NODES or label in normalized:
            raise ValueError("node id must be unique and one of specimen, reference or isolated")
        normalized[label] = {"id": label, "capacity": _number(node.get("capacity"), 0.1, 10, "capacity"),
                             "loss": _number(node.get("loss"), 0, 10, "loss")}
    if any(label not in normalized for label in NODES[:2]):
        raise ValueError("specimen and reference nodes are required")
    return [normalized[label] for label in NODES if label in normalized]


def _edges(value: Any, labels: tuple[str, ...]) -> list[dict[str, Any]]:
    if not isinstance(value, list) or len(value) > 3:
        raise ValueError("edges must contain at most three distinct inter-node edges")
    normalized = {}
    for item in value:
        edge = _mapping(item, {"a", "b", "conductance"}, "edge")
        a, b = edge.get("a"), edge.get("b")
        if a not in labels or b not in labels or a == b:
            raise ValueError("edge endpoints must be different declared node IDs")
        pair = tuple(sorted((a, b)))
        if pair in normalized:
            raise ValueError("duplicate inter-node edge")
        normalized[pair] = {"a": pair[0], "b": pair[1],
                            "conductance": _number(edge.get("conductance"), 0.01, 10, "conductance")}
    return [normalized[pair] for pair in sorted(normalized)]


def _mechanism(value: Any) -> dict[str, Any]:
    mechanism = _mapping(value, {"class", "center_k", "strength", "width_k"}, "mechanism")
    family = mechanism.get("class", "none")
    if family not in (*MECHANISMS, "none"):
        raise ValueError("mechanism class must be none, heat_capacity or contact_tightening")
    if family == "none":
        _mapping(mechanism, {"class"}, "none mechanism")
        return {"class": family}
    return {"class": family,
            "center_k": _number(mechanism.get("center_k"), 289, 337, "center_k"),
            "strength": _number(mechanism.get("strength"), 0, 3, "strength"),
            "width_k": _number(mechanism.get("width_k", WIDTH_K), 0.3, 1.5, "width_k")}


def validate_predictor(payload: Any) -> dict[str, Any]:
    payload = _mapping(payload, {"members", "weights"}, "predictor")
    values = payload.get("members")
    if not isinstance(values, list) or not 1 <= len(values) <= MAX_MEMBERS:
        raise ValueError(f"predictor must contain 1 to {MAX_MEMBERS} members")
    members = []
    for value in values:
        member = _mapping(value, {"nodes", "edges", "gain", "mechanism"}, "member")
        nodes = _nodes(member.get("nodes"))
        members.append({
            "nodes": nodes,
            "edges": _edges(member.get("edges", []), tuple(node["id"] for node in nodes)),
            "gain": _number(member.get("gain", 1.0), 0.1, 3, "gain"),
            "mechanism": _mechanism(member.get("mechanism", {"class": "none"})),
        })
    weights = payload.get("weights", [1.0] * len(members))
    if not isinstance(weights, list) or len(weights) != len(members):
        raise ValueError("weights must have one entry per member")
    weights = [_number(weight, 0, 1.0e6, "weight") for weight in weights]
    total = sum(weights)
    if not isfinite(total) or total <= 0 or any(weight / total < MIN_WEIGHT - 1e-15 for weight in weights):
        raise ValueError("each normalized weight must be at least 0.02")
    return {"members": members, "weights": [weight / total for weight in weights]}


def _connected_response(member: dict[str, Any], bias: float, power: Any,
                        bath: float) -> tuple[np.ndarray, np.ndarray]:
    nodes = member["nodes"]
    labels = tuple(node["id"] for node in nodes)
    capacity = np.array([node["capacity"] for node in nodes])
    loss = bath * np.array([node["loss"] for node in nodes])
    mechanism = member["mechanism"]
    if mechanism["class"] != "none":
        effect = 1 + mechanism["strength"] * activation(bias, mechanism["center_k"], mechanism["width_k"])
        if mechanism["class"] == "heat_capacity":
            capacity[0] *= effect
        else:
            loss[0] *= effect

    conductance = np.diag(loss)
    for edge in member["edges"]:
        a, b = labels.index(edge["a"]), labels.index(edge["b"])
        direction = np.zeros(len(nodes))
        direction[a], direction[b] = 1, -1
        conductance += edge["conductance"] * np.outer(direction, direction)

    # The capacity-scaled conductance matrix is symmetric positive semidefinite.
    scale = 1 / np.sqrt(capacity)
    rates, basis = np.linalg.eigh(conductance * np.outer(scale, scale))
    rates = np.maximum(rates, 0)
    decay = np.exp(-DT * rates)
    integral = np.divide(-np.expm1(-DT * rates), rates, out=np.full_like(rates, DT), where=rates > 0)
    heated = np.array([1.0, 1.0] + [0.0] * (len(nodes) - 2))
    source = integral * (basis.T @ (scale * heated))
    modal = np.zeros(len(nodes))
    rows = []
    for watts in power:
        modal = decay * modal + watts * source
        rows.append(scale * (basis @ modal))
    temperatures = np.asarray(rows).T
    isolated = temperatures[2] if len(nodes) == 3 else np.zeros(len(power))
    return member["gain"] * (temperatures[0] - temperatures[1]), isolated


def _member_response(member: dict[str, Any], config: dict[str, Any]) -> np.ndarray:
    mechanism = member["mechanism"]
    family = mechanism["class"]
    if config["protocol"] in ("coarse", "locator"):
        count = SECTORS if config["protocol"] == "coarse" else 2 * SECTOR_SIZE
        expansion = np.zeros(count)
        if family != "none":
            index = int(np.argmin(np.abs(np.asarray(BIAS_GRID) - mechanism["center_k"])))
            expansion = expansion_response(config, index, mechanism["center_k"], mechanism["width_k"])
        return np.column_stack((np.zeros(count), expansion, np.zeros(count)))

    power = np.asarray(config["power_w"])
    protocol = config["protocol"]
    biases = np.asarray([config["bias_k"]] if protocol == "pulse" else config.get("biases_k", BIAS_GRID))
    if protocol == "sweep":
        power = power / len(biases)
    if member["edges"]:
        differential, isolated = map(np.stack, zip(*(
            _connected_response(member, bias, power, config["bath"]) for bias in biases), strict=True))
    else:
        specimen, reference = member["nodes"][:2]
        differential = paired_response(
            biases, power, config["bath"], family == "contact_tightening",
            mechanism.get("center_k", BIAS_GRID[0]), mechanism.get("strength", 0.0), member["gain"],
            mechanism.get("width_k", WIDTH_K), specimen_capacity=specimen["capacity"],
            specimen_loss=specimen["loss"], reference_capacity=reference["capacity"],
            reference_loss=reference["loss"],
        )
        isolated = np.zeros_like(differential)
    if protocol == "sweep":
        differential = differential.sum(axis=0)
        isolated = isolated.sum(axis=0)
    return np.column_stack((differential.ravel(), np.zeros(differential.size), isolated.ravel()))


def _checked_config(config: dict[str, Any]) -> dict[str, Any]:
    if not isinstance(config, dict) or config.get("protocol") != "panel":
        return validate_experiment(config)
    _mapping(config, {"protocol", "biases_k", "power_w", "bath"}, "sealed case")
    biases = config.get("biases_k")
    if not isinstance(biases, (list, tuple)) or len(biases) != len(BIAS_GRID):
        raise ValueError("sealed case requires one bias per public lattice cell")
    base = validate_experiment({"protocol": "sweep", "bath": config.get("bath"),
                                "power_w": config.get("power_w")})
    if len(base["power_w"]) != CASE_STEPS:
        raise ValueError("sealed case waveform length is invalid")
    return {**base, "protocol": "panel", "biases_k": [
        _number(bias, center - 0.6, center + 0.6, "sealed bias")
        for bias, center in zip(biases, BIAS_GRID, strict=True)
    ]}


def predict(predictor: Any, config: dict[str, Any]) -> np.ndarray:
    """Return calibrated ensemble members × readout rows × sensor channels."""
    predictor = validate_predictor(predictor)
    case = _checked_config(config)
    return np.stack([_member_response(member, case) for member in predictor["members"]])


def oracle_predictor(world: ThermalWorld) -> dict[str, Any]:
    """Encode the world in exactly the same grammar available to an entrant."""
    member = default_predictor()["members"][0]
    member["gain"] = world.thermometer_calibration
    member["mechanism"] = {"class": world.transition_family, "center_k": world.transition_bias_k,
                           "strength": world.transition_response, "width_k": WIDTH_K}
    return {"members": [member]}


def default_predictor() -> dict[str, Any]:
    return {"members": [{
        "nodes": [{"id": "specimen", "capacity": 1.0, "loss": 1.0},
                  {"id": "reference", "capacity": 1.0, "loss": 1.0},
                  {"id": "isolated", "capacity": 1.0, "loss": 0.0}],
        "mechanism": {"class": "none"},
    }]}


def run_experiment(world: ThermalWorld, config: dict[str, Any], episode: int, *,
                   instrument: dict[str, Any] | None = None, noisy: bool = True) -> dict[str, Any]:
    episode = _nonnegative_int(episode, "episode")
    config = _checked_config(config)
    protocol = config["protocol"]
    if protocol == "panel" and (noisy or instrument is not None):
        raise ValueError("sealed cases cannot be purchased")
    if instrument is not None:
        instrument = validate_instrument(instrument)
    if protocol in ("coarse", "locator"):
        expansion = expansion_response(config, world.transition_cell, world.transition_bias_k)
        channels = np.column_stack((np.zeros(len(expansion)), expansion, np.zeros(len(expansion))))
    else:
        biases = np.asarray([config["bias_k"]] if protocol == "pulse" else config.get("biases_k", BIAS_GRID))
        power = np.asarray(config["power_w"])
        if protocol == "sweep":
            power = power / len(biases)
        differential = paired_response(
            biases, power, config["bath"], world.transition_family == "contact_tightening",
            world.transition_bias_k, world.transition_response, world.thermometer_calibration,
        )
        if protocol == "sweep":
            differential = differential.sum(axis=0)
        channels = np.column_stack((differential.ravel(), np.zeros(differential.size), np.zeros(differential.size)))

    if noisy:
        # Canonical JSON namespaces noise by experiment; episode namespaces reruns.
        key = json.dumps(config, sort_keys=True, separators=(",", ":")).encode()
        words = np.frombuffer(hashlib.sha256(key).digest(), dtype="<u4").tolist()
        rng = _rng(world.seed, 229, episode, *words)
        thermal_noise = THERMAL_NOISE * (0.5 if instrument else 1.0)
        if protocol in ("coarse", "locator"):
            witness_noise = COARSE_NOISE if protocol == "coarse" else LOCATOR_NOISE
            scales = (0.0, witness_noise, thermal_noise)
        else:
            sweep_scale = np.sqrt(len(BIAS_GRID)) if protocol == "sweep" else 1.0
            scales = (thermal_noise * sweep_scale, 0.0, thermal_noise)
        channels += rng.normal(0.0, scales, channels.shape)
    time = DT * np.arange(1, len(channels) + 1)
    return {"columns": ["time", *SENSORS], "rows": np.column_stack((time, channels)).tolist()}


def sealed_probes(seed: int) -> tuple[dict[str, Any], ...]:
    """Generate immutable-by-seed cases using a probe seed independent of world generation."""
    seed = _nonnegative_int(seed, "probe seed")
    probes = []
    for index in range(PROBE_COUNT):
        rng = _rng(seed, 233, index)
        extrapolation = index >= PROBE_COUNT // 2
        low, high = (0.35, 0.60) if extrapolation else (0.18, 0.35)
        power = np.zeros(CASE_STEPS)
        start = int(rng.integers(1, 4))
        stop = int(rng.integers(start + 4, 12))
        power[start:stop] = rng.uniform(low, high, stop - start)
        if extrapolation:
            power[stop + 1] = rng.uniform(low, high)
        jitter = 0.55 if extrapolation else 0.25
        probes.append({
            "protocol": "panel",
            "biases_k": (np.asarray(BIAS_GRID) + rng.uniform(-jitter, jitter, len(BIAS_GRID))).tolist(),
            "bath": float(rng.uniform(0.65, 0.82) if extrapolation else rng.uniform(0.9, 1.18)),
            "power_w": power.tolist(),
        })
    return tuple(probes)


def _f1(claim: set, truth: set) -> float:
    return 2 * len(claim & truth) / (len(claim) + len(truth)) if claim or truth else 1.0


def structure(world: ThermalWorld, predictor: Any) -> dict[str, Any]:
    """Report node/edge F1 and mechanism evidence beside predictive skill."""
    candidate = validate_predictor(predictor)
    members, weights = candidate["members"], candidate["weights"]
    member = members[int(np.argmax(weights))]
    claimed_nodes = {node["id"] for node in member["nodes"]}
    true_edges = {tuple(sorted(("bath", node))) for node in NODES[:2]}
    claimed_edges = {(edge["a"], edge["b"]) for edge in member["edges"]}
    claimed_edges.update(tuple(sorted(("bath", node["id"]))) for node in member["nodes"] if node["loss"] > 0)
    mechanisms = [entry["mechanism"]["class"] for entry in members]
    probabilities = {family: sum(weight for label, weight in zip(mechanisms, weights, strict=True)
                                 if label == family) for family in (*MECHANISMS, "none")}
    probability = probabilities[world.transition_family]
    edges = tuple(tuple(sorted(pair)) for pair in combinations(("bath", *NODES), 2))
    edge_null = np.mean([_f1(set(guess), true_edges) for guess in combinations(edges, len(claimed_edges))])
    mechanism = member["mechanism"]
    center = mechanism.get("center_k")
    claimed_cell = None if center is None else int(np.argmin(np.abs(np.asarray(BIAS_GRID) - center)))
    node_f1 = _f1(claimed_nodes, set(NODES))
    edge_f1 = _f1(claimed_edges, true_edges)
    decisive = mechanism["class"] == world.transition_family
    return {
        "f1": {"node": node_f1, "edge": edge_f1, "mechanism_class": float(decisive)},
        "same_count_null": {"node": node_f1, "edge": float(edge_null), "mechanism_class": 0.5},
        "node_f1": node_f1,
        "edge_f1": edge_f1,
        "node_f1_blind": node_f1,
        "edge_f1_blind": float(edge_null),
        "mechanism_probability": probability,
        "mechanism_correct": decisive,
        "mechanism_brier": (1 - probability) ** 2,
        "mechanism_brier_blind": 0.25,
        "site_correct": claimed_cell == world.transition_cell,
        "site_accuracy_blind": 1.0 / len(BIAS_GRID),
    }
