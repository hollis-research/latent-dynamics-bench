"""Thermal v2: several local RC transitions and separately read sweep cells."""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from typing import Any

import numpy as np

from . import thermal as base


DOMAIN = "thermal"
VERSION = "thermal-o008-v3"
SENSORS = base.SENSORS
BIAS_GRID = tuple(range(290, 353, 2))
SECTOR_SIZE = 4
SECTORS = len(BIAS_GRID) // SECTOR_SIZE
TRANSITIONS = 5
THERMOPILE_NOISE = 0.0012
THERMOPILE_DRIFT = 0.0020
THERMAL_NOISE = 0.010
THERMAL_DRIFT = 0.004
DRIFT_RHO = 0.94
COARSE_NOISE = base.COARSE_NOISE
LOCATOR_NOISE = 0.28
PROBE_COUNT = base.PROBE_COUNT
DEFAULT_POWER = base.DEFAULT_POWER
MECHANISMS = base.MECHANISMS


def _ar1_drift(rng: np.random.Generator, shape: tuple[int, ...], sigma: float, rho: float) -> np.ndarray:
    if sigma <= 0.0:
        return np.zeros(shape, dtype=float)
    z = rng.normal(0.0, 1.0, shape)
    out = np.empty(shape, dtype=float)
    out[..., 0] = sigma * z[..., 0]
    innov = sigma * float(np.sqrt(max(1.0 - rho * rho, 0.0)))
    for t in range(1, shape[-1]):
        out[..., t] = rho * out[..., t - 1] + innov * z[..., t]
    return out


@dataclass(frozen=True)
class ThermalWorld:
    seed: int
    transition_cells: tuple[int, ...]
    transition_classes: tuple[str, ...]
    transition_centers: tuple[float, ...]
    transition_strengths: tuple[float, ...]
    differential_calibration: float

    @property
    def difficulty_stratum(self) -> str:
        effect = np.mean(self.transition_strengths)
        return "weak" if effect < 0.97 else "strong" if effect > 1.06 else "middle"


def generate_world(seed: int) -> ThermalWorld:
    seed = base._nonnegative_int(seed, "seed")
    geometry = base._rng(seed, 3211)
    sectors = np.sort(geometry.choice(SECTORS, TRANSITIONS, replace=False))
    cells = sectors * SECTOR_SIZE + geometry.integers(SECTOR_SIZE, size=TRANSITIONS)
    families = base._rng(seed, 3223).integers(len(MECHANISMS), size=TRANSITIONS)
    nuisance = base._rng(seed, 3227)
    return ThermalWorld(
        seed, tuple(map(int, cells)), tuple(MECHANISMS[index] for index in families),
        tuple(map(float, np.asarray(BIAS_GRID)[cells] + nuisance.uniform(-0.2, 0.2, TRANSITIONS))),
        tuple(map(float, nuisance.uniform(0.73, 1.30, TRANSITIONS))), float(nuisance.uniform(0.89, 1.11)),
    )


def validate_experiment(config: Any) -> dict[str, Any]:
    config = base._mapping(config, {"protocol", "sector", "bias_k", "bath", "power_w"}, "experiment")
    protocol = config.get("protocol", "pulse")
    if protocol == "locator":
        base._mapping(config, {"protocol", "sector"}, "locator experiment")
        sector = base._nonnegative_int(config.get("sector"), "sector")
        if sector >= SECTORS:
            raise ValueError(f"sector must be in [0, {SECTORS - 1}]")
        return {"protocol": protocol, "sector": sector}
    if protocol == "pulse":
        base._mapping(config, {"protocol", "bias_k", "bath", "power_w"}, "pulse experiment")
        bias = base._number(config.get("bias_k", BIAS_GRID[0]), 289, 353, "bias_k")
        validated = base.validate_experiment({key: value for key, value in config.items() if key != "bias_k"})
        return {**validated, "bias_k": bias}
    return base.validate_experiment(config)


def validate_instrument(instrument: Any) -> dict[str, Any]:
    instrument = base._mapping(instrument, {"kind"}, "instrument")
    if instrument.get("kind", "resolved_thermopile") != "resolved_thermopile":
        raise ValueError("instrument kind must be resolved_thermopile")
    return {"kind": "resolved_thermopile"}


def _transition(value: Any) -> dict[str, Any]:
    entry = base._mapping(value, {"class", "center_k", "strength", "width_k"}, "transition")
    family = entry.get("class")
    if family not in MECHANISMS:
        raise ValueError("transition class must be heat_capacity or contact_tightening")
    return {"class": family, "center_k": base._number(entry.get("center_k"), 289, 353, "center_k"),
            "strength": base._number(entry.get("strength"), 0, 3, "strength"),
            "width_k": base._number(entry.get("width_k", base.WIDTH_K), 0.3, 1.5, "width_k")}


def validate_predictor(payload: Any) -> dict[str, Any]:
    payload = base._mapping(payload, {"members", "weights"}, "predictor")
    members = payload.get("members")
    if not isinstance(members, list) or not 1 <= len(members) <= base.MAX_MEMBERS:
        raise ValueError(f"predictor must contain 1 to {base.MAX_MEMBERS} members")
    networks, transitions = [], []
    for member in members:
        member = base._mapping(member, {"nodes", "edges", "gain", "transitions"}, "member")
        entries = member.get("transitions", [])
        if not isinstance(entries, list) or len(entries) > TRANSITIONS:
            raise ValueError(f"transitions must be an array of up to {TRANSITIONS} local mechanisms")
        normalized = sorted(map(_transition, entries), key=lambda entry: entry["center_k"])
        if len({entry["center_k"] for entry in normalized}) != len(normalized):
            raise ValueError("local mechanisms must have distinct centers")
        transitions.append(normalized)
        networks.append({key: value for key, value in member.items() if key != "transitions"})
    validated = base.validate_predictor({**payload, "members": networks})
    for network, entries in zip(validated["members"], transitions, strict=True):
        del network["mechanism"]
        network["transitions"] = entries
    return validated


def default_predictor() -> dict[str, Any]:
    candidate = base.default_predictor()
    del candidate["members"][0]["mechanism"]
    candidate["members"][0]["transitions"] = []
    return candidate


def predictor_schema() -> dict[str, Any]:
    schema = base.predictor_schema()
    fields = schema["properties"]["members"]["items"]["properties"]
    transition = fields.pop("mechanism")
    transition["required"] = ["class", "center_k", "strength"]
    transition["properties"]["class"]["enum"] = list(MECHANISMS)
    transition["properties"]["center_k"]["maximum"] = 353
    fields["transitions"] = {"type": "array", "maxItems": TRANSITIONS, "items": transition}
    return schema


def catalog() -> dict[str, Any]:
    catalog = base.catalog()
    catalog["version"] = VERSION
    catalog["experiment_fields"]["sector"]["maximum"] = SECTORS - 1
    catalog["experiment_fields"]["bias_k"]["maximum"] = 353
    catalog["instrument_fields"] = {"kind": {"type": "string", "enum": ["resolved_thermopile"],
                                            "default": "resolved_thermopile"}}
    catalog["predictor_schema"] = predictor_schema()
    catalog["rule_card"] = (
        "Each thermal trial starts with paired specimen and reference cells at the selected bath setpoint. "
        "A pulse heats one pair. A sweep divides the prescribed total power among 32 pairs and measures "
        "one summed differential temperature. The 32 bias cells run from 290 to 352 K in steps of 2 K. "
        "Coarse expansion reports eight sector readings, one per four bias cells. Locator expansion reports "
        "eight readings at ±0.36 K from the four centers in its configured sector. "
        "Channels report specimen-minus-reference temperature in K, expansion in arbitrary units, and "
        "a reference-zero thermometer in K. A resolved thermopile attached to a sweep measures independent "
        "differential temperatures for each cell under the same divided power, in ascending bias order. "
        "It concatenates the time trace of each cell. It measures one cell on a pulse and reports no "
        "expansion on expansion protocols. Its differential and isolated channels include independent "
        "white noise (standard deviation 0.0012 K per read) and time-correlated baseline drift "
        "(standard deviation 0.0020 K, step correlation 0.94). Ordinary pulse and sweep differential "
        "channels include independent white noise (0.010 K per cell) and time-correlated baseline "
        "drift (0.004 K per cell, step correlation 0.94); locator expansion noise standard deviation "
        "is 0.28 and coarse expansion noise standard deviation is 0.08. "
        "Sealed scoring evaluates noise-free resolved-thermopile sweep readouts: per-cell differential "
        "temperature, zero expansion, and isolated thermometer traces concatenated in ascending bias order "
        "across the 32 bias cells under the same divided power. "
        "The 32 sealed sweeps split evenly between two equal-weight regimes: sixteen with bath multiplier in "
        "[0.90, 1.18] and a single active power window in [0.18, 0.35] W, and sixteen with bath multiplier in "
        "[0.65, 0.82] and power pulses in [0.35, 0.60] W including a delayed second pulse. "
        "A predictor contains one to eight passive thermal networks with optional member weights of at "
        "least 0.02 after normalization. Each network contains specimen and reference nodes and may "
        "include an isolated node. Each node declares its id, heat capacity in [0.1, 10] and loss in [0, 10]. "
        "Optional edges declare node IDs a and b and conductance in [0.01, 10]; gain lies in [0.1, 3]. "
        "A network may declare up to five local transitions. Each declares heat_capacity or contact_tightening "
        "as its class, center_k in [289, 353], strength in [0, 3], and optionally width_k in [0.3, 1.5] "
        "(default 0.94 K). The laboratory integrates all network members."
    )
    return catalog


def initial_observation(world: ThermalWorld) -> dict[str, Any]:
    return base.initial_observation(world)


def _world_transitions(world: ThermalWorld) -> list[dict[str, Any]]:
    return [{"class": label, "center_k": center, "strength": strength, "width_k": base.WIDTH_K}
            for label, center, strength in zip(world.transition_classes, world.transition_centers,
                                                world.transition_strengths, strict=True)]


def oracle_predictor(world: ThermalWorld) -> dict[str, Any]:
    model = default_predictor()
    model["members"][0].update(gain=world.differential_calibration, transitions=_world_transitions(world))
    return model


def _effect(biases: np.ndarray, transitions: list[dict[str, Any]]) -> tuple[np.ndarray, np.ndarray]:
    capacities = np.ones_like(biases, dtype=float)
    losses = np.ones_like(biases, dtype=float)
    for transition in transitions:
        increment = transition["strength"] * base.activation(biases, transition["center_k"], transition["width_k"])
        target = capacities if transition["class"] == "heat_capacity" else losses
        target += increment
    return capacities, losses


def _expansion(config: dict[str, Any], transitions: list[dict[str, Any]]) -> np.ndarray:
    centers = np.array([transition["center_k"] for transition in transitions])
    if config["protocol"] == "coarse":
        nearest = np.argmin(np.abs(np.asarray(BIAS_GRID)[:, None] - centers), axis=0)
        return np.bincount(nearest // SECTOR_SIZE, minlength=SECTORS).astype(float)
    start = config["sector"] * SECTOR_SIZE
    biases = (np.asarray(BIAS_GRID[start:start + SECTOR_SIZE])[:, None] + np.array([-0.36, 0.36])).ravel()
    widths = np.array([transition["width_k"] for transition in transitions])
    return base.activation(biases[:, None], centers, widths).sum(axis=1)


def _thermal_config(config: dict[str, Any]) -> tuple[np.ndarray, np.ndarray, float]:
    protocol = config["protocol"]
    biases = np.asarray([config["bias_k"]] if protocol == "pulse" else config.get("biases_k", BIAS_GRID))
    power = np.asarray(config["power_w"])
    if protocol == "sweep":
        power = power / len(BIAS_GRID)
    return biases, power, config["bath"]


def _pack(differential: np.ndarray, isolated: np.ndarray | None = None) -> np.ndarray:
    if isolated is None:
        isolated = np.zeros_like(differential)
    return np.column_stack((differential.ravel(), np.zeros(differential.size), isolated.ravel()))


def _predict_member(member: dict[str, Any], config: dict[str, Any], *,
                    instrument: dict[str, Any] | None = None) -> np.ndarray:
    protocol = config["protocol"]
    if protocol in ("coarse", "locator"):
        expansion = _expansion(config, member["transitions"])
        if instrument is not None:
            expansion = np.zeros_like(expansion)
        zeros = np.zeros_like(expansion)
        return np.column_stack((zeros, expansion, zeros))
    biases, power, bath = _thermal_config(config)
    capacities, losses = _effect(biases, member["transitions"])
    specimen, reference = member["nodes"][:2]
    capacities *= specimen["capacity"]
    losses *= specimen["loss"]
    if member["edges"]:
        traces = []
        for bias, capacity, loss in zip(biases, capacities, losses, strict=True):
            local = {**member, "nodes": [{**specimen, "capacity": capacity, "loss": loss}, *member["nodes"][1:]],
                     "mechanism": {"class": "none"}}
            traces.append(base._connected_response(local, bias, power, bath))
        differential, isolated = map(np.stack, zip(*traces, strict=True))
    else:
        differential = base.paired_response(biases, power, bath, False, 0.0, 0.0, member["gain"],
                                            specimen_capacity=capacities, specimen_loss=losses,
                                            reference_capacity=reference["capacity"], reference_loss=reference["loss"])
        isolated = np.zeros_like(differential)
    if protocol == "sweep" and instrument is None:
        differential, isolated = differential.sum(axis=0), isolated.sum(axis=0)
    return _pack(differential, isolated)


def _checked_config(config: Any) -> dict[str, Any]:
    return validate_experiment(config)


def predict(predictor: Any, config: dict[str, Any], *,
            instrument: dict[str, Any] | None = None) -> np.ndarray:
    candidate = validate_predictor(predictor)
    config = _checked_config(config)
    if instrument is not None:
        instrument = validate_instrument(instrument)
    return np.stack([_predict_member(member, config, instrument=instrument) for member in candidate["members"]])


def run_experiment(world: ThermalWorld, config: dict[str, Any], episode: int, *,
                   instrument: dict[str, Any] | None = None, noisy: bool = True) -> dict[str, Any]:
    episode = base._nonnegative_int(episode, "episode")
    config = _checked_config(config)
    protocol = config["protocol"]
    if instrument is not None:
        validate_instrument(instrument)
    transitions = _world_transitions(world)
    if protocol in ("coarse", "locator"):
        expansion = _expansion(config, transitions)
        if instrument is not None:
            expansion = np.zeros_like(expansion)
        zeros = np.zeros_like(expansion)
        channels = np.column_stack((zeros, expansion, zeros))
        witness_noise = COARSE_NOISE if protocol == "coarse" else LOCATOR_NOISE
        scales = ((THERMOPILE_NOISE, 0.0, THERMOPILE_NOISE) if instrument else
                  (0.0, witness_noise, THERMAL_NOISE))
        drift_spec = None
    else:
        biases, power, bath = _thermal_config(config)
        capacities, losses = _effect(biases, transitions)
        differential = base.paired_response(biases, power, bath, False, 0.0, 0.0, world.differential_calibration,
                                            specimen_capacity=capacities, specimen_loss=losses)
        if protocol == "sweep" and instrument is None:
            differential = differential.sum(axis=0)
        channels = _pack(differential)
        cell_scale = float(np.sqrt(len(BIAS_GRID))) if protocol == "sweep" else 1.0
        thermal_noise = THERMAL_NOISE * cell_scale
        scales = ((THERMOPILE_NOISE, 0.0, THERMOPILE_NOISE) if instrument else
                  (thermal_noise, 0.0, THERMAL_NOISE))
        if instrument is not None:
            n_cells = len(biases)
            n_steps = len(power)
            drift_spec = (n_cells, n_steps, THERMOPILE_DRIFT, THERMOPILE_DRIFT)
        else:
            n_steps = len(power)
            drift_spec = (1, n_steps, THERMAL_DRIFT * cell_scale, THERMAL_DRIFT)
    if noisy:
        key = json.dumps(config, sort_keys=True, separators=(",", ":")).encode()
        words = np.frombuffer(hashlib.sha256(key).digest(), dtype="<u4").tolist()
        stream = 3231 if instrument is not None else 3229
        rng = base._rng(world.seed, stream, episode, *words)
        channels += rng.normal(0.0, scales, channels.shape)
        if drift_spec is not None:
            n_cells, n_steps, diff_drift, iso_drift = drift_spec
            channels[:, 0] += _ar1_drift(rng, (n_cells, n_steps), diff_drift, DRIFT_RHO).ravel()
            channels[:, 2] += _ar1_drift(rng, (n_cells, n_steps), iso_drift, DRIFT_RHO).ravel()
    time = base.DT * np.arange(1, len(channels) + 1)
    return {"columns": ["time", *SENSORS], "rows": np.column_stack((time, channels)).tolist()}


def sealed_probes(seed: int) -> tuple[dict[str, Any], ...]:
    seed = base._nonnegative_int(seed, "probe seed")
    instrument = validate_instrument({"kind": "resolved_thermopile"})
    probes = []
    for index in range(PROBE_COUNT):
        rng = base._rng(seed, 3233, index)
        extrapolation = index >= PROBE_COUNT // 2
        low, high = (0.35, 0.60) if extrapolation else (0.18, 0.35)
        power = np.zeros(base.CASE_STEPS)
        start = int(rng.integers(1, 4))
        stop = int(rng.integers(start + 4, 12))
        power[start:stop] = rng.uniform(low, high, stop - start)
        if extrapolation:
            power[stop + 1] = rng.uniform(low, high)
        bath = float(rng.uniform(0.65, 0.82) if extrapolation else rng.uniform(0.9, 1.18))
        probes.append({
            "config": validate_experiment({
                "protocol": "sweep",
                "bath": bath,
                "power_w": power.tolist(),
            }),
            "instrument": dict(instrument),
            "weight": 1.0,
            "l1_dependent": True,
            "out_of_distribution": extrapolation,
        })
    return tuple(probes)


def structure(world: ThermalWorld, predictor: Any) -> dict[str, Any]:
    candidate = validate_predictor(predictor)
    member = candidate["members"][int(np.argmax(candidate["weights"]))]
    topology = {"members": [{k: v for k, v in member.items() if k != "transitions"}]}
    placeholder = base.ThermalWorld(world.seed, 0, base.MECHANISMS[0], 290.0, 1.0, 1.0)
    report = base.structure(placeholder, topology)
    f1, null = report["f1"], report["same_count_null"]
    del f1["mechanism_class"], null["mechanism_class"]
    claimed = {}
    for entry in member["transitions"]:
        cell = int(np.argmin(np.abs(np.asarray(BIAS_GRID) - entry["center_k"])))
        claimed[cell] = entry["class"]
    actual = dict(zip(world.transition_cells, world.transition_classes, strict=True))
    f1.update(site=base._f1(set(claimed), set(actual)), mechanism_class=base._f1(set(claimed.items()), set(actual.items())))
    chance = 2 * len(claimed) * len(actual) / (len(BIAS_GRID) * (len(claimed) + len(actual)))
    null.update(site=chance, mechanism_class=chance / len(MECHANISMS))
    return {"f1": f1, "same_count_null": null, "claimed_transitions": len(claimed)}
