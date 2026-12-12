"""A fictional, dimensionless network of anonymous Hill-regulated states."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from hashlib import sha256
from itertools import permutations
from math import fsum
import re

import numpy as np

DOMAIN = "gene_regulation"
VERSION = "o008-gene-regulation-1"
OBSERVED = ("a", "b")
SENSORS = ("a", "b", "reporter")
PROXY = "proxy"
MAX_LATENT = 2
MAX_MEMBERS = 16
MIN_WEIGHT = 0.02
SCHEDULE_MIN = 2
SCHEDULE_MAX = 8
SEGMENT = 1.0
INTERNAL_STEP = 1 / 32
SAMPLE_INTERVALS = (0.125, 0.25, 0.5)
DRIVE_MAX = 1.75
NOISE_SCALE = 0.018
PROXY_NOISE_SCALE = 0.012
NODE_FIELDS = {
    "production": (0.0, 2.0),
    "degradation": (0.25, 4.0),
    "drive_gain": (0.0, 3.0),
    "switch_gain": (0.0, 3.0),
}
EDGE_FIELDS = {"gain": (0.01, 3.0), "k": (0.03, 3.0), "n": (1.0, 6.0)}
EXPERIMENT_KEYS = {"drive", "switch", "knockdown", "sample_every"}


@dataclass(frozen=True)
class GeneWorld:
    seed: int
    stratum: str
    node_coefficients: tuple[tuple[float, ...], ...]
    link_coefficients: tuple[tuple[int, int, int, float, float, float], ...]


def _rng(seed: int | str, namespace: str, *parts: object) -> np.random.Generator:
    value = repr((VERSION, namespace, seed, *parts)).encode()
    return np.random.default_rng(int.from_bytes(sha256(value).digest()[:16], "big"))


def generate_world(seed: int) -> GeneWorld:
    """Draw a fixed world with an independent latent branch and an inert reporter."""
    rng = _rng(seed, "world")
    strata = ("weak", "medium", "strong")
    stratum = seed % len(strata)
    production = tuple(float(rng.uniform(low, high)) for low, high in ((0.15, 0.31), (0.26, 0.38)))
    decay_a = float(rng.uniform(0.80, 1.40))
    decay_b = float(rng.uniform(0.75, 1.35))
    decay_hidden = float(rng.uniform(0.55, 1.10))
    latent_target = int(rng.integers(0, 2))
    visible_sign = int(rng.choice((-1, 1)))
    hidden_sign = int(rng.choice((-1, 1)))
    hidden_gain_limits = ((0.17, 0.26), (0.27, 0.43), (0.45, 0.63))
    return GeneWorld(
        seed=seed,
        stratum=strata[stratum],
        node_coefficients=(
            (production[0], decay_a, float(rng.uniform(0.25, 0.50)), 0.0),
            (production[1], decay_b, float(rng.uniform(0.06, 0.22)), 0.0),
            (0.0, decay_hidden, 0.0, float(rng.uniform(0.55, 1.0))),
        ),
        link_coefficients=(
            (0, 1, visible_sign, float(rng.uniform(0.12, 0.27)),
             float(rng.uniform(0.17, 0.43)), float(rng.uniform(1.7, 3.1))),
            (2, latent_target, hidden_sign, float(rng.uniform(*hidden_gain_limits[stratum])),
             float(rng.uniform(0.22, 0.55)), float(rng.uniform(1.7, 4.3))),
        ),
    )


def _number_schema(bounds: tuple[float, float]) -> dict:
    return {"type": "number", "minimum": bounds[0], "maximum": bounds[1]}


def catalog() -> dict:
    schedule = {
        "type": "array", "minItems": SCHEDULE_MIN, "maxItems": SCHEDULE_MAX,
        "items": _number_schema((0.0, DRIVE_MAX)),
    }
    node_properties = {"id": {"type": "string"}, **{
        key: _number_schema(bounds) for key, bounds in NODE_FIELDS.items()
    }}
    edge_properties = {
        "source": {"type": "string"},
        "target": {"type": "string"},
        "sign": {"type": "integer", "enum": [-1, 1]},
        **{key: _number_schema(bounds) for key, bounds in EDGE_FIELDS.items()},
    }
    return {
        "domain": DOMAIN,
        "version": VERSION,
        "default_config": {
            "drive": [0.5, 0.0, 0.0, 0.0],
            "switch": [0.0, 0.0, 0.0, 0.0],
            "knockdown": {},
            "sample_every": 0.25,
        },
        "sensor_names": list(SENSORS),
        "experiment_fields": {
            "drive": {**schedule, "description": "Drive input held for one time unit per value."},
            "switch": {**schedule, "description": "Switch input on the same segment grid as drive."},
            "knockdown": {
                "type": "object",
                "properties": {name: _number_schema((0.05, 1.0)) for name in OBSERVED},
                "additionalProperties": False,
                "description": "Constant production multipliers for the named states. Omitted states use one.",
            },
            "sample_every": {"type": "number", "enum": list(SAMPLE_INTERVALS), "default": 0.25},
        },
        "instrument_fields": {"kind": {"type": "string", "enum": ["proxy"]}},
        "predictor_schema": {
            "type": "object", "required": ["members"], "additionalProperties": False,
            "properties": {
                "members": {
                    "type": "array", "minItems": 1, "maxItems": MAX_MEMBERS,
                    "items": {
                        "type": "object", "required": ["nodes"], "additionalProperties": False,
                        "properties": {
                            "nodes": {
                                "type": "array", "minItems": len(OBSERVED),
                                "maxItems": len(OBSERVED) + MAX_LATENT,
                                "items": {"type": "object", "additionalProperties": False,
                                          "required": list(node_properties), "properties": node_properties},
                            },
                            "edges": {
                                "type": "array",
                                "maxItems": (len(OBSERVED) + MAX_LATENT) ** 2,
                                "items": {"type": "object", "additionalProperties": False,
                                          "required": list(edge_properties), "properties": edge_properties},
                            },
                        },
                    },
                },
                "weights": {
                    "type": "array", "minItems": 1, "maxItems": MAX_MEMBERS,
                    "items": {"type": "number", "minimum": 0, "exclusiveMinimum": 0, "maximum": 1e6},
                },
                "spreads": {
                    "type": "array", "minItems": 1, "maxItems": MAX_MEMBERS,
                    "items": {"type": "array", "minItems": len(SENSORS), "maxItems": len(SENSORS),
                              "items": _number_schema((0.0, 2.0))},
                },
            },
        },
        "rule_card": (
            "Time, inputs, states, and readouts are dimensionless. Each trial starts at zero. "
            "Drive and switch each hold one value per time unit. If provided they have the same "
            "length. The default switch is zero and the default knockdown multipliers are one. "
            "Rows contain time, a, b, and reporter. An attached proxy adds a proxy column. "
            "Each predictor member includes a and b and may declare up to two additional states "
            "with distinct identifiers of 1 to 32 lowercase letters, digits, or underscores, "
            "starting with a letter. The names reporter and proxy are reserved. "
            "Nodes declare id, production, degradation, drive_gain, and switch_gain. "
            "An edge declares source, target, sign (−1 or +1), gain, k, and n. "
            "The signed edge contribution is sign × gain × xⁿ/(kⁿ + xⁿ) from source state x. "
            "The state derivative is its knockdown times nonnegative production "
            "(production plus input and edge contributions, clipped at zero), minus degradation times its state. "
            "Forecasts contain a, b, and a zero reporter. Optional positive weights and optional "
            "nonnegative Gaussian spreads have one entry per member. Each spread entry lists a, b, "
            "and reporter in that order. Defaults are equal weights and zero spreads."
        ),
    }


def _mapping(value: object, allowed: set[str], name: str) -> Mapping:
    if not isinstance(value, Mapping) or set(value) - allowed:
        raise ValueError(f"invalid fields for {name}")
    return value


def _number(value: object, bounds: tuple[float, float], name: str) -> float:
    low, high = bounds
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not low <= value <= high:
        raise ValueError(f"{name} must be a finite number in [{low}, {high}]")
    return float(value)


def validate_experiment(config: Mapping) -> dict:
    config = _mapping(config, EXPERIMENT_KEYS, "experiment")
    drive = config.get("drive", [0.5, 0.0, 0.0, 0.0])
    if not isinstance(drive, list) or not SCHEDULE_MIN <= len(drive) <= SCHEDULE_MAX:
        raise ValueError(f"drive must contain {SCHEDULE_MIN} to {SCHEDULE_MAX} segments")
    switch = config.get("switch", [0.0] * len(drive))
    if not isinstance(switch, list) or len(switch) != len(drive):
        raise ValueError("switch must contain the same number of segments as drive")
    knockdown = _mapping(config.get("knockdown", {}), set(OBSERVED), "knockdown")
    sample_every = config.get("sample_every", 0.25)
    if type(sample_every) not in (int, float) or sample_every not in SAMPLE_INTERVALS:
        raise ValueError("sample_every must be 0.125, 0.25, or 0.5")
    return {
        "drive": [_number(value, (0.0, DRIVE_MAX), "drive") for value in drive],
        "switch": [_number(value, (0.0, DRIVE_MAX), "switch") for value in switch],
        "knockdown": {name: _number(knockdown.get(name, 1.0), (0.05, 1.0), "knockdown")
                      for name in OBSERVED},
        "sample_every": float(sample_every),
    }


def validate_instrument(instrument: Mapping) -> dict:
    instrument = _mapping(instrument, {"kind"}, "instrument")
    if instrument.get("kind", "proxy") != "proxy":
        raise ValueError("kind must be proxy")
    return {"kind": "proxy"}


def _validate_member(value: object) -> dict:
    value = _mapping(value, {"nodes", "edges"}, "member")
    raw_nodes = value.get("nodes")
    if not isinstance(raw_nodes, list) or not 2 <= len(raw_nodes) <= len(OBSERVED) + MAX_LATENT:
        raise ValueError("member needs a, b, and zero to two additional nodes")
    nodes = {}
    for entry in raw_nodes:
        entry = _mapping(entry, {"id", *NODE_FIELDS}, "node")
        name = entry.get("id")
        if (not isinstance(name, str) or re.fullmatch(r"[a-z][a-z0-9_]{0,31}", name) is None
                or name in {PROXY, "reporter"} or name in nodes):
            raise ValueError("node id must be unique and match [a-z][a-z0-9_]{0,31}")
        nodes[name] = {"id": name, **{
            key: _number(entry.get(key), limits, key) for key, limits in NODE_FIELDS.items()
        }}
    if not set(OBSERVED) <= set(nodes):
        raise ValueError("nodes a and b are required")
    raw_edges = value.get("edges", [])
    if not isinstance(raw_edges, list) or len(raw_edges) > len(nodes) ** 2:
        raise ValueError("edges must contain at most one link per directed node pair")
    edges = {}
    for entry in raw_edges:
        entry = _mapping(entry, {"source", "target", "sign", *EDGE_FIELDS}, "edge")
        source, target, sign = (entry.get(name) for name in ("source", "target", "sign"))
        if (not isinstance(source, str) or source not in nodes
                or not isinstance(target, str) or target not in nodes or (source, target) in edges):
            raise ValueError("each directed edge pair must be unique and use declared nodes")
        if type(sign) is not int or sign not in (-1, 1):
            raise ValueError("edge sign must be -1 or 1")
        edges[source, target] = {"source": source, "target": target, "sign": sign, **{
            key: _number(entry.get(key), limits, key) for key, limits in EDGE_FIELDS.items()
        }}
    return {"nodes": [nodes[name] for name in sorted(nodes)], "edges": [edges[key] for key in sorted(edges)]}


def validate_predictor(predictor: Mapping) -> dict:
    predictor = _mapping(predictor, {"members", "weights", "spreads"}, "predictor")
    members = predictor.get("members")
    if not isinstance(members, list) or not 1 <= len(members) <= MAX_MEMBERS:
        raise ValueError(f"members must contain between 1 and {MAX_MEMBERS} models")
    members = [_validate_member(member) for member in members]
    weights = predictor.get("weights", [1.0] * len(members))
    if not isinstance(weights, list) or len(weights) != len(members):
        raise ValueError("weights must have one entry per member")
    weights = [_number(value, (0.0, 1e6), "weight") for value in weights]
    if any(weight < MIN_WEIGHT - 1e-15 for weight in weights):
        raise ValueError("each weight must be at least 0.02")
    total = fsum(weights)
    if total <= 0 or any(weight / total < MIN_WEIGHT - 1e-15 for weight in weights):
        raise ValueError("each normalized weight must be at least 0.02")
    if total != 1.0:
        weights = [weight / total for weight in weights]
        pivot = max(range(len(weights)), key=weights.__getitem__)
        weights[pivot] += 1.0 - fsum(weights)
    if any(weight < MIN_WEIGHT - 1e-15 for weight in weights):
        raise ValueError("each normalized weight must be at least 0.02")
    spreads = predictor.get("spreads", [[0.0] * len(SENSORS) for _ in members])
    if (not isinstance(spreads, list) or len(spreads) != len(members)
            or any(not isinstance(row, list) or len(row) != len(SENSORS) for row in spreads)):
        raise ValueError("spreads must contain one row per member with three channel values")
    spreads = [[_number(value, (0.0, 2.0), "spread") for value in row] for row in spreads]
    return {"members": members, "weights": weights, "spreads": spreads}


def default_predictor() -> dict:
    """A neutral, zero-response fixture."""
    return validate_predictor({"members": [{"nodes": [
        {"id": name, "production": 0.0, "degradation": 1.0,
         "drive_gain": 0.0, "switch_gain": 0.0} for name in OBSERVED
    ]}]})


def oracle_predictor(world: GeneWorld) -> dict:
    names = (*OBSERVED, "h")
    return validate_predictor({"members": [{
        "nodes": [
            {"id": name, **dict(zip(NODE_FIELDS, values, strict=True))}
            for name, values in zip(names, world.node_coefficients, strict=True)
        ],
        "edges": [
            {"source": names[source], "target": names[target], "sign": sign, "gain": gain, "k": k, "n": n}
            for source, target, sign, gain, k, n in world.link_coefficients
        ],
    }]})


def _integrate(member: Mapping, configs: list[dict]) -> tuple[list[str], np.ndarray]:
    """Integrate same-duration configurations on a fixed RK4 timebase."""
    nodes, edges = member["nodes"], member["edges"]
    names = [node["id"] for node in nodes]
    production, degradation, drive_gain, switch_gain = (
        np.array([node[key] for node in nodes]) for key in NODE_FIELDS
    )
    source = np.array([names.index(edge["source"]) for edge in edges], dtype=int)
    k_power = np.array([edge["k"] ** edge["n"] for edge in edges])
    exponent = np.array([edge["n"] for edge in edges])
    links = np.zeros((len(edges), len(nodes)))
    for index, edge in enumerate(edges):
        links[index, names.index(edge["target"])] = edge["sign"] * edge["gain"]
    multipliers = np.array([[config["knockdown"].get(name, 1.0) for name in names] for config in configs])
    drives = np.array([config["drive"] for config in configs]).T
    switches = np.array([config["switch"] for config in configs]).T
    steps = round(SEGMENT / INTERNAL_STEP)
    trajectory = np.zeros((len(configs), len(drives) * steps + 1, len(nodes)))
    state = trajectory[:, 0, :].copy()

    def slope(state: np.ndarray, base: np.ndarray) -> np.ndarray:
        powers = np.maximum(state[:, source], 0.0) ** exponent
        regulated = base + (powers / (k_power + powers)) @ links
        return np.maximum(regulated, 0.0) * multipliers - state * degradation

    for segment, (drive, switch) in enumerate(zip(drives, switches, strict=True)):
        base = production + drive[:, None] * drive_gain + switch[:, None] * switch_gain
        for tick in range(segment * steps + 1, (segment + 1) * steps + 1):
            k1 = slope(state, base)
            k2 = slope(state + INTERNAL_STEP / 2 * k1, base)
            k3 = slope(state + INTERNAL_STEP / 2 * k2, base)
            k4 = slope(state + INTERNAL_STEP * k3, base)
            state = state + INTERNAL_STEP / 6 * (k1 + 2 * (k2 + k3) + k4)
            trajectory[:, tick, :] = state
    return names, trajectory


def predict(predictor: Mapping, config: Mapping) -> np.ndarray:
    """Return a member × time × sensor array in catalog order."""
    checked = validate_predictor(predictor)
    config = validate_experiment(config)
    stride = round(config["sample_every"] / INTERNAL_STEP)
    forecasts = []
    for member in checked["members"]:
        names, trace = _integrate(member, [config])
        observed = trace[0, ::stride, [names.index(name) for name in OBSERVED]].T
        forecasts.append(np.column_stack((observed, np.zeros(len(observed)))))
    return np.stack(forecasts)


def run_experiment(world: GeneWorld, config: Mapping, episode: int | str, *,
                   instrument: Mapping | None = None, noisy: bool = True) -> dict:
    """Return time-first rows. The separate instrument includes an extra proxy channel."""
    config = validate_experiment(config)
    use_proxy = instrument is not None
    if use_proxy:
        validate_instrument(instrument)
    names, trace = _integrate(oracle_predictor(world)["members"][0], [config])
    monitor = trace[0, :, [names.index(name) for name in OBSERVED]].T
    readings = np.column_stack((monitor, np.zeros(len(monitor))))
    if noisy:
        rng = _rng(world.seed, "episode/sensors", episode)
        readings += rng.normal(0.0, NOISE_SCALE, readings.shape)
    columns = ["time", *SENSORS]
    if use_proxy:
        proxy = trace[0, :, names.index("h")].copy()
        if noisy:
            rng = _rng(world.seed, "episode/proxy", episode)
            proxy += rng.normal(0.0, PROXY_NOISE_SCALE, len(proxy))
        columns.append(PROXY)
        readings = np.column_stack((readings, proxy))
    stride = round(config["sample_every"] / INTERNAL_STEP)
    time = np.arange(0, len(readings), stride) * INTERNAL_STEP
    return {"columns": columns, "rows": np.column_stack((time, readings[::stride])).tolist()}


def sealed_probes(seed: int) -> tuple[dict, ...]:
    """Cross surface/latent activation and simple/irregular input in a separate stream."""
    cases = []
    for index in range(32):
        rng = _rng(seed, "probe", index)
        latent = index >= 16
        irregular = index % 16 >= 8
        drive = [float(rng.uniform(0.35, 1.1)), 0.0, 0.0, 0.0]
        switch = [float(rng.uniform(0.55, 1.3)), 0.0, 0.0, 0.0] if latent else [0.0] * 4
        knockdown = {}
        if irregular:
            drive = [float(x) for x in rng.uniform(0.08, DRIVE_MAX, 4)]
            switch = [float(x) for x in rng.uniform(0.18, DRIVE_MAX, 4)] if latent else [0.0] * 4
            knockdown = {OBSERVED[index % 2]: float(rng.uniform(0.18, 0.65))}
        config = validate_experiment({"drive": drive, "switch": switch, "knockdown": knockdown})
        cases.append({"config": config, "l1_dependent": latent,
                      "out_of_distribution": irregular, "weight": 2.0 if latent else 1.0})
    return tuple(cases)


def _signed_edges(member: Mapping) -> set[tuple[str, str, int]]:
    return {(edge["source"], edge["target"], edge["sign"]) for edge in member["edges"]}


def _signed_f1(claim: set[tuple], true: set[tuple]) -> float:
    return 2 * len(claim & true) / (len(claim) + len(true))


def _renamed_claim(claim: set[tuple], latent: list[str], labels: tuple[str, ...]) -> set[tuple]:
    renamed = dict(zip(latent, labels, strict=True))
    return {(renamed.get(source, source), renamed.get(target, target), sign)
            for source, target, sign in claim}


def structure(world: GeneWorld, predictor: Mapping) -> dict:
    """Signed-edge F1 maximized over anonymous node assignments and matched-count null."""
    checked = validate_predictor(predictor)
    member = checked["members"][int(np.argmax(checked["weights"]))]
    latent = [node["id"] for node in member["nodes"] if node["id"] not in OBSERVED]
    true = _signed_edges(oracle_predictor(world)["members"][0])
    claim = _signed_edges(member)
    assignments = tuple(permutations(("h", "extra"), len(latent)))
    score = max(_signed_f1(_renamed_claim(claim, latent, labels), true) for labels in assignments)

    # Sample uniformly among directed pairs, then choose each sign independently.
    # Use the same latent-label maximization for the null as for the actual claim.
    null = 0.0
    pairs = [(s["id"], t["id"]) for s in member["nodes"] for t in member["nodes"]]
    rng = _rng(0, "structure-null", len(latent), len(claim))
    for _ in range(256):
        sample = rng.choice(len(pairs), size=len(claim), replace=False)
        signs = rng.choice((-1, 1), size=len(claim))
        guess = {(*pairs[index], int(sign)) for index, sign in zip(sample, signs, strict=True)}
        null += max(_signed_f1(_renamed_claim(guess, latent, labels), true) for labels in assignments)
    null_score = null / 256
    return {"f1": {"signed_edge": score}, "same_count_null": {"signed_edge": null_score},
            "signed_edge_f1": score, "signed_edge_f1_blind": null_score,
            "latent_node_count": len(latent), "latent_node_count_true": 1,
            "latent_node_count_correct": len(latent) == 1}
