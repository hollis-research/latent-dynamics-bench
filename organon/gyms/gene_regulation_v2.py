"""Fictional signed Hill networks with competing fast and slow responses."""

from __future__ import annotations

from collections.abc import Mapping
from functools import lru_cache
from hashlib import sha256
from itertools import permutations, product

import numpy as np
from scipy.signal import lfilter

from . import gene_regulation as shared
from .gene_regulation import (
    DRIVE_MAX, GeneWorld, INTERNAL_STEP, OBSERVED, SCHEDULE_MAX, SENSORS, validate_instrument,
)

DOMAIN = "gene_regulation"
VERSION = "o008-gene-regulation-2"
NOISE_SCALE = 0.019
DRIFT_SCALE = 0.061
DRIFT_DECAY = 1.25
PROXY_NOISE_SCALE = 0.006
HIDDEN = ("h", "q")
PROXIES = ("proxy_1", "proxy_2")
DRIFT_REFERENCES = ("offset_a", "offset_b")
NODE_FIELDS = {**shared.NODE_FIELDS, "joint_gain": (-3.0, 3.0)}


def _rng(seed: int | str, namespace: str, *parts: object) -> np.random.Generator:
    digest = sha256(repr((VERSION, namespace, seed, *parts)).encode()).digest()
    return np.random.default_rng(int.from_bytes(digest[:16], "big"))


def generate_world(seed: int) -> GeneWorld:
    """Draw competing hidden responses on three predeclared signal strata."""
    rng = _rng(seed, "world")
    stratum = seed % 3
    magnitudes = ((0.26, 0.40), (0.38, 0.51), (0.49, 0.64))
    visible_nodes = tuple(
        (float(rng.uniform(1.03, 1.24)), float(rng.uniform(0.85, 1.4)),
         float(rng.uniform(0.09, 0.21)), 0.0, 0.0) for _ in OBSERVED
    )
    decay_fast = float(rng.uniform(2.15, 3.85))
    decay_slow = float(rng.uniform(0.27, 0.73))
    gain_fast = decay_fast * float(rng.uniform(0.43, 0.65))
    gain_slow = decay_slow * float(rng.uniform(0.77, 1.24))
    joint_sign = int(rng.choice((-1, 1)))
    hidden_nodes = [
        (0.0, decay_fast, 0.0, gain_fast, joint_sign * gain_fast * float(rng.uniform(0.52, 0.96))),
        (0.0, decay_slow, 0.0, gain_slow, -joint_sign * gain_slow * float(rng.uniform(0.52, 0.96))),
    ]
    if rng.random() < 0.5:
        hidden_nodes.reverse()
    signs = rng.choice((-1, 1), size=2)
    links = tuple(
        (source, target, int(signs[target]) * (1 if source == 2 else -1),
         float(rng.uniform(*magnitudes[stratum])),
         float(rng.uniform(0.24, 0.52)), float(rng.uniform(1.8, 3.4)))
        for source in (2, 3) for target in (0, 1)
    )
    return GeneWorld(seed, ("weak", "medium", "strong")[stratum], visible_nodes + tuple(hidden_nodes), links)


def catalog() -> dict:
    card = shared.catalog()
    card["version"] = VERSION
    card["default_config"]["drive"] = [0.5, -0.5, 0.0, 0.0]
    card["experiment_fields"]["drive"]["items"] = {"type": "number", "minimum": -DRIVE_MAX, "maximum": DRIVE_MAX}
    card["experiment_fields"]["switch"]["items"] = {"type": "number", "minimum": 0.0, "maximum": DRIVE_MAX}
    member = card["predictor_schema"]["properties"]["members"]["items"]
    node = member["properties"]["nodes"]["items"]
    node["properties"]["joint_gain"] = {"type": "number", "minimum": -3.0, "maximum": 3.0, "default": 0}
    card["instrument_fields"]["kind"]["description"] = "Proxy measures two additional model states and optical drift references."
    card["rule_card"] = (
        "Time, inputs, states, and readouts are dimensionless. Drive and switch each hold "
        "one value per time unit. If provided they have the same length. Drive can be negative. "
        "The default switch is zero and the default knockdown multipliers are one. "
        "Rows contain time, a, b, and reporter. Sensor observations include independent measurement "
        "noise and time-correlated drift. An attached proxy adds proxy_1 and proxy_2, "
        "noisy observations of two additional states, plus offset_a and offset_b, noisy "
        "reference readings of the additive drift on a and b. Initial state is production divided by "
        "degradation for each node, before the inputs and multipliers are applied. "
        "The a and b channels report displacement from their initial states. "
        "Each predictor member includes a and b and may declare up to two additional states "
        "with distinct identifiers of 1 to 32 lowercase letters, digits, or underscores, starting "
        "with a letter. The names reporter and proxy are reserved. Nodes declare id, production, "
        "degradation, drive_gain, switch_gain, and optionally joint_gain. The joint term is "
        "joint_gain × drive × switch and defaults to zero. An edge declares source, target, sign (−1 or +1), "
        "gain, k, and n. The signed edge contribution is sign × gain × xⁿ/(kⁿ + xⁿ) from source state x. "
        "The state derivative is its knockdown times nonnegative production "
        "(production plus input and edge contributions, clipped at zero), minus degradation times its state. "
        "Forecasts contain a, b, and a zero reporter. Optional positive weights and optional "
        "nonnegative Gaussian spreads have one entry per member. Each spread entry lists a, b, "
        "and reporter in that order. Defaults are equal weights and zero spreads. "
        "The 32 sealed probes are length-8 schedules with knockdown multipliers of 1, crossing sparse "
        "2-segment schedules (drive magnitude in [0.76, 1.75]) and dense 8-segment balanced-sign schedules "
        "(drive magnitude in [0.58, 1.75]), with sixteen zero-switch trials (weight 1) and sixteen "
        "active-switch trials having 2 or 4 switch segments in [0.54, 1.75] (weight 2)."
    )
    return card


def validate_experiment(config: Mapping) -> dict:
    config = shared._mapping(config, shared.EXPERIMENT_KEYS, "experiment")
    drive = config.get("drive", [0.5, -0.5, 0.0, 0.0])
    if not isinstance(drive, list) or not shared.SCHEDULE_MIN <= len(drive) <= SCHEDULE_MAX:
        raise ValueError(f"drive must contain {shared.SCHEDULE_MIN} to {SCHEDULE_MAX} segments")
    drive = [shared._number(value, (-DRIVE_MAX, DRIVE_MAX), "drive") for value in drive]
    checked = shared.validate_experiment({**config, "drive": [abs(value) for value in drive]})
    checked["drive"] = drive
    return checked


def validate_predictor(predictor: Mapping) -> dict:
    predictor = shared._mapping(predictor, {"members", "weights", "spreads"}, "predictor")
    members = predictor.get("members")
    if not isinstance(members, list):
        return shared.validate_predictor(predictor)
    stripped, coefficients = [], []
    for raw_member in members:
        member = shared._mapping(raw_member, {"nodes", "edges"}, "member")
        raw_nodes = member.get("nodes")
        if not isinstance(raw_nodes, list):
            return shared.validate_predictor(predictor)
        nodes, joints = [], {}
        for raw_node in raw_nodes:
            node = dict(shared._mapping(raw_node, {"id", *NODE_FIELDS}, "node"))
            name = node.get("id")
            if not isinstance(name, str):
                raise ValueError("node id must be a string")
            joints[name] = shared._number(node.pop("joint_gain", 0.0), NODE_FIELDS["joint_gain"], "joint_gain")
            nodes.append(node)
        coefficients.append(joints)
        stripped.append({**member, "nodes": nodes})
    result = shared.validate_predictor({**predictor, "members": stripped})
    for member, joints in zip(result["members"], coefficients, strict=True):
        for node in member["nodes"]:
            node["joint_gain"] = joints[node["id"]]
    return result


def default_predictor() -> dict:
    return validate_predictor(shared.default_predictor())


def oracle_predictor(world: GeneWorld) -> dict:
    names = (*OBSERVED, *HIDDEN)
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
    nodes, edges = member["nodes"], member["edges"]
    names = [node["id"] for node in nodes]
    production, degradation, drive_gain, switch_gain, joint_gain = (
        np.array([node[key] for node in nodes]) for key in NODE_FIELDS
    )
    source = np.array([names.index(edge["source"]) for edge in edges], dtype=int)
    target = np.array([names.index(edge["target"]) for edge in edges], dtype=int)
    k_power = np.array([edge["k"] ** edge["n"] for edge in edges])
    exponent = np.array([edge["n"] for edge in edges])
    links = np.zeros((len(edges), len(nodes)))
    links[np.arange(len(edges)), target] = [edge["sign"] * edge["gain"] for edge in edges]
    multipliers = np.array([[config["knockdown"].get(name, 1.0) for name in names] for config in configs])
    drives = np.array([config["drive"] for config in configs]).T
    switches = np.array([config["switch"] for config in configs]).T
    steps = round(1 / INTERNAL_STEP)
    trajectory = np.empty((len(configs), len(drives) * steps + 1, len(nodes)))
    state = np.broadcast_to(production / degradation, (len(configs), len(nodes)))
    trajectory[:, 0, :] = state

    def slope(levels: np.ndarray, base: np.ndarray) -> np.ndarray:
        powers = np.maximum(levels[:, source], 0.0) ** exponent
        regulated = base + (powers / (k_power + powers)) @ links
        return np.maximum(regulated, 0.0) * multipliers - levels * degradation

    for segment, (drive, switch) in enumerate(zip(drives, switches, strict=True)):
        base = (production + drive[:, None] * drive_gain + switch[:, None] * switch_gain
                + (drive * switch)[:, None] * joint_gain)
        for tick in range(segment * steps + 1, (segment + 1) * steps + 1):
            k1 = slope(state, base)
            k2 = slope(state + INTERNAL_STEP / 2 * k1, base)
            k3 = slope(state + INTERNAL_STEP / 2 * k2, base)
            k4 = slope(state + INTERNAL_STEP * k3, base)
            state = state + INTERNAL_STEP / 6 * (k1 + 2 * (k2 + k3) + k4)
            trajectory[:, tick, :] = state
    return names, trajectory


def _readings(names: list[str], trace: np.ndarray) -> np.ndarray:
    observed = trace[..., [names.index(name) for name in OBSERVED]]
    centered = observed - observed[..., :1, :]
    return np.concatenate((centered, np.zeros((*centered.shape[:-1], 1))), axis=-1)


def predict(predictor: Mapping, config: Mapping) -> np.ndarray:
    checked = validate_predictor(predictor)
    config = validate_experiment(config)
    stride = round(config["sample_every"] / INTERNAL_STEP)
    result = []
    for member in checked["members"]:
        names, trace = _integrate(member, [config])
        result.append(_readings(names, trace)[0, ::stride])
    return np.stack(result)


def run_experiment(world: GeneWorld, config: Mapping, episode: int | str, *,
                   instrument: Mapping | None = None, noisy: bool = True) -> dict:
    config = validate_experiment(config)
    names, trace = _integrate(oracle_predictor(world)["members"][0], [config])
    readings = _readings(names, trace)[0]
    drift = np.zeros_like(readings)
    if noisy:
        readings += _rng(world.seed, "episode/sensors", episode).normal(0.0, NOISE_SCALE, readings.shape)
        drift_rng = _rng(world.seed, "episode/drift", episode)
        survival = np.exp(-DRIFT_DECAY * INTERNAL_STEP)
        impulse = drift_rng.normal(0.0, DRIFT_SCALE * np.sqrt(1 - survival ** 2), readings.shape)
        impulse[0] = drift_rng.normal(0.0, DRIFT_SCALE, len(SENSORS))
        drift = lfilter([1.0], [1.0, -survival], impulse, axis=0)
        readings += drift
    columns = ["time", *SENSORS]
    if instrument is not None:
        validate_instrument(instrument)
        proxy = trace[0][:, [names.index(name) for name in HIDDEN]].copy()
        reference = drift[:, :len(OBSERVED)].copy()
        if noisy:
            proxy += _rng(world.seed, "episode/proxy", episode).normal(0.0, PROXY_NOISE_SCALE, proxy.shape)
            reference += _rng(world.seed, "episode/reference", episode).normal(
                0.0, PROXY_NOISE_SCALE, reference.shape,
            )
        readings = np.column_stack((readings, proxy, reference))
        columns.extend((*PROXIES, *DRIFT_REFERENCES))
    stride = round(config["sample_every"] / INTERNAL_STEP)
    time = np.arange(0, len(readings), stride) * INTERNAL_STEP
    return {"columns": columns, "rows": np.column_stack((time, readings[::stride])).tolist()}


def sealed_probes(seed: int) -> tuple[dict, ...]:
    """Cross the two activation strata with sparse and dense schedule designs."""
    cases = []
    for index in range(32):
        rng = _rng(seed, "probe", index)
        latent = index >= 16
        dense = index % 16 >= 8
        drive = np.zeros(SCHEDULE_MAX)
        switch = np.zeros(SCHEDULE_MAX)
        if dense:
            drive = rng.uniform(0.58, DRIVE_MAX, SCHEDULE_MAX) * rng.permutation([-1] * 4 + [1] * 4)
            if latent:
                active = rng.choice(SCHEDULE_MAX, 4, replace=False)
                switch[active] = rng.uniform(0.54, DRIVE_MAX, 4)
        else:
            active = rng.choice(SCHEDULE_MAX, 2, replace=False)
            drive[active] = rng.uniform(0.76, DRIVE_MAX, 2) * rng.permutation([-1, 1])
            if latent:
                switched = rng.choice(SCHEDULE_MAX, 2, replace=False)
                switch[switched] = rng.uniform(0.60, DRIVE_MAX, 2)
        config = validate_experiment({"drive": drive.tolist(), "switch": switch.tolist()})
        cases.append({"config": config, "l1_dependent": latent,
                      "out_of_distribution": dense, "weight": 2.0 if latent else 1.0})
    return tuple(cases)


@lru_cache(maxsize=2)
def rule_card_structure_guess(dense: bool):
    """Best expected F1 for a declared latent-to-observed graph prior."""
    edges = tuple(product(HIDDEN, OBSERVED))
    signs = (-1, 1) if dense else (-1, 0, 1)
    probabilities = {-1: .5 if dense else .25, 0: .5, 1: .5 if dense else .25}

    def make_graph(layout):
        return {(*edge, sign) for edge, sign in zip(edges, layout, strict=True) if sign}

    possible = [(make_graph(layout), np.prod([probabilities[sign] for sign in layout]))
                for layout in product(signs, repeat=len(edges)) if any(layout)]
    total_mass = sum(mass for _, mass in possible)
    best, expectation = frozenset(), -1.
    for layout in product((-1, 0, 1), repeat=len(edges)):
        graph = make_graph(layout)
        swapped = shared._renamed_claim(graph, list(HIDDEN), HIDDEN[::-1])
        score = sum(mass * max(shared._signed_f1(graph, truth), shared._signed_f1(swapped, truth))
                    for truth, mass in possible) / total_mass
        if score > expectation:
            best, expectation = frozenset(graph), float(score)
    return best, expectation


def structure(world: GeneWorld, predictor: Mapping) -> dict:
    checked = validate_predictor(predictor)
    member = checked["members"][int(np.argmax(checked["weights"]))]
    latent = [node["id"] for node in member["nodes"] if node["id"] not in OBSERVED]
    true = shared._signed_edges(oracle_predictor(world)["members"][0])
    claim = shared._signed_edges(member)
    assignments = tuple(permutations(HIDDEN, len(latent)))

    def matched(edges: set[tuple]) -> float:
        return max(shared._signed_f1(shared._renamed_claim(edges, latent, labels), true)
                   for labels in assignments)

    pairs = [(source["id"], target["id"]) for source in member["nodes"] for target in member["nodes"]]
    rng = _rng(0, "structure-null", len(latent), len(claim))
    null_scores = []
    for _ in range(256):
        chosen = rng.choice(len(pairs), size=len(claim), replace=False)
        signs = rng.choice((-1, 1), size=len(claim))
        null_scores.append(matched({(*pairs[index], int(sign)) for index, sign in zip(chosen, signs, strict=True)}))
    score, null_score = matched(claim), float(np.mean(null_scores))
    priors = {}
    for name, dense in (("all_four_edges", True), ("half_present", False)):
        guess, expectation = rule_card_structure_guess(dense)
        realized = max(shared._signed_f1(guess, true),
                       shared._signed_f1(shared._renamed_claim(guess, list(HIDDEN), HIDDEN[::-1]), true))
        priors[name] = {"guess": sorted(guess), "expected_f1": expectation, "realized_f1": realized}
    public_null = priors["all_four_edges"]["realized_f1"]
    return {"signed_edge_f1": score, "signed_edge_f1_blind": null_score,
            "f1": {"signed_edge": score}, "same_count_null": {"signed_edge": null_score},
            "rule_card_null": {"signed_edge": public_null},
            "skill_over_rule_card_null": {"signed_edge": (score - public_null) / (1 - public_null)
                                          if public_null < 1 else None},
            "rule_card_structure_priors": priors,
            "latent_node_count": len(latent), "latent_node_count_true": len(HIDDEN),
            "latent_node_count_correct": len(latent) == len(HIDDEN)}
