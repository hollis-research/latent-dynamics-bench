"""Fictional mass-action gym with timed dosing and a carrier-state assay."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from hashlib import sha256
import json

import numpy as np

from . import kinetics as v1


VERSION = "o008-kinetics-2"
SENSOR_NAMES = ("b", "c", "z")
INPUT_SPECIES = v1.INPUT_SPECIES
DECLARED_SPECIES = v1.DECLARED_SPECIES
TIMES_PER_UNIT = v1.TIMES_PER_UNIT
STRATA = ("slow_competition", "medium_competition", "fast_competition")
NOISE = 0.035
DRIFT_SD = 0.10
DRIFT_TIME = 0.8
GAIN_SD = 0.16
ASSAY_NOISE = 0.035
ASSAY_CHANNEL = "bound_signal"
MAX_ADDITIONS = 3
MAX_MEMBERS = 6
default_predictor = v1.default_predictor


@dataclass(frozen=True)
class KineticsWorld:
    world_seed: int
    kinetic_constants: tuple[float, float, float, float, float, float, float]
    direction_index: int
    exit_index: int
    competition_index: int
    difficulty_stratum: str


def _stream(seed: int, *labels: object) -> np.random.Generator:
    key = json.dumps((VERSION, seed, *labels), separators=(",", ":"), allow_nan=False)
    return np.random.default_rng(int.from_bytes(sha256(key.encode()).digest(), "big"))


def generate_world(seed: int) -> KineticsWorld:
    if type(seed) is not int or not 0 <= seed < 2**128:
        raise ValueError("world seed must be an unsigned 128-bit integer")
    stratum = int(_stream(seed, "competition").integers(3))
    competition = ((0.13, 0.42), (0.49, 0.90), (0.98, 1.65))[stratum]
    parameters = _stream(seed, "rates")
    rates = tuple(float(parameters.uniform(*limits)) for limits in (
        (0.035, 0.16), (0.50, 1.02), (0.025, 0.19), (0.34, 1.70), (0.08, 0.42), (0.40, 1.70), competition))
    topology = _stream(seed, "topology").integers(2, size=3)
    return KineticsWorld(seed, rates, *(int(flag) for flag in topology), STRATA[stratum])


def catalog() -> dict:
    public = v1.catalog()
    public["version"] = VERSION
    public["sensor_names"] = list(SENSOR_NAMES)
    public["default_config"] = validate_experiment({})
    public["experiment_fields"]["additions"] = {
        "type": "array", "maxItems": MAX_ADDITIONS,
        "items": {"type": "object", "additionalProperties": False, "required": ["time", "dose"],
                  "properties": {
                      "time": {"type": "number", "minimum": 0.125, "maximum": 6.0, "multipleOf": 0.125},
                      "dose": {"type": "object", "additionalProperties": False, "minProperties": 1,
                               "properties": {name: {"type": "number", "minimum": 0.0, "maximum": v1.DOSE_MAX}
                                              for name in INPUT_SPECIES[1:]}},
                  }},
    }
    public["instrument_fields"] = {"kind": {"type": "string", "enum": ["carrier_assay"]}}
    point = public["predictor_schema"]
    member = {"type": "object", "additionalProperties": False, "required": ["predictor", "weight"],
              "properties": {"predictor": point, "weight": {"type": "number", "minimum": 0.02, "maximum": 1},
                             "spread": {"type": "array", "minItems": len(SENSOR_NAMES), "maxItems": len(SENSOR_NAMES),
                                        "items": {"type": "number", "minimum": 0, "maximum": 2}}}}
    ensemble = {"type": "object", "additionalProperties": False, "required": ["members"],
                "properties": {"members": {"type": "array", "minItems": 1, "maxItems": MAX_MEMBERS, "items": member}}}
    public["predictor_schema"] = {"type": "object", "oneOf": [point, ensemble]}
    precision_sentence = "The ordinary sensor noise standard deviation is 0.10, or 0.018 with the precision instrument. "
    addition_rules = (
        "Each trial allows up to three additions of x or y at distinct multiples of 0.125 after the start "
        "and before the end. For x and y, the initial dose and later additions total at most 2 each. "
        "Ordinary sensors have independent white noise with standard deviation 0.035, and drift "
        "with standard deviation 0.10 and exponential correlation time 0.8 per trial and channel. "
        "Each sensor has an independent trial-level gain centered at one with standard deviation 0.16. "
        "The carrier assay adds a bound_signal measurement with independent noise standard deviation 0.035. "
        "The target channels are b, c and z. "
    )
    public["rule_card"] = public["rule_card"].replace("Readouts measure a, b, c and z", "Readouts measure b, c and z")
    public["rule_card"] = public["rule_card"].replace(precision_sentence, addition_rules)
    public["rule_card"] += (
        ' A probabilistic predictor may provide a "members" array holding up to six reaction predictors, '
        'each with "weight" between 0.02 and 1 and an optional "spread" array in sensor order. '
        "Each weight must remain at least 0.02 after normalization. Omitted spreads are zero. "
        "Each spread is between zero and two."
    )
    return public


def validate_experiment(config: Mapping) -> dict:
    if not isinstance(config, Mapping):
        raise ValueError("experiment must be an object")
    settings = dict(config)
    additions = settings.pop("additions", [])
    trial = v1.validate_experiment(settings)
    if not isinstance(additions, list) or len(additions) > MAX_ADDITIONS:
        raise ValueError("additions must be an array of up to three timed dose objects")
    normalized = []
    total = {name: trial["dose"][name] for name in INPUT_SPECIES[1:]}
    times = set()
    for addition in additions:
        if not isinstance(addition, Mapping) or set(addition) != {"dose", "time"}:
            raise ValueError("each addition must contain time and dose")
        time = v1._number(addition["time"], "addition time", 0.125, trial["duration"] - 0.125)
        if time * 8 % 1 or time in times:
            raise ValueError("addition times must be distinct multiples of 0.125")
        times.add(time)
        dose = addition["dose"]
        if not isinstance(dose, Mapping) or not dose or set(dose) - total.keys():
            raise ValueError("an addition can set x and y")
        values = {name: v1._number(amount, "addition amount", 0, v1.DOSE_MAX) for name, amount in dose.items()}
        if not any(values.values()):
            raise ValueError("each addition must supply a positive amount")
        for name, amount in values.items():
            total[name] += amount
        normalized.append({"time": time, "dose": {name: values[name] for name in sorted(values) if values[name]}})
    if any(amount > v1.DOSE_MAX + 1e-12 for amount in total.values()):
        raise ValueError("initial and added amounts of x or y must total at most 2 per pool")
    trial["additions"] = sorted(normalized, key=lambda item: item["time"])
    return trial


def validate_instrument(instrument: Mapping) -> dict:
    if not isinstance(instrument, Mapping) or dict(instrument) != {"kind": "carrier_assay"}:
        raise ValueError('instrument format is {"kind":"carrier_assay"}')
    return {"kind": "carrier_assay"}


def validate_predictor(predictor: Mapping) -> dict:
    if not isinstance(predictor, Mapping) or "members" not in predictor:
        return v1.validate_predictor(predictor)
    entries = predictor["members"]
    if set(predictor) != {"members"} or not isinstance(entries, list) or not 1 <= len(entries) <= MAX_MEMBERS:
        raise ValueError("an ensemble contains a members array with one to six predictors")
    members, weights, spreads = [], [], []
    for entry in entries:
        if (not isinstance(entry, Mapping) or not {"predictor", "weight"} <= entry.keys()
                or set(entry) - {"predictor", "weight", "spread"}):
            raise ValueError("each member has a predictor, weight and optional spread")
        members.append(v1.validate_predictor(entry["predictor"]))
        weights.append(v1._number(entry["weight"], "weight", 0.02, 1.0))
        spread = entry.get("spread", [0.0] * len(SENSOR_NAMES))
        if not isinstance(spread, list) or len(spread) != len(SENSOR_NAMES):
            raise ValueError("spread must contain one number per target channel")
        spreads.append([v1._number(value, "spread", 0, 2.0) for value in spread])
    total = sum(weights)
    weights = [value / total for value in weights]
    if min(weights) < 0.02 - 1e-15:
        raise ValueError("each normalized weight must be at least 0.02")
    return {"members": members, "weights": weights, "spreads": spreads}


def _reaction(left, right, rate):
    return {"reactants": left, "products": right, "rate": float(rate)}


def pathway_predictor(direction: int, exit_route: int, competition: int, rates) -> dict:
    primer, trigger = (("x", "y"), ("y", "x"))[direction]
    exit_pool = ("b", "c")[exit_route]
    favored = (primer, trigger)[competition]
    leak, loading, bypass, priming, off, release, crossover = rates
    return {"latent_species": ["h1", "h2"], "reactions": [
        _reaction({"a": 1}, {"b": 1}, leak),
        _reaction({"a": 1}, {"h1": 1}, loading),
        _reaction({"h1": 1}, {"c": 1}, bypass),
        _reaction({"h1": 1, primer: 1}, {"h2": 1, primer: 1}, priming),
        _reaction({"h2": 1}, {"h1": 1}, off),
        _reaction({"h2": 1, trigger: 1}, {exit_pool: 1, trigger: 1}, release),
        _reaction({primer: 1, trigger: 1}, {favored: 2}, crossover),
    ]}


def oracle_predictor(world: KineticsWorld) -> dict:
    return validate_predictor(pathway_predictor(world.direction_index, world.exit_index,
                                               world.competition_index, world.kinetic_constants))


def _indices(predictor: Mapping, names: tuple) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    slots = {name: index for index, name in enumerate(names)}
    entries = predictor["reactions"]
    drift = np.zeros((len(names) + 1, len(entries)))
    reactants = np.full((len(entries), 2), len(names), dtype=int)
    for index, reaction in enumerate(entries):
        source = []
        for name, count in reaction["reactants"].items():
            drift[slots[name], index] -= count
            source.extend([slots[name]] * count)
        for name, count in reaction["products"].items():
            drift[slots[name], index] += count
        reactants[index, :len(source)] = source
    return drift * [reaction["rate"] for reaction in entries], *reactants.T


def _integrate(predictor, trial, outputs) -> tuple[np.ndarray, np.ndarray]:
    names = (*DECLARED_SPECIES, *predictor["latent_species"])
    observed_slots = [names.index(name) for name in outputs]
    rated_drift, first, second = _indices(predictor, names)
    state = np.zeros(len(names) + 1)
    state[-1] = 1.0
    feed = np.zeros_like(state)
    additions = np.zeros((round(trial["duration"] * TIMES_PER_UNIT), len(state)))
    for name in INPUT_SPECIES:
        slot = names.index(name)
        state[slot] = trial["dose"][name]
        feed[slot] = trial["feed"][name]
    for event in trial["additions"]:
        for name, amount in event["dose"].items():
            additions[round(event["time"] * TIMES_PER_UNIT), names.index(name)] = amount

    def rhs(values, influx):
        return rated_drift @ (values[first] * values[second]) + influx

    start = round(trial["feed_start"] * TIMES_PER_UNIT)
    stop = round(trial["feed_stop"] * TIMES_PER_UNIT)
    step = 1 / TIMES_PER_UNIT
    stride = round(trial["sample_every"] * TIMES_PER_UNIT)
    ticks = len(additions)
    times = np.arange(0, ticks + 1, stride) / TIMES_PER_UNIT
    readout = np.empty((len(times), len(outputs)))
    readout[0] = state[observed_slots]
    inactive = np.zeros_like(feed)
    with np.errstate(over="ignore", invalid="ignore"):
        for tick, bolus in enumerate(additions):
            state += bolus
            influx = feed if start <= tick < stop else inactive
            k1 = rhs(state, influx)
            k2 = rhs(state + step * k1 / 2, influx)
            k3 = rhs(state + step * k2 / 2, influx)
            k4 = rhs(state + step * k3, influx)
            state += step * (k1 + 2 * k2 + 2 * k3 + k4) / 6
            if (tick + 1) % stride == 0:
                readout[(tick + 1) // stride] = state[observed_slots]
    if not np.isfinite(readout).all() or np.any(readout < -1e-7):
        readout.fill(np.nan)
    return times, readout


def predict(predictor: Mapping, config: Mapping) -> np.ndarray:
    normalized = validate_predictor(predictor)
    trial = validate_experiment(config)
    if "members" in normalized:
        return np.asarray([_integrate(member, trial, SENSOR_NAMES)[1] for member in normalized["members"]])
    return _integrate(normalized, trial, SENSOR_NAMES)[1]


def run_experiment(world: KineticsWorld, config: Mapping, episode: int | str, *,
                   instrument: Mapping | None = None, noisy: bool = True) -> dict:
    measured = SENSOR_NAMES
    names = SENSOR_NAMES
    if instrument is not None:
        validate_instrument(instrument)
        measured = (*SENSOR_NAMES, "h2")
        names = (*SENSOR_NAMES, ASSAY_CHANNEL)
    times, values = _integrate(oracle_predictor(world), validate_experiment(config), measured)
    channels = len(SENSOR_NAMES)
    if noisy:
        samples = round(times[-1] * TIMES_PER_UNIT) + 1
        lookup = np.rint(times * TIMES_PER_UNIT).astype(int)
        rho = np.exp(-1 / (DRIFT_TIME * TIMES_PER_UNIT))
        errors = _stream(world.world_seed, "sensor-drift", episode).normal(size=(samples, channels))
        drift = np.empty_like(errors)
        drift[0] = DRIFT_SD * errors[0]
        innovation = DRIFT_SD * np.sqrt(1 - rho * rho)
        for tick in range(1, samples):
            drift[tick] = rho * drift[tick - 1] + innovation * errors[tick]
        gains = _stream(world.world_seed, "sensor-gain", episode).normal(1.0, GAIN_SD, channels)
        values[:, :channels] *= gains
        values[:, :channels] += drift[lookup]
        values[:, :channels] += _stream(world.world_seed, "measurement", episode).normal(
            0, NOISE, (samples, channels))[lookup]
        if instrument is not None:
            values[:, channels] += _stream(world.world_seed, "assay", episode).normal(0, ASSAY_NOISE, samples)[lookup]
    return {"columns": ["time", *names], "rows": np.column_stack((times, values)).tolist()}


def sealed_probes(seed: int) -> tuple[dict, ...]:
    cases = []
    for index in range(32):
        rng = _stream(seed, "probe", index)
        active_regime = index >= 16
        composite = index % 16 >= 8
        first, second = (("x", "y"), ("y", "x"))[index % 2]
        a = float(rng.uniform(0.65, 1.55))
        x = float(rng.uniform(0.85, 1.85) if active_regime else rng.uniform(0, 0.14))
        y = float(rng.uniform(0.85, 1.85) if active_regime else rng.uniform(0, 0.14))
        delay = float(rng.integers(5, 23) / 8)
        config = {"dose": {"a": a, first: x, second: 0.0}, "duration": 5.0, "sample_every": 0.25,
                  "additions": [{"time": delay, "dose": {second: y}}]}
        if composite:
            config["dose"][first] *= 0.4
            config["additions"].insert(0, {"time": delay / 2 if delay * 4 % 1 == 0 else delay - 0.25,
                                          "dose": {first: 0.6 * x}})
            config["feed_start"] = float(rng.integers(0, 7) / 8)
            config["feed_stop"] = float(rng.integers(16, 35) / 8)
            config["feed"] = {"a": float(rng.uniform(0.08, 0.23))}
        cases.append({"config": validate_experiment(config), "l1_dependent": active_regime,
                      "out_of_distribution": composite, "weight": (2.0 if active_regime else 1.0) / 48})
    return tuple(cases)


def _point_structure(world: KineticsWorld, submitted: Mapping) -> dict:
    target = oracle_predictor(world)
    truth = {v1._reaction_key(reaction) for reaction in target["reactions"]}
    predicted = {v1._reaction_key(reaction) for reaction in submitted["reactions"]}
    latent = submitted["latent_species"]
    matches = v1._matched_reactions(predicted, latent, truth)
    f1 = 2 * matches / (len(truth) + len(predicted))
    same_count = v1._blind_reaction_f1(truth, latent, len(predicted))
    return {"f1": {"reaction": f1}, "same_count_null": {"reaction": same_count},
            "reaction_f1": f1, "matched_reaction_count": matches,
            "submitted_latent_count": len(latent), "true_latent_count": len(target["latent_species"])}


def structure(world: KineticsWorld, predictor: Mapping) -> dict:
    submitted = validate_predictor(predictor)
    if "members" not in submitted:
        return _point_structure(world, submitted)
    scores = [_point_structure(world, point) for point in submitted["members"]]
    weights = submitted["weights"]
    mean = {key: float(np.average([score[key] for score in scores], weights=weights)) for key in
            ("reaction_f1", "matched_reaction_count", "submitted_latent_count", "true_latent_count")}
    null = float(np.average([score["same_count_null"]["reaction"] for score in scores], weights=weights))
    return {"f1": {"reaction": mean["reaction_f1"]}, "same_count_null": {"reaction": null}, **mean}
