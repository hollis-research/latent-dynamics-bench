"""Canonical, CPU-only mass-action dynamics for the fictional v1 Kinetics gym."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from hashlib import sha256
from itertools import combinations_with_replacement, permutations
import json

import numpy as np


VERSION = "o008-kinetics-1"
DECLARED_SPECIES = ("a", "b", "c", "x", "y", "z")
INPUT_SPECIES = ("a", "x", "y")
SENSOR_NAMES = ("a", "b", "c", "z")
LATENT_NAMES = ("h1", "h2", "h3", "h4")
MAX_LATENT_SPECIES = 2
MAX_REACTIONS = 8
MAX_RATE = 2.0
DOSE_MAX = 2.0
FEED_MAX = 0.25
TIMES_PER_UNIT = 80
SAMPLE_INTERVALS = (0.125, 0.25, 0.5)
STRATA = ("slow", "medium", "fast")
NOISE = 0.10
INSTRUMENT_NOISE = 0.018
DEFAULT_CONFIG = {
    "dose": {"a": 1.0, "x": 0.0, "y": 0.0},
    "feed": {"a": 0.0, "x": 0.0, "y": 0.0},
    "feed_start": 0.0,
    "feed_stop": 2.0,
    "duration": 4.0,
    "sample_every": 0.25,
}


@dataclass(frozen=True)
class KineticsWorld:
    world_seed: int
    reaction_rates: tuple[float, float, float, float]
    active_pool_index: int
    difficulty_stratum: str


def _stream(seed: int, *labels: object) -> np.random.Generator:
    identity = json.dumps((VERSION, seed, *labels), allow_nan=False, separators=(",", ":"))
    digest = sha256(identity.encode()).digest()
    return np.random.default_rng(int.from_bytes(digest, "big"))


def generate_world(seed: int) -> KineticsWorld:
    if type(seed) is not int or seed < 0 or seed >= 2**128:
        raise ValueError("world seed must be an unsigned 128-bit integer")
    stratum = int(_stream(seed, "stratum").integers(3))
    rates = _stream(seed, "rates")
    h_to_c_range = ((0.17, 0.29), (0.39, 0.54), (0.68, 0.88))[stratum]
    values = (
        float(rates.uniform(0.07, 0.22)),
        float(rates.uniform(0.30, 0.72)),
        float(rates.uniform(*h_to_c_range)),
        float(rates.uniform(0.36, 1.12)),
    )
    return KineticsWorld(seed, values, int(_stream(seed, "active").integers(2)), STRATA[stratum])


def _input_schema(maximum: float) -> dict:
    return {
        "type": "object",
        "additionalProperties": False,
        "properties": {name: {"type": "number", "minimum": 0, "maximum": maximum}
                       for name in INPUT_SPECIES},
    }


def predictor_schema() -> dict:
    side = {"type": "object", "additionalProperties": False, "minProperties": 1, "maxProperties": 2,
            "properties": {name: {"type": "integer", "minimum": 1, "maximum": 2}
                           for name in (*DECLARED_SPECIES, *LATENT_NAMES)}}
    return {"type": "object", "additionalProperties": False, "required": ["latent_species", "reactions"],
            "properties": {
                "latent_species": {"type": "array", "uniqueItems": True, "maxItems": MAX_LATENT_SPECIES,
                                   "items": {"type": "string", "enum": list(LATENT_NAMES)}},
                "reactions": {"type": "array", "uniqueItems": True, "maxItems": MAX_REACTIONS,
                              "items": {"type": "object", "additionalProperties": False,
                                        "required": ["reactants", "products", "rate"],
                                        "properties": {"reactants": side, "products": side,
                                                       "rate": {"type": "number", "exclusiveMinimum": 0,
                                                                "maximum": MAX_RATE}}}},
            }}


def catalog() -> dict:
    return {
        "default_config": validate_experiment({}),
        "sensor_names": list(SENSOR_NAMES),
        "experiment_fields": {
            "dose": _input_schema(DOSE_MAX),
            "feed": _input_schema(FEED_MAX),
            "feed_start": {"type": "number", "minimum": 0, "maximum": 6, "multipleOf": 0.125},
            "feed_stop": {"type": "number", "minimum": 0, "maximum": 6, "multipleOf": 0.125},
            "duration": {"type": "number", "minimum": 2, "maximum": 6, "multipleOf": 0.5},
            "sample_every": {"type": "number", "enum": list(SAMPLE_INTERVALS)},
        },
        "instrument_fields": {"kind": {"type": "string", "enum": ["precision"]}},
        "predictor_schema": predictor_schema(),
        "rule_card": (
            "The system uses fictional pools a, b, c, x, y and z. Readouts measure a, b, c and z "
            "at time intervals of 0.125, 0.25 or 0.5. Time, amounts and rates use simulation units. "
            "Each trial begins with the configured doses in a, x and y and zero in the other pools. "
            "The configured feed adds input at a constant rate from feed_start until feed_stop. "
            "The ordinary sensor noise standard deviation is 0.10, or 0.018 with the precision instrument. "
            'A predictor is a JSON object with "latent_species" and "reactions" arrays. Use up to two '
            'latent names from h1, h2, h3 and h4. Each reaction has "reactants", "products" and "rate". '
            "Each side maps pool names to integer coefficients and has the same total of one or two. "
            "The sides must differ. Use zero to eight distinct reactions, each with rate above zero "
            'and at most 2.0. Format example {"latent_species":[],"reactions":[]}. '
            "The integrator applies mass action with a fixed time step and begins latent pools at zero."
        ),
    }


def _number(value: object, name: str, low: float, high: float) -> float:
    if type(value) not in (int, float) or not low <= value <= high:
        raise ValueError(f"{name} must be a finite number from {low} to {high}")
    return float(value)


def validate_experiment(config: Mapping) -> dict:
    if not isinstance(config, Mapping) or set(config) - DEFAULT_CONFIG.keys():
        raise ValueError("experiment fields are dose, feed, feed_start, feed_stop, duration and sample_every")
    normalized = dict(DEFAULT_CONFIG)
    for field, maximum in (("dose", DOSE_MAX), ("feed", FEED_MAX)):
        settings = config.get(field, {})
        if not isinstance(settings, Mapping) or set(settings) - set(INPUT_SPECIES):
            raise ValueError(f"{field} can set a, x and y")
        normalized[field] = {name: _number(settings.get(name, DEFAULT_CONFIG[field][name]),
                                           f"{field}.{name}", 0, maximum) for name in INPUT_SPECIES}
    duration = _number(config.get("duration", DEFAULT_CONFIG["duration"]), "duration", 2, 6)
    start = _number(config.get("feed_start", DEFAULT_CONFIG["feed_start"]), "feed_start", 0, 6)
    stop = _number(config.get("feed_stop", DEFAULT_CONFIG["feed_stop"]), "feed_stop", 0, 6)
    if duration * 2 % 1 or start * 8 % 1 or stop * 8 % 1:
        raise ValueError("duration must be a multiple of 0.5 and feed times multiples of 0.125")
    if not start <= stop <= duration:
        raise ValueError("feed times must satisfy 0 <= feed_start <= feed_stop <= duration")
    step = _number(config.get("sample_every", DEFAULT_CONFIG["sample_every"]),
                   "sample_every", SAMPLE_INTERVALS[0], SAMPLE_INTERVALS[-1])
    if step not in SAMPLE_INTERVALS:
        raise ValueError("sample_every must be 0.125, 0.25 or 0.5")
    normalized.update(duration=duration, feed_start=start, feed_stop=stop, sample_every=step)
    return normalized


def validate_instrument(instrument: Mapping) -> dict:
    if not isinstance(instrument, Mapping) or dict(instrument) != {"kind": "precision"}:
        raise ValueError('instrument format is {"kind":"precision"}')
    return {"kind": "precision"}


def _side(side: object, names: set[str]) -> dict:
    if (not isinstance(side, Mapping) or not side or set(side) - names
            or any(type(coefficient) is not int or coefficient not in (1, 2) for coefficient in side.values())
            or sum(side.values()) > 2):
        raise ValueError("each reaction side must contain one or two declared or latent pool units")
    return dict(sorted(side.items()))


def _reaction_key(reaction: Mapping, relabel: Mapping | None = None) -> tuple:
    aliases = {} if relabel is None else relabel
    return tuple(tuple(sorted((aliases.get(name, name), amount) for name, amount in reaction[side].items()))
                 for side in ("reactants", "products"))


def validate_predictor(predictor: Mapping) -> dict:
    if not isinstance(predictor, Mapping) or set(predictor) != {"latent_species", "reactions"}:
        raise ValueError("predictor must contain latent_species and reactions")
    latent = predictor["latent_species"]
    if (not isinstance(latent, list) or len(latent) > MAX_LATENT_SPECIES
            or any(type(name) is not str or name not in LATENT_NAMES for name in latent)
            or len(set(latent)) != len(latent)):
        raise ValueError("specify up to two distinct latent species from h1, h2, h3 and h4")
    entries = predictor["reactions"]
    if not isinstance(entries, list) or len(entries) > MAX_REACTIONS:
        raise ValueError("reactions must be an array of at most eight reaction objects")
    names = set((*DECLARED_SPECIES, *latent))
    reactions = []
    seen = set()
    for entry in entries:
        if not isinstance(entry, Mapping) or set(entry) != {"reactants", "products", "rate"}:
            raise ValueError("each reaction must contain reactants, products and rate")
        reactants = _side(entry["reactants"], names)
        products = _side(entry["products"], names)
        if reactants == products or sum(reactants.values()) != sum(products.values()):
            raise ValueError("reaction sides must differ and conserve the number of pool units")
        rate = _number(entry["rate"], "rate", 0, MAX_RATE)
        if rate == 0:
            raise ValueError("reaction rate must exceed zero")
        reaction = {"reactants": reactants, "products": products, "rate": rate}
        key = _reaction_key(reaction)
        if key in seen:
            raise ValueError("reaction sides must be distinct within a predictor")
        seen.add(key)
        reactions.append(reaction)
    return {"latent_species": sorted(latent), "reactions": sorted(reactions, key=_reaction_key)}


def default_predictor() -> dict:
    return {"latent_species": [], "reactions": []}


def oracle_predictor(world: KineticsWorld) -> dict:
    active = INPUT_SPECIES[1 + world.active_pool_index]
    reactions = (
        ({"a": 1}, {"b": 1}),
        ({"a": 1}, {"h1": 1}),
        ({"h1": 1}, {"c": 1}),
        ({"h1": 1, active: 1}, {"b": 1, active: 1}),
    )
    return validate_predictor({
        "latent_species": ["h1"],
        "reactions": [{"reactants": left, "products": right, "rate": rate}
                      for (left, right), rate in zip(reactions, world.reaction_rates, strict=True)],
    })


oracle = oracle_predictor


def _integrate(predictor: Mapping, config: Mapping) -> tuple[np.ndarray, np.ndarray]:
    names = (*DECLARED_SPECIES, *predictor["latent_species"])
    index = {name: column for column, name in enumerate(names)}
    inputs = [index[name] for name in INPUT_SPECIES]
    sensors = [index[name] for name in SENSOR_NAMES]
    reactions = predictor["reactions"]
    state = np.zeros(len(names) + 1)
    state[-1] = 1.0  # Unary multiplication uses a fixed factor of one.
    state[inputs] = [config["dose"][name] for name in INPUT_SPECIES]
    feed = np.zeros_like(state)
    feed[inputs] = [config["feed"][name] for name in INPUT_SPECIES]
    inactive_feed = np.zeros_like(state)
    drift = np.zeros((len(state), len(reactions)))
    reactant_indices = np.full((len(reactions), 2), len(names), dtype=int)
    for column, reaction in enumerate(reactions):
        source = []
        for name, count in reaction["reactants"].items():
            drift[index[name], column] -= count
            source.extend([index[name]] * count)
        for name, count in reaction["products"].items():
            drift[index[name], column] += count
        reactant_indices[column, :len(source)] = source
    rates = np.array([reaction["rate"] for reaction in reactions])
    rated_drift = drift * rates
    first, second = reactant_indices.T

    def derivative(at: np.ndarray, influx: np.ndarray) -> np.ndarray:
        return rated_drift @ (at[first] * at[second]) + influx

    ticks = round(config["duration"] * TIMES_PER_UNIT)
    stride = round(config["sample_every"] * TIMES_PER_UNIT)
    start = round(config["feed_start"] * TIMES_PER_UNIT)
    stop = round(config["feed_stop"] * TIMES_PER_UNIT)
    step = 1 / TIMES_PER_UNIT
    times = np.arange(0, ticks + 1, stride) / TIMES_PER_UNIT
    readout = np.empty((len(times), len(sensors)))
    readout[0] = state[sensors]
    with np.errstate(over="ignore", invalid="ignore"):
        for tick in range(ticks):
            influx = feed if start <= tick < stop else inactive_feed
            k1 = derivative(state, influx)
            k2 = derivative(state + (step / 2) * k1, influx)
            k3 = derivative(state + (step / 2) * k2, influx)
            k4 = derivative(state + step * k3, influx)
            state += (step / 6) * (k1 + 2 * k2 + 2 * k3 + k4)
            if (tick + 1) % stride == 0:
                readout[(tick + 1) // stride] = state[sensors]
    if not np.isfinite(readout).all() or np.any(readout < -1e-7):
        readout.fill(np.nan)
    return times, readout


def predict(predictor: Mapping, config: Mapping) -> np.ndarray:
    """Return one point-forecast trajectory, with unit weight and zero spread."""
    return _integrate(validate_predictor(predictor), validate_experiment(config))[1]


def run_experiment(world: KineticsWorld, config: Mapping, episode: int | str, *,
                   instrument: Mapping | None = None, noisy: bool = True) -> dict:
    if instrument is not None:
        validate_instrument(instrument)
    times, targets = _integrate(oracle_predictor(world), validate_experiment(config))
    if noisy:
        scale = NOISE if instrument is None else INSTRUMENT_NOISE
        # Generate on the internal clock so shared times receive the same measurements.
        samples = _stream(world.world_seed, "measurement", episode).normal(
            0, scale, size=(round(times[-1] * TIMES_PER_UNIT) + 1, len(SENSOR_NAMES)))
        targets += samples[np.rint(times * TIMES_PER_UNIT).astype(int)]
    return {"columns": ["time", *SENSOR_NAMES], "rows": np.column_stack((times, targets)).tolist()}


def sealed_probes(seed: int) -> tuple[dict, ...]:
    """Generate the trusted 2×2 panel from a seed independent of the world."""
    probes = []
    for index in range(32):
        rng = _stream(seed, "probe", index)
        latent = index >= 16
        scheduled = index % 16 >= 8
        aux_amplitude = rng.uniform(0.75, 2.0) if latent else rng.uniform(0, 0.15)
        primary, secondary = ("x", "y") if index % 2 == 0 else ("y", "x")
        config = {
            "dose": {"a": float(rng.uniform(0.25, 1.25) if scheduled else rng.uniform(0.55, 2.0)),
                     primary: float(aux_amplitude), secondary: float(rng.uniform(0, 0.16))},
            "feed": {"a": float(rng.uniform(0.10, FEED_MAX)) if scheduled else 0.0,
                     secondary: float(rng.uniform(0.12, FEED_MAX)) if scheduled and latent else 0.0},
            "feed_start": float(rng.integers(3, 11) / 8) if scheduled else 0.0,
            "feed_stop": float(rng.integers(19, 32) / 8) if scheduled else 0.0,
            "duration": 4.0,
            "sample_every": 0.25,
        }
        probes.append({"config": validate_experiment(config), "l1_dependent": latent,
                       "out_of_distribution": scheduled, "weight": 1.0 / 32})
    return tuple(probes)


def _matched_reactions(predicted: set[tuple], latent: list[str], truth: set[tuple]) -> int:
    best = 0
    for aliases in permutations(LATENT_NAMES, len(latent)):
        labels = dict(zip(latent, aliases, strict=True))
        relabeled = {tuple(tuple(sorted((labels.get(name, name), amount) for name, amount in side))
                           for side in reaction) for reaction in predicted}
        best = max(best, len(relabeled & truth))
    return best


def _blind_reaction_f1(truth: set[tuple], latent: list[str], reaction_count: int) -> float:
    rng = _stream(0, "structure_null", len(latent), reaction_count)
    names = (*DECLARED_SPECIES, *latent)
    sides = (
        [((name, 1),) for name in names],
        [((first, 2),) if first == second else ((first, 1), (second, 1))
         for first, second in combinations_with_replacement(sorted(names), 2)],
    )
    choices = [(left, right) for arity in sides for left in arity for right in arity if left != right]
    matches = [_matched_reactions({choices[choice] for choice in rng.choice(len(choices), reaction_count,
                                                                           replace=False)}, latent, truth)
               for _ in range(128)]
    return float(2 * np.mean(matches) / (reaction_count + len(truth)))


def structure(world: KineticsWorld, predictor: Mapping) -> dict:
    submitted = validate_predictor(predictor)
    true_model = oracle_predictor(world)
    truth = {_reaction_key(reaction) for reaction in true_model["reactions"]}
    predicted = {_reaction_key(reaction) for reaction in submitted["reactions"]}
    latent = submitted["latent_species"]
    matches = _matched_reactions(predicted, latent, truth)
    reaction_f1 = 2 * matches / (len(truth) + len(predicted))
    same_count = _blind_reaction_f1(truth, latent, len(predicted))
    return {"f1": {"reaction": reaction_f1}, "same_count_null": {"reaction": same_count},
            "reaction_f1": reaction_f1, "blind_same_count_reaction_f1": same_count,
            "matched_reaction_count": matches,
            "submitted_latent_count": len(latent), "true_latent_count": len(true_model["latent_species"])}
