"""Public development prototype for independently addressable fictional carriers."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, replace
from hashlib import sha256
import json

import numpy as np

from . import kinetics_v3 as base
from . import kinetics_v3_product_return as reuse


VERSION = "o008-kinetics-3-parallel-public"
PROMOTED = False
PROTOTYPE_STATUS = "quarantined_unpromoted"
RATE_RANGES = {
    "basal_b": base.RATE_RANGES["basal_b"],
    "basal_c": base.RATE_RANGES["basal_c"],
    "primary_loading": base.RATE_RANGES["loading"],
    "primary_release": base.RATE_RANGES["release"],
    "competition": base.RATE_RANGES["competition"],
    "product_return": reuse.RETURN_RATE_RANGE,
    "parallel_loading": base.RATE_RANGES["loading"],
    "parallel_release": base.RATE_RANGES["release"],
}
OPPOSITE = {"x": "y", "y": "x", "b": "c", "c": "b"}
ASSAY_CHANNEL = base.ASSAY_CHANNEL
ASSAY_KIND = base.ASSAY_KIND
ASSAY_BUILD_CREDITS = base.ASSAY_BUILD_CREDITS
TARGET_CHANNELS = base.TARGET_CHANNELS
default_predictor = base.default_predictor
validate_predictor = base.validate_predictor
validate_experiment = base.validate_experiment
validate_instrument = base.validate_instrument
experiment_purchase_credits = base.experiment_purchase_credits
predict = base.predict
predict_readout = base.predict_readout


@dataclass(frozen=True)
class Topology:
    primer: str
    trigger: str
    exit_pool: str
    favored: str
    returning_product: str
    latent_count: int


@dataclass(frozen=True)
class ParallelWorld:
    world_seed: int
    topology: Topology
    rates: tuple[float, ...]


def _stream(seed: int, label: str) -> np.random.Generator:
    key = json.dumps((VERSION, seed, label), separators=(",", ":"), allow_nan=False)
    return np.random.default_rng(int.from_bytes(sha256(key.encode()).digest(), "big"))


def _draw_rates(rng: np.random.Generator, ranges) -> tuple[float, ...]:
    return tuple(float(np.exp(rng.uniform(np.log(low), np.log(high)))) for low, high in ranges)


def generate_world(seed: int) -> ParallelWorld:
    if type(seed) is not int or not 0 <= seed < 2**128:
        raise ValueError("world seed must be an unsigned 128-bit integer")
    primer, trigger, exit_pool, favored, returning, count = _stream(seed, "topology").integers(2, size=6)
    topology = Topology("xy"[primer], "xy"[trigger], "bc"[exit_pool], "xy"[favored], "bc"[returning], 1 + int(count))
    rates = _draw_rates(_stream(seed, "rates"), RATE_RANGES.values())
    return ParallelWorld(seed, topology, rates)


def extend_public_world(world: base.KineticsWorld) -> ParallelWorld:
    previous = reuse.extend(world)
    original = previous.topology
    topology = Topology(original.primer, original.trigger, original.exit_pool, original.favored,
                        previous.returning_product, original.latent_count)
    parallel = _draw_rates(_stream(world.world_seed, "parallel-rates"), tuple(RATE_RANGES.values())[6:])
    return ParallelWorld(world.world_seed, topology, (*world.rates[:5], previous.return_rate, *parallel))


def rivals(world: ParallelWorld) -> dict[str, ParallelWorld]:
    topology = world.topology
    changes = {
        "primer": OPPOSITE[topology.primer],
        "trigger": OPPOSITE[topology.trigger],
        "exit_pool": OPPOSITE[topology.exit_pool],
        "favored": OPPOSITE[topology.favored],
        "returning_product": OPPOSITE[topology.returning_product],
        "latent_count": 3 - topology.latent_count,
    }
    return {field: replace(world, topology=replace(topology, **{field: change})) for field, change in changes.items()}


def _reaction(reactants: dict, products: dict, rate: float) -> dict:
    return {"reactants": reactants, "products": products, "rate": float(rate)}


def reaction_predictor(topology: Topology, rates: tuple[float, ...]) -> dict:
    basal_b, basal_c, loading, release, competition, returned, parallel_loading, parallel_release = rates
    primer, trigger, product = topology.primer, topology.trigger, topology.exit_pool
    other_primer, other_trigger, other_product = OPPOSITE[primer], OPPOSITE[trigger], OPPOSITE[product]
    reactions = [
        _reaction({"a": 1}, {"b": 1}, basal_b),
        _reaction({"a": 1}, {"c": 1}, basal_c),
        _reaction({"a": 1, primer: 1}, {"h1": 1, primer: 1}, loading),
        _reaction({"h1": 1, trigger: 1}, {product: 1, trigger: 1}, release),
        _reaction({"x": 1, "y": 1}, {topology.favored: 2}, competition),
        _reaction({topology.returning_product: 1, other_trigger: 1}, {"h1": 1, other_trigger: 1}, returned),
    ]
    if topology.latent_count == 2:
        reactions.extend([
            _reaction({"a": 1, other_primer: 1}, {"h2": 1, other_primer: 1}, parallel_loading),
            _reaction({"h2": 1, other_trigger: 1}, {other_product: 1, other_trigger: 1}, parallel_release),
        ])
    return {"latent_species": ["h1", "h2"][:topology.latent_count], "reactions": reactions}


def strong_one_pool(topology: Topology, rates: tuple[float, ...], *, product_x: str, product_y: str,
                    return_gate: str) -> dict:
    """Allow separate entry and exit routes through the same observed carrier."""
    basal_b, basal_c, load_x, release_x, competition, returned, load_y, release_y = rates
    return {"latent_species": ["h1"], "reactions": [
        _reaction({"a": 1}, {"b": 1}, basal_b),
        _reaction({"a": 1}, {"c": 1}, basal_c),
        _reaction({"a": 1, "x": 1}, {"h1": 1, "x": 1}, load_x),
        _reaction({"a": 1, "y": 1}, {"h1": 1, "y": 1}, load_y),
        _reaction({"h1": 1, "x": 1}, {product_x: 1, "x": 1}, release_x),
        _reaction({"h1": 1, "y": 1}, {product_y: 1, "y": 1}, release_y),
        _reaction({"x": 1, "y": 1}, {topology.favored: 2}, competition),
        _reaction({topology.returning_product: 1, return_gate: 1}, {"h1": 1, return_gate: 1}, returned),
    ]}


def oracle_predictor(world: ParallelWorld) -> dict:
    return validate_predictor(reaction_predictor(world.topology, world.rates))


def catalog() -> dict:
    result = base.catalog()
    beginning, remainder = result["rule_card"].split("The world contains basal exits", 1)
    _, grammar = remainder.split('A predictor contains', 1)
    result["version"] = VERSION
    result["rule_card"] = beginning + (
        "The world contains basal exits a to b and a to c. One auxiliary catalyzes direct loading of h1 from a. "
        "Either auxiliary can catalyze h1 discharge into b or c. Competition between the auxiliaries favors "
        "either one. Either product can return to h1 under the auxiliary opposite the h1 discharge trigger. "
        "If present, h2 has loading catalyzed by the other loading auxiliary and discharges to the other product "
        "under the other trigger. The five binary choices and latent count are independently uniform. Basal "
        "rates are independent log-uniform draws from 0.012 to 0.38, product return from 0.25 to 1.90 and other "
        'rates from 0.06 to 1.90. A predictor contains'
    ) + grammar
    return result


def run_experiment(world: ParallelWorld, config: Mapping, episode: int | str, *,
                   instrument: Mapping | None = None, noisy: bool = True) -> dict:
    return base._experiment_readout(world, oracle_predictor(world), config, episode, instrument, noisy)
