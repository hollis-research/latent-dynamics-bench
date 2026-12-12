"""Public product-return variant of the fictional v3 carrier network."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, replace

import numpy as np

from . import kinetics_v3 as base


VERSION = "o008-kinetics-3-product-return"
PROMOTED = False
PROTOTYPE_STATUS = "quarantined_superseded"
RETURN_RATE_RANGE = (0.25, 1.90)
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
class ProductReturnWorld(base.KineticsWorld):
    returning_product: str
    return_rate: float


def extend(world: base.KineticsWorld) -> ProductReturnWorld:
    rng = base._stream(world.world_seed, "public_product_return")
    returning_product = "b" if rng.integers(2) else "c"
    return_rate = float(np.exp(rng.uniform(*np.log(RETURN_RATE_RANGE))))
    return ProductReturnWorld(world.world_seed, world.topology, world.rates, returning_product, return_rate)


def generate_world(seed: int) -> ProductReturnWorld:
    return extend(base.generate_world(seed))


def reaction_predictor(topology: base.Topology, rates: tuple[float, ...],
                       returning_product: str, return_rate: float) -> dict:
    predictor = base.reaction_predictor(topology, rates)
    gate = "y" if topology.trigger == "x" else "x"
    predictor["reactions"].append({
        "reactants": {returning_product: 1, gate: 1}, "products": {"h1": 1, gate: 1}, "rate": float(return_rate),
    })
    return predictor


def oracle_predictor(world: ProductReturnWorld) -> dict:
    return validate_predictor(reaction_predictor(world.topology, world.rates, world.returning_product, world.return_rate))


def rivals(world: ProductReturnWorld) -> dict[str, ProductReturnWorld]:
    result = {name: replace(world, topology=topology) for name, topology in base.rivals(world.topology).items()}
    result["returning_product"] = replace(world, returning_product="c" if world.returning_product == "b" else "b")
    return result


def catalog() -> dict:
    catalog = base.catalog()
    fragment = "count are independently uniform. Rate constants are independent log-uniform draws, from 0.012 to "
    replacement = (
        "count are independently uniform. The auxiliary opposite the release trigger catalyzes a return from one "
        "visible product to the first latent pool. The return product is independently uniform across b and c. "
        "The return rate is log-uniform from 0.25 to 1.90. Other rate constants are independent log-uniform draws, from 0.012 to "
    )
    catalog["version"] = VERSION
    catalog["rule_card"] = catalog["rule_card"].replace(fragment, replacement)
    return catalog


def run_experiment(world: ProductReturnWorld, config: Mapping, episode: int | str, *,
                   instrument: Mapping | None = None, noisy: bool = True) -> dict:
    return base._experiment_readout(world, oracle_predictor(world), config, episode, instrument, noisy)


def sealed_probes(seed: int) -> tuple[dict, ...]:
    """Let the visible products accumulate before pulsing either auxiliary."""
    cases = []
    for index in range(32):
        rng = base._stream(seed, "public_delayed_reuse", index // 2)
        strong = index >= 16
        composite = index % 16 >= 8
        first, second = ("x", "y") if index % 2 == 0 else ("y", "x")
        lower, upper = (1.65, 1.98) if strong else (0.04, 0.14)
        pulse_first, pulse_second = map(float, rng.uniform(lower, upper, 2))
        first_time, second_time = float(rng.integers(15, 23) / 8), float(rng.integers(28, 37) / 8)
        config = {
            "dose": {"a": float(rng.uniform(1.45, 1.95))},
            "duration": 6.0, "sample_every": 0.25, "channels": list(TARGET_CHANNELS),
            "additions": [{"time": first_time, "dose": {first: pulse_first}},
                          {"time": second_time, "dose": {second: pulse_second}}],
        }
        if composite:
            config["additions"][1]["dose"][second] *= 0.75
            config["additions"].append({"time": float(rng.integers(38, 46) / 8), "dose": {second: pulse_second * 0.25}})
            config["feed"] = {"a": float(rng.uniform(0.12, 0.23))}
            config["feed_start"] = float(rng.integers(4, 15) / 8)
            config["feed_stop"] = float(rng.integers(38, 47) / 8)
        cases.append({"config": validate_experiment(config), "l1_dependent": strong,
                      "out_of_distribution": composite, "weight": (2.0 if strong else 1.0) / 48})
    return tuple(cases)


def structure(world: ProductReturnWorld, predictor: Mapping) -> dict:
    truth = {base.grammar._reaction_key(reaction) for reaction in oracle_predictor(world)["reactions"]}
    model = validate_predictor(predictor)
    points = model.get("members", [model])
    weights = model.get("weights", [1.0])
    latent_count = world.topology.latent_count
    per_point = [base._point_structure(truth, latent_count, point) for point in points]
    result = {key: float(np.average([row[key] for row in per_point], weights=weights))
              for key in per_point[0]}
    same_count_null = result.pop("same_count_null")
    return {**result, "true_latent_count": latent_count, "f1": {"reaction": result["reaction_f1"]},
            "same_count_null": {"reaction": same_count_null}}
