"""Public development prototype for a fictional, dimensionless carrier network."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, replace
from hashlib import sha256
import json

import numpy as np

from . import kinetics as grammar
from . import kinetics_v2 as previous


VERSION = "o008-kinetics-4-revd-v2"
TARGET_CHANNELS = ("b", "c", "z")
ASSAY_CHANNEL = "carrier"
MEASUREMENT_CHANNELS = (*TARGET_CHANNELS, ASSAY_CHANNEL)
ASSAY_KIND = "carrier_assay"
DEFAULT_CHANNEL = "b"
DEFAULT_SAMPLE_INTERVAL = 0.5
NOISE = 0.05
DRIFT_SD = 0.12
DRIFT_TIME = previous.DRIFT_TIME
GAIN_SD = previous.GAIN_SD
ASSAY_NOISE = previous.ASSAY_NOISE

RUN_BASE_CREDITS = 20
EXTRA_CHANNEL_CREDITS = 5
SAMPLE_OPTION_CREDITS = {0.5: 0, 0.25: 3, 0.125: 6}
ASSAY_BUILD_CREDITS = 50
RATE_RANGES = {
    "basal_b": (0.004, 0.45),
    "basal_c": (0.004, 0.45),
    "loading": (0.24, 1.92),
    "autocat": (0.24, 1.92),
    "release": (0.24, 1.92),
    "competition": (0.24, 1.92),
    "product_gate": (0.42, 1.92),
    "transfer": (0.28, 1.92),
}
# Maximizes prior expected reaction F1 over all legal reaction counts and latent relabelings.
RULE_CARD_NULL_PRIOR_MEAN = 17 / 24
RULE_CARD_NULL_REACTIONS = (
    ((("a", 1),), (("b", 1),)),
    ((("a", 1),), (("c", 1),)),
    ((("a", 1), ("h1", 1)), (("h1", 2),)),
    ((("a", 1), ("x", 1)), (("h1", 1), ("x", 1))),
    ((("a", 1), ("y", 1)), (("h1", 1), ("y", 1))),
    ((("h1", 1),), (("h2", 1),)),
    ((("x", 1), ("y", 1)), (("x", 2),)),
    ((("x", 1), ("y", 1)), (("y", 2),)),
)


@dataclass(frozen=True)
class Topology:
    primer: str
    trigger: str
    exit_pool: str
    favored: str
    recycle_exit: bool
    latent_count: int


@dataclass(frozen=True)
class KineticsWorld:
    world_seed: int
    topology: Topology
    rates: tuple[float, ...]


def _stream(seed: int, *labels: object) -> np.random.Generator:
    key = json.dumps((VERSION, seed, *labels), separators=(",", ":"), allow_nan=False)
    return np.random.default_rng(int.from_bytes(sha256(key.encode()).digest(), "big"))


def generate_world(seed: int) -> KineticsWorld:
    if type(seed) is not int or not 0 <= seed < 2**128:
        raise ValueError("world seed must be an unsigned 128-bit integer")
    primer, trigger, exit_pool, favored, recycle_exit, count = _stream(seed, "topology").integers(2, size=6)
    topology = Topology("xy"[primer], "xy"[trigger], "bc"[exit_pool], "xy"[favored], bool(recycle_exit), 1 + int(count))
    rng = _stream(seed, "rates")
    rates = tuple(float(np.exp(rng.uniform(np.log(low), np.log(high)))) for low, high in RATE_RANGES.values())
    return KineticsWorld(seed, topology, rates)


def rivals(topology: Topology) -> dict[str, Topology]:
    alternate = {"x": "y", "y": "x", "b": "c", "c": "b"}
    return {
        "primer": replace(topology, primer=alternate[topology.primer]),
        "trigger": replace(topology, trigger=alternate[topology.trigger]),
        "exit_pool": replace(topology, exit_pool=alternate[topology.exit_pool]),
        "favored": replace(topology, favored=alternate[topology.favored]),
        "recycle_exit": replace(topology, recycle_exit=not topology.recycle_exit),
        "latent_count": replace(topology, latent_count=3 - topology.latent_count),
    }


def reaction_predictor(topology: Topology, rates: tuple[float, ...]) -> dict:
    basal_b, basal_c, loading, autocat, release, competition, product_gate, transfer = rates
    primer, trigger, exit_pool, favored = topology.primer, topology.trigger, topology.exit_pool, topology.favored
    source = "h2" if topology.latent_count == 2 else "h1"
    other_pool = "c" if exit_pool == "b" else "b"
    sink = "a" if topology.recycle_exit else other_pool
    reaction = previous._reaction
    reactions = [
        reaction({"a": 1}, {"b": 1}, basal_b),
        reaction({"a": 1}, {"c": 1}, basal_c),
        reaction({"a": 1, primer: 1}, {"h1": 1, primer: 1}, loading),
        reaction({"a": 1, "h1": 1}, {"h1": 2}, autocat),
        reaction({source: 1, trigger: 1}, {exit_pool: 1, trigger: 1}, release),
        reaction({"x": 1, "y": 1}, {favored: 2}, competition),
        reaction({exit_pool: 1, source: 1}, {sink: 1, source: 1}, product_gate),
    ]
    if topology.latent_count == 2:
        reactions.append(reaction({"h1": 1}, {"h2": 1}, transfer))
    return {"latent_species": ["h1", "h2"][:topology.latent_count], "reactions": reactions}


def oracle_predictor(world: KineticsWorld) -> dict:
    return grammar.validate_predictor(reaction_predictor(world.topology, world.rates))


default_predictor = grammar.default_predictor
validate_predictor = previous.validate_predictor


def validate_experiment(config: Mapping) -> dict:
    if not isinstance(config, Mapping):
        raise ValueError("experiment must be an object")
    settings = dict(config)
    channels = settings.pop("channels", [DEFAULT_CHANNEL])
    if (not isinstance(channels, list) or not 1 <= len(channels) <= len(MEASUREMENT_CHANNELS)
            or any(type(channel) is not str or channel not in MEASUREMENT_CHANNELS for channel in channels)
            or len(set(channels)) != len(channels)):
        raise ValueError("channels must be a nonempty list of distinct names from b, c, z and carrier")
    settings.setdefault("sample_every", DEFAULT_SAMPLE_INTERVAL)
    trial = previous.validate_experiment(settings)
    return {**trial, "channels": [name for name in MEASUREMENT_CHANNELS if name in channels]}


def validate_instrument(instrument: Mapping) -> dict:
    if not isinstance(instrument, Mapping) or dict(instrument) != {"kind": ASSAY_KIND}:
        raise ValueError('instrument format is {"kind":"carrier_assay"}')
    return {"kind": ASSAY_KIND}


def experiment_purchase_credits(config: Mapping) -> int:
    """Return the proposed development tariff before assay purchase and reads."""
    trial = validate_experiment(config)
    return (RUN_BASE_CREDITS + EXTRA_CHANNEL_CREDITS * (len(trial["channels"]) - 1)
            + SAMPLE_OPTION_CREDITS[trial["sample_every"]])


def catalog() -> dict:
    base = previous.catalog()
    fields = base["experiment_fields"]
    fields["sample_every"]["default"] = DEFAULT_SAMPLE_INTERVAL
    fields["channels"] = {
        "type": "array", "minItems": 1, "maxItems": len(MEASUREMENT_CHANNELS), "uniqueItems": True,
        "items": {"type": "string", "enum": list(MEASUREMENT_CHANNELS)}, "default": [DEFAULT_CHANNEL],
    }
    base.update(
        version=VERSION,
        default_config=validate_experiment({}),
        sensor_names=list(TARGET_CHANNELS),
        measurement_channels=list(MEASUREMENT_CHANNELS),
        inert_channels=["z"],
        instrument_required_channels=[ASSAY_CHANNEL],
        instrument_required_fields=["kind"],
        experiment_tariff=(
            "Price: 20 credits for one channel, 5 per additional channel, "
            "and 3 or 6 extra for sample intervals of 0.25 or 0.125, respectively."
        ),
        rule_card=(
            "The system uses fictional, dimensionless pools a, b, c, x, y and z. Each trial begins with the "
            "configured doses in a, x and y and zero in the other pools. The configured feed runs from feed_start "
            "to feed_stop. Up to three timed additions of x or y are allowed. The initial dose plus later "
            "additions total at most 2 for each auxiliary. Sample intervals are 0.5 by default, 0.25 or 0.125. "
            "A trial records its selected channels in the order b, c, z, carrier. The carrier channel requires "
            "the attached carrier_assay instrument. It measures the sum of latent pool amounts with independent "
            "white noise of standard deviation 0.035. Other selected channels have white noise of standard "
            "deviation 0.05, drift of standard deviation 0.12 and exponential correlation time 0.8, and trial "
            "gain centered at one with standard deviation 0.16. These noise streams are independent per channel. "
            "The scoring targets are b, c and z. Pool z has no dynamics. Its noise is omitted from own-data "
            "scores, and a record measuring only z has no predictive skill value. "
            "The world contains basal exits a to b and a to c. Either auxiliary (x or y) catalyzes loading of "
            "the first latent pool (a + primer -> h1 + primer), which amplifies autocatalytically from substrate "
            "(a + h1 -> 2 h1). Either auxiliary catalyzes release from the final latent pool (h1, or h2 when two "
            "latent pools are present with first-order transfer h1 -> h2) into exit pool b or c. Competition "
            "between the auxiliaries (x + y -> 2 favored) favors either x or y. The final latent pool also "
            "catalyzes a reaction on the exit pool, either converting it into the other product pool "
            "(exit + source -> other + source) or recycling it to substrate (exit + source -> a + source). "
            "The five binary choices and latent count (1 or 2) are independently uniform. Rate constants are "
            "independent log-uniform draws: 0.004 to 0.45 for basal exits, 0.42 to 1.92 for the exit-pool "
            "reaction catalyzed by the final latent pool, 0.28 to 1.92 for latent transfer, and 0.24 to 1.92 "
            "for loading, autocatalysis, release, and competition. "
            'A predictor contains "latent_species" and "reactions" arrays. Use up to two latent names from h1, '
            "h2, h3 and h4. A reaction lists reactants, products and a rate greater than zero and at most 2. "
            "There may be up to eight distinct reactions. Each side lists one or two pool units in total and "
            'conserves that total. The integrator applies mass action on a fixed clock. A probabilistic predictor '
            'allows a "members" array with up to six reaction predictors. Each member lists its predictor and '
            "weight. A weight must be at least 0.02 before and after normalization and at most 1 before "
            "normalization. An optional spread array follows target channel order. Each spread is between zero "
            "and two. Omitted spreads are zero. "
            "The 32 sealed probes have duration 6.0 and sample_every 0.25 with paired x/y auxiliary orders, "
            "sixteen weak-auxiliary cases (doses in [0.06, 0.16], weight 1) and sixteen strong-auxiliary cases "
            "(doses in [1.70, 1.98], weight 2). Half are early-feed cases (initial a in [1.45, 1.95], feed 0.25 "
            "from 0.0 to 2.0, one delayed second-auxiliary addition in [3.125, 4.625]); half are reduced-initial-"
            "stock late-feed cases (initial a at 0.25 times that draw, feed 0.25 from 3.0 to 6.0, split lead "
            "and follow auxiliary additions)."
        ),
    )
    return base


def _point_readout(point: Mapping, trial: Mapping, channels: tuple[str, ...]) -> tuple[np.ndarray, np.ndarray]:
    latent = point["latent_species"]
    outputs = (*TARGET_CHANNELS, *latent)
    times, values = previous._integrate(point, trial, outputs)
    return times, np.column_stack([
        values[:, len(TARGET_CHANNELS):].sum(axis=1) if name == ASSAY_CHANNEL
        else values[:, TARGET_CHANNELS.index(name)]
        for name in channels
    ])


def _prediction(predictor: Mapping, trial: Mapping, channels: tuple[str, ...]) -> np.ndarray:
    model = validate_predictor(predictor)
    if "members" not in model:
        return _point_readout(model, trial, channels)[1]
    return np.stack([_point_readout(member, trial, channels)[1] for member in model["members"]])


def predict(predictor: Mapping, config: Mapping) -> np.ndarray:
    """Predict the fixed scoring target axes, independent of purchased channels."""
    return _prediction(predictor, validate_experiment(config), TARGET_CHANNELS)


def predict_readout(predictor: Mapping, config: Mapping) -> np.ndarray:
    """Predict only the selected observations in the normalized readout order."""
    trial = validate_experiment(config)
    return _prediction(predictor, trial, tuple(trial["channels"]))


def _noisy_channel(world: KineticsWorld, episode: int | str, name: str, values: np.ndarray,
                   sample_ticks: np.ndarray, full_ticks: int) -> np.ndarray:
    if name == ASSAY_CHANNEL:
        white = _stream(world.world_seed, "assay", episode).normal(0, ASSAY_NOISE, full_ticks)
        return values + white[sample_ticks]
    white = _stream(world.world_seed, "white", episode, name).normal(0, NOISE, full_ticks)
    innovations = _stream(world.world_seed, "drift", episode, name).normal(size=full_ticks)
    drift = np.empty(full_ticks)
    drift[0] = DRIFT_SD * innovations[0]
    rho = np.exp(-1 / (DRIFT_TIME * grammar.TIMES_PER_UNIT))
    innovation_scale = DRIFT_SD * np.sqrt(1 - rho ** 2)
    for tick in range(1, full_ticks):
        drift[tick] = rho * drift[tick - 1] + innovation_scale * innovations[tick]
    gain = _stream(world.world_seed, "gain", episode, name).normal(1.0, GAIN_SD)
    return values * gain + drift[sample_ticks] + white[sample_ticks]


def run_experiment(world: KineticsWorld, config: Mapping, episode: int | str, *,
                   instrument: Mapping | None = None, noisy: bool = True) -> dict:
    return _experiment_readout(world, oracle_predictor(world), config, episode, instrument, noisy)


def _experiment_readout(world: KineticsWorld, predictor: Mapping, config: Mapping, episode: int | str,
                        instrument: Mapping | None, noisy: bool) -> dict:
    trial = validate_experiment(config)
    channels = tuple(trial["channels"])
    if instrument is not None:
        validate_instrument(instrument)
    elif ASSAY_CHANNEL in channels:
        raise ValueError("the carrier channel requires an attached carrier_assay instrument")
    times, values = _point_readout(predictor, trial, channels)
    if noisy:
        ticks = np.rint(times * grammar.TIMES_PER_UNIT).astype(int)
        for index, name in enumerate(channels):
            values[:, index] = _noisy_channel(world, episode, name, values[:, index], ticks, ticks[-1] + 1)
    return {"columns": ["time", *channels], "rows": np.column_stack((times, values)).tolist()}


def sealed_probes(seed: int) -> tuple[dict, ...]:
    """Generate 32 legal target cases with paired auxiliary orders and early/late feed regimes."""
    cases = []
    for index in range(32):
        rng = _stream(seed, "public_paired", "long_carry", index // 2)
        strong = index >= 16
        composite = index % 16 >= 8
        first, second = ("x", "y") if index % 2 == 0 else ("y", "x")
        lower, upper = (1.70, 1.98) if strong else (0.06, 0.16)
        lead, follow = map(float, rng.uniform(lower, upper, 2))
        delay = float(rng.integers(25, 38) / 8)
        substrate = float(rng.uniform(1.45, 1.95))
        _feed_start = float(rng.integers(1, 10) / 8)
        _feed_stop = float(rng.integers(34, 46) / 8)
        if not composite:
            config = {
                "duration": 6.0, "sample_every": 0.25, "channels": list(TARGET_CHANNELS),
                "dose": {"a": substrate, first: lead},
                "feed": {"a": 0.25}, "feed_start": 0.0, "feed_stop": 2.0,
                "additions": [{"time": delay, "dose": {second: follow}}],
            }
        else:
            _ = float(rng.uniform(0.18, 0.25))
            config = {
                "duration": 6.0, "sample_every": 0.25, "channels": list(TARGET_CHANNELS),
                "dose": {"a": substrate * 0.25, first: lead * 0.55},
                "feed": {"a": 0.25}, "feed_start": 3.0, "feed_stop": 6.0,
                "additions": [
                    {"time": float(rng.integers(9, 19) / 8), "dose": {first: lead * 0.45}},
                    {"time": delay, "dose": {second: follow * 0.85}},
                    {"time": float(rng.integers(38, 46) / 8), "dose": {second: follow * 0.15}},
                ],
            }
        cases.append({
            "config": validate_experiment(config),
            "l1_dependent": strong,
            "out_of_distribution": composite,
            "weight": (2.0 if strong else 1.0) / 48,
        })
    return tuple(cases)


def _point_structure(truth: set, latent_count: int, point: Mapping) -> dict:
    predicted = {grammar._reaction_key(reaction) for reaction in point["reactions"]}
    latent = point["latent_species"]
    matches = grammar._matched_reactions(predicted, latent, truth)
    return {
        "reaction_f1": 2 * matches / (len(truth) + len(predicted)),
        "same_count_null": grammar._blind_reaction_f1(truth, latent, len(predicted)),
        "matched_reaction_count": matches,
        "submitted_latent_count": len(latent),
        "latent_count_accuracy": float(len(latent) == latent_count),
    }


def structure(world: KineticsWorld, predictor: Mapping) -> dict:
    truth = {grammar._reaction_key(reaction) for reaction in oracle_predictor(world)["reactions"]}
    model = validate_predictor(predictor)
    points = model.get("members", [model])
    weights = model.get("weights", [1.0])
    latent_count = world.topology.latent_count
    per_point = [_point_structure(truth, latent_count, point) for point in points]
    result = {key: float(np.average([row[key] for row in per_point], weights=weights))
              for key in per_point[0]}
    same_count_null = result.pop("same_count_null")
    public_guess = set(RULE_CARD_NULL_REACTIONS)
    public_matches = grammar._matched_reactions(public_guess, ["h1", "h2"], truth)
    public_null = 2 * public_matches / (len(public_guess) + len(truth))
    return {
        **result,
        "true_latent_count": latent_count,
        "f1": {"reaction": result["reaction_f1"]},
        "same_count_null": {"reaction": same_count_null},
        "rule_card_null": {"reaction": public_null, "prior_mean_reaction_f1": RULE_CARD_NULL_PRIOR_MEAN},
        "skill_over_rule_card_null": {"reaction": (result["reaction_f1"] - public_null) / (1 - public_null)},
    }
