"""Shared V1 boundary for trusted numerical gyms.

A gym supplies public schemas and pure numerical functions. This adapter owns
identities, episode separation, readout validation, and the common CRPS path.
It is used only by trusted code and never placed in the compute workspace.
"""
from __future__ import annotations

from collections.abc import Mapping, Sequence
from contextlib import nullcontext
from copy import deepcopy
from dataclasses import dataclass
from decimal import Decimal
import hashlib
import hmac
import inspect
import json
from types import ModuleType
from typing import Any

import numpy as np

from organon import v1
from organon.containment import generator_fingerprint
from organon.labos import PredictorDSLError
from organon.leak_audit import assert_agent_visible_safe
from organon.score.ensemble import fit_constant_reference, mean_skill, score_ensemble_trajectories


PROBE_WEIGHT_DISCLOSURES = {
    "thermal-o008-v1": "All thirty-two trials have equal weight.",
    "thermal-o008-v2": "All thirty-two trials have equal weight.",
    "thermal-o008-v3": "All thirty-two trials have equal weight.",
    "o008-kinetics-1": "All thirty-two trials have equal weight.",
    "o008-kinetics-2": "Sixteen trials with larger auxiliary inputs have weight 2; the other sixteen have weight 1.",
    "o008-kinetics-3": "Sixteen trials with larger auxiliary inputs have weight 2; the other sixteen have weight 1.",
    "o008-kinetics-3-product-return": "Sixteen trials with larger auxiliary inputs have weight 2; the other sixteen have weight 1.",
    "o008-kinetics-4-revd-v2": "Sixteen trials with larger auxiliary inputs have weight 2; the other sixteen have weight 1.",
    "o008-gene-regulation-1": "Sixteen trials with an active switch have weight 2; the other sixteen have weight 1.",
    "o008-gene-regulation-2": "Sixteen trials with an active switch have weight 2; the other sixteen have weight 1.",
}


def _encoded(value) -> bytes:
    return json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()


@dataclass(frozen=True)
class GymProbe:
    config: dict
    targets: np.ndarray
    weight: float
    l1_dependent: bool
    out_of_distribution: bool
    stride: int = 1
    observed_channels: tuple[str, ...] = ()
    instrument: dict | None = None


@dataclass(frozen=True)
class GymProbeSuite:
    cases: tuple[GymProbe, ...]
    target_count: int
    seed: int


class DomainSimulator:
    """Trusted stateful adapter with the same receipts as the Mechanics simulator."""

    def __init__(self, gym, world_seed: int, episode_stream_seed: int, identifier_key: bytes):
        if type(identifier_key) is not bytes or len(identifier_key) != 32 or type(episode_stream_seed) is not int:
            raise ValueError("a gym draw requires a private episode stream and identifier key")
        self._gym = gym
        self._world = gym.create_world(world_seed)
        self._stream = episode_stream_seed
        self._key = identifier_key
        self._configs = {}
        self._instruments = {}
        self._attachments = {}
        self._replies = {}
        self._readouts = {}

    def _identity(self, prefix, value):
        return prefix + "-" + hmac.new(self._key, _encoded([self._gym.name, prefix, value]), "sha256").hexdigest()[:32]

    def configure_experiment(self, config):
        config = self._gym.experiment_config(config)
        identifier = self._identity("exp", config)
        self._configs.setdefault(identifier, config)
        self._attachments.setdefault(identifier, [])
        return {"experiment_id": identifier}

    def build_instrument(self, components):
        instrument, = components
        instrument = self._gym.module.validate_instrument(instrument)
        identifier = self._identity("ins", instrument)
        self._instruments.setdefault(identifier, instrument)
        return {"instrument_id": identifier}

    def attach_instrument(self, experiment_id, instrument_id):
        if experiment_id in self._replies or instrument_id not in self._instruments:
            raise ValueError("an available instrument may be attached to a configured trial")
        attachments = self._attachments[experiment_id]
        if instrument_id not in attachments:
            attachments.append(instrument_id)
        return {"experiment_id": experiment_id, "instrument_id": instrument_id}

    def run(self, experiment_id):
        if experiment_id in self._replies:
            return deepcopy(self._replies[experiment_id])
        config = dict(self._configs[experiment_id])
        config.pop("episode_seed")
        outputs = []
        attachments = self._attachments[experiment_id]
        combined = bool(self._gym.measurement_channels)
        readout_ids = (None,) if combined else (None, *attachments)
        attached_instruments = tuple(self._instruments[aid] for aid in attachments)
        run_fn = self._gym.module.run_experiment
        run_params = inspect.signature(run_fn).parameters
        has_instruments_param = "instruments" in run_params
        has_instrument_param = "instrument" in run_params
        has_var_kw = any(p.kind is inspect.Parameter.VAR_KEYWORD for p in run_params.values())
        for instrument_id in readout_ids:
            # Use a fresh deterministic episode for every configuration while
            # keeping the private stream out of identifiers and public receipts.
            seed = int.from_bytes(hmac.digest(self._key, _encoded([self._stream, experiment_id]), "sha256")[:8], "big")
            if combined and (has_instruments_param or has_var_kw) and (
                len(attached_instruments) != 1 or not has_instrument_param
            ):
                if has_instruments_param:
                    readout = run_fn(self._world, config, seed, instruments=attached_instruments, noisy=True)
                else:
                    readout = run_fn(
                        self._world, config, seed,
                        instrument=attached_instruments[0] if attached_instruments else None,
                        instruments=attached_instruments,
                        noisy=True,
                    )
            elif not has_instrument_param and has_instruments_param:
                one = (
                    (attached_instruments[0],)
                    if combined and attached_instruments
                    else ((self._instruments[instrument_id],) if instrument_id is not None else ())
                )
                readout = run_fn(self._world, config, seed, instruments=one, noisy=True)
            else:
                attached_id = attachments[0] if combined and attachments else instrument_id
                instrument = self._instruments.get(attached_id)
                readout = run_fn(self._world, config, seed, instrument=instrument, noisy=True)
            columns, rows = self._gym.checked_readout(
                readout, expected_channels=tuple(config["channels"]) if combined else None,
            )
            self._readouts[(experiment_id, instrument_id)] = (columns, rows)
            digest = hashlib.sha256(_encoded(readout)).hexdigest()
            summary = {"samples": len(rows), "channels": len(columns) - 1, "digest": digest}
            if instrument_id is None:
                reply = {"experiment_id": experiment_id, **summary}
            else:
                outputs.append({"instrument_id": instrument_id, **summary})
        reply["instruments"] = outputs
        self._replies[experiment_id] = reply
        return deepcopy(reply)

    def read_sensors(self, experiment_id, *, start=0, stop=None, stride=1, instrument_id=None):
        columns, rows = self._readouts[(experiment_id, instrument_id)]
        section = rows[start:stop:stride]
        return {"time": section[:, 0].tolist(), "channels": {
            name: section[:, column].tolist() for column, name in enumerate(columns[1:], 1)}}


class NumericalGym:
    """Adapt a pure numerical module to the shared research campaign interface."""

    fingerprint = staticmethod(generator_fingerprint)

    def __init__(self, name: str, module: ModuleType):
        self.name = name
        self.module = module
        catalog = module.catalog()
        self.version = catalog.get("version") or module.VERSION
        self.public_id = v1.GYM_IDS[catalog.get("domain", name)]
        self.catalog = {**catalog, "version": self.public_id}
        assert_agent_visible_safe(self.catalog)
        self.outputs = tuple(self.catalog["sensor_names"])
        self.measurement_channels = tuple(self.catalog.get("measurement_channels", ()))

    def create_world(self, seed):
        return self.module.generate_world(seed)

    def default_predictor(self):
        return self.module.default_predictor()

    def experiment_config(self, arguments):
        fields = dict(arguments)
        episode = fields.pop("episode_seed", 0)
        if type(episode) is not int or not 0 <= episode < 2**63:
            raise ValueError("episode_seed must be an integer from 0 to 9223372036854775807")
        return {**self.module.validate_experiment(fields), "episode_seed": episode}

    def simulator(self, seed, *, episode_stream_seed, identifier_key, **_):
        return nullcontext(DomainSimulator(self, seed, episode_stream_seed, identifier_key))

    def parse_predictor(self, payload):
        try:
            encoded = _encoded(payload)
            if len(encoded) > 131072:
                raise ValueError("predictor exceeds the 131072 UTF-8 byte allowance")
            self.module.validate_predictor(payload)
            return encoded.decode()
        except (TypeError, ValueError, OverflowError) as exc:
            raise PredictorDSLError(str(exc)) from exc

    def numeric_identity(self, payload):
        return _encoded(self.module.validate_predictor(payload))

    def purchase_credits(self, config, *, attached=False, instruments=()):
        raw_specs = tuple(instruments)
        if not raw_specs and not isinstance(attached, bool) and isinstance(attached, Sequence):
            raw_specs = tuple(attached)
        unwrapped_specs: list[Any] = []
        for spec in raw_specs:
            if (
                isinstance(spec, Mapping)
                and "kind" not in spec
                and isinstance(spec.get("components"), Sequence)
                and not isinstance(spec.get("components"), (str, bytes))
            ):
                unwrapped_specs.extend(spec["components"])
            else:
                unwrapped_specs.append(spec)
        attached_specs = tuple(unwrapped_specs)
        is_attached = bool(attached_specs) if attached_specs else bool(attached)
        required = set(self.catalog.get("instrument_required_channels", ()))
        if not is_attached and required.intersection(config.get("channels", ())):
            raise ValueError("the selected measurement requires an attached instrument")
        channel_reqs = self.catalog.get("instrument_channel_requirements", {})
        if channel_reqs and attached_specs:
            attached_kinds = {
                spec.get("kind") if isinstance(spec, Mapping) else spec
                for spec in attached_specs
            }
            for channel in config.get("channels", ()):
                needed = channel_reqs.get(channel)
                if needed is not None and needed not in attached_kinds:
                    raise ValueError(f"channel {channel!r} requires attached instrument kind {needed!r}")
        fn = getattr(self.module, "experiment_purchase_credits", None)
        if not callable(fn):
            return None
        clean_config = {k: v for k, v in config.items() if k != "episode_seed"}
        params = inspect.signature(fn).parameters
        has_var_kw = any(p.kind is inspect.Parameter.VAR_KEYWORD for p in params.values())
        kwargs: dict[str, Any] = {}
        if "instruments" in params or has_var_kw:
            kwargs["instruments"] = attached_specs
        if "attached" in params or has_var_kw:
            kwargs["attached"] = is_attached
        return fn(clean_config, **kwargs)

    def instrument_purchase_credits(self, components):
        fn = getattr(self.module, "instrument_purchase_credits", None)
        if not callable(fn):
            return None
        arg = components[0] if len(components) == 1 else tuple(components)
        return fn(arg)

    def checked_readout(self, readout, *, expected_channels=None):
        columns = tuple(readout["columns"])
        data = np.asarray(readout["rows"], dtype=float)
        if (columns[:1] != ("time",) or len(columns) != len(set(columns))
                or (columns[1:] != expected_channels if expected_channels is not None
                    else not set(self.outputs).issubset(columns[1:])) or len(columns) > 33
                or data.ndim != 2 or data.shape[1] != len(columns) or not 2 <= len(data) <= 100_000
                or not np.isfinite(data).all() or np.any(np.diff(data[:, 0]) <= 0)):
            raise ValueError("invalid numerical gym readout")
        return columns, data

    def probe_suite(self, world, *, seed, cases, **_):
        definitions = self.module.sealed_probes(seed)
        if len(definitions) != cases or cases != 32:
            raise ValueError("every qualified gym requires 32 sealed cases")
        probes = []
        for index, case in enumerate(definitions):
            if self.name == "thermal" and "config" not in case:
                case = {"config": case, "weight": 1., "l1_dependent": True,
                        "out_of_distribution": index >= 16}
            config = case["config"]
            instrument = case.get("instrument")
            kwargs = {"instrument": instrument} if instrument is not None else {}
            columns, data = self.checked_readout(self.module.run_experiment(world, config, index, noisy=False, **kwargs))
            weight = case["weight"]
            if type(weight) not in (int, float) or weight <= 0 or not np.isfinite(weight):
                raise ValueError("invalid sealed case weight")
            targets = data[:, [columns.index(name) for name in self.outputs]]
            probes.append(GymProbe(
                config, targets, weight, case["l1_dependent"], case["out_of_distribution"],
                instrument=instrument,
            ))
        return GymProbeSuite(tuple(probes), len(self.outputs), seed)

    @staticmethod
    def reference(suite):
        return fit_constant_reference([c.targets for c in suite.cases], [c.weight for c in suite.cases],
                                      suite.seed, location_bounds="observed_range")

    def predict_score(self, predictor, suite, reference):
        payload = json.loads(predictor)
        canonical = self.module.validate_predictor(payload)
        weights = canonical.get("weights", [1.0])
        observed = suite.cases[0].observed_channels
        spreads = canonical.get("spreads", np.zeros((len(weights), len(self.outputs))))
        if observed:
            spreads = [[member[self.outputs.index(channel)] if channel in self.outputs else 0.0
                        for channel in observed] for member in spreads]
        predict = self.module.predict_readout if observed else self.module.predict
        predictions = []
        for case in suite.cases:
            try:
                kwargs = {"instrument": case.instrument} if case.instrument is not None else {}
                trajectories = np.asarray(predict(payload, case.config, **kwargs), dtype=float)
            except (ArithmeticError, ValueError):
                predictions.append(None)
                continue
            if trajectories.ndim == 2:
                trajectories = trajectories[None, :, :]
            predictions.append(trajectories[:, ::case.stride, :])
        member_schema = self.catalog["predictor_schema"].get("properties", {}).get("members", {})
        return score_ensemble_trajectories(
            suite, predictions, spreads, weights, reference, max_members=member_schema.get("maxItems", 8),
        )

    def public_score(self, predictor, records):
        groups = {}
        inert = self.catalog.get("inert_channels", ())
        for row in records:
            observed = row["columns"] if self.measurement_channels else ()
            config = {key: value for key, value in row["config"].items() if key != "episode_seed"}
            targets = np.asarray(row["targets"], dtype=float)
            if observed and inert:
                indices = [index for index, channel in enumerate(observed) if channel not in inert]
                if not indices:
                    continue
                observed = tuple(observed[index] for index in indices)
                targets = targets[:, indices]
                config["channels"] = list(observed)
            case = GymProbe(config, targets, 1., False, False, row["stride"], observed)
            groups.setdefault(observed, []).append(case)
        results = [self._public_group(predictor, cases, len(columns or self.outputs))
                   for columns, cases in groups.items()]
        if not results:
            return {"skill_primary": None, "skill_raw": None, "normalized_mse": None, "divergence_count": 0}
        if len(results) == 1:
            return results[0]
        weights = [len(cases) for cases in groups.values()]
        totals = {field: None if any(result[field] is None for result in results)
                  else mean_skill([result[field] for result in results], weights)
                  for field in ("skill_primary", "skill_raw", "normalized_mse")}
        return {**totals, "divergence_count": sum(result["divergence_count"] for result in results)}

    def _public_group(self, predictor, cases, target_count):
        suite = GymProbeSuite(tuple(cases), target_count, 0)
        try:
            reference = self.reference(suite)
        except ValueError:
            return {"skill_primary": None, "skill_raw": None, "normalized_mse": None, "divergence_count": 0}
        return self.predict_score(predictor, suite, reference)

    def stratum(self, world):
        return getattr(world, "difficulty_stratum", "unassigned")

    @staticmethod
    def grammar_reachability(world, suite):
        return None  # Tracked in each gym's separately audited CPU qualification.

    def reference_ladder(self, world, suite):
        predictor = self.parse_predictor(self.module.oracle_predictor(world))
        oracle = self.predict_score(predictor, suite, self.reference(suite))
        return {"dynamics_free_null": 0.0, "grammar_oracle_raw_skill": oracle["skill_raw"]}

    def structure(self, world, predictor, score, **_):
        del score
        result = self.module.structure(world, predictor)
        scores = tuple(result["f1"].values())
        return {"member_weighted_structure": result, "structural_attainment": sum(scores) / len(scores),
                "profile": self.name}

    def charter(self, mechanics_card, offer, *, level_spec=None):
        common, rest = mechanics_card.split("## Submission format", 1)
        _, stops = rest.split("## Stops and final submission", 1)
        lifecycle, scoring = stops.split("## Scoring", 1)
        _, shared_scoring = scoring.split("Targets are noise-free.", 1)
        shared_scoring = v1.replace_rule_fact(
            shared_scoring, "Sixteen latent-regime trials have weight 2; the other sixteen have weight 1.",
            self.catalog.get("probe_weight_disclosure") or PROBE_WEIGHT_DISCLOSURES[self.version],
        )
        shared_scoring = v1.replace_rule_fact(
            shared_scoring,
            "A submitted ensemble is a mixture of trajectories with the declared Gaussian spreads; zero spread is a point mass.",
            "A point forecast is a point mass. Where the submission format allows an ensemble, it is a mixture of member forecasts.",
        )
        rendered_common = (
            v1.disclose_lab_offer(common, offer)
            if level_spec is None or level_spec.is_l1
            else v1.render_charter(common, offer=offer, level_spec=level_spec)
        )
        return (rendered_common
                + "## Domain and submission format\n\n" + self.catalog["rule_card"]
                + (("\n\n" + self.catalog["experiment_tariff"]) if self.measurement_channels else "")
                + "\n\nThe submission is finite JSON of at most 131072 UTF-8 bytes. "
                "Validation reports the first schema error without scoring or changing the standing submission.\n\n"
                + "## Stops and final submission" + lifecycle + "## Scoring\n\n"
                + "The sealed panel has 32 trials. Targets are noise-free."
                + v1.replace_rule_fact(shared_scoring, "Let B = 383,", f"Let B = {offer},"))

    def tools(self, tools, *, lab_offer: Decimal = v1.LAB_OFFER, level_spec=None):
        tools = deepcopy(tools)
        prices = v1.prices(lab_offer)
        for item in tools:
            function = item["function"]
            name = function["name"]
            if name == "configure_experiment":
                function["parameters"]["properties"] = {**self.catalog["experiment_fields"],
                    "episode_seed": {"type": "integer", "minimum": 0, "maximum": 2**63 - 1, "default": 0}}
                function["description"] = (
                    "Configure a trial. Identical complete configurations, including defaults, return the same "
                    "experiment_id and preserve its state. A different episode_seed identifies a distinct trial. "
                    "Price: 0 credits. Valid ranges are in the parameter schema. Return: JSON with experiment_id, "
                    "status and complete configuration. Interface-only example: {}."
                )
            elif name == "run_experiment":
                if self.measurement_channels:
                    tariff_text = self.catalog["experiment_tariff"]
                    if level_spec is not None and not level_spec.is_l1 and (
                        level_spec.experiment_price != Decimal("20") or level_spec.per_experiment_prices
                    ):
                        extra = f" Base price: {level_spec.experiment_price} credits."
                        if level_spec.per_experiment_prices:
                            opts = ", ".join(f"{k}: {v}" for k, v in sorted(level_spec.per_experiment_prices.items()))
                            extra += f" Per-option tariffs: {opts}."
                        tariff_text = f"{tariff_text}{extra}"
                    function["description"] = (
                        "Run the configured measurement plan and write one combined CSV for its selected channels. "
                        "An instrument required by a selected channel must be attached before the run. "
                        + tariff_text + " Repeating a completed run reuses the receipt. "
                        'Interface-only example: {"experiment_id":"exp-example"}.'
                    )
                elif level_spec is not None and not level_spec.is_l1 and (
                    level_spec.experiment_price != Decimal("20") or level_spec.per_experiment_prices
                ):
                    if level_spec.experiment_price != Decimal("20"):
                        function["description"] = function["description"].replace(
                            "Price: 20 lab credits",
                            f"Price: {level_spec.experiment_price} lab credits",
                            1,
                        )
                    if level_spec.per_experiment_prices:
                        opts = ", ".join(f"{k}: {v}" for k, v in sorted(level_spec.per_experiment_prices.items()))
                        function["description"] += f" Per-option tariffs: {opts}."
            elif name == "build_instrument":
                function["parameters"] = {"type": "object", "properties": self.catalog["instrument_fields"],
                                          "additionalProperties": False}
                if self.version in {"o008-kinetics-1", "o008-kinetics-2"} or self.measurement_channels:
                    function["parameters"]["required"] = list(self.catalog.get("instrument_required_fields", ("kind",)))
                example = {key: field.get("default", field.get("enum", [None])[0])
                           for key, field in self.catalog["instrument_fields"].items()
                           if "default" in field or "enum" in field}
                ins_price = "50" if level_spec is None or level_spec.is_l1 else str(level_spec.instrument_price)
                ins_tariff = ""
                if level_spec is not None and not level_spec.is_l1 and level_spec.per_instrument_prices:
                    opts = ", ".join(f"{k}: {v}" for k, v in sorted(level_spec.per_instrument_prices.items()))
                    ins_tariff = f" Per-kind tariffs: {opts}."
                function["description"] = (
                    "Build an instrument. Identical configurations reuse the purchase. "
                    f"Price: {ins_price} credits.{ins_tariff} Return: JSON with instrument_id and status. "
                    "Valid ranges are in the parameter schema. Interface-only example (illustrative identifiers and values): "
                    + _encoded(self.module.validate_instrument(example)).decode() + ".")
            elif name in ("submit_predictor", "validate_predictor"):
                function["parameters"] = deepcopy(self.catalog["predictor_schema"])
                function["description"] = (
                    "Validate the predictor format without changing the standing submission. Price: 0 credits. "
                    "Return: JSON with valid, template, outputs and member_count."
                    if name == "validate_predictor" else
                    f"Submit a predictor as the standing model. Price: {prices['submit_predictor']} credits during research, zero in the final window. "
                    "Return: JSON with accepted, template, outputs, member_count, version and source.")
                function["description"] += (" Valid ranges are in the parameter schema. "
                    "Interface-only example (illustrative identifiers and values): " + _encoded(self.default_predictor()).decode() + ".")
            elif name == "score_predictor":
                function["parameters"]["properties"]["predictor"] = deepcopy(self.catalog["predictor_schema"])
                observed = "selected channels" if self.measurement_channels else "ordinary readout"
                function["description"] = (
                    f"Score a candidate on the {observed} of one to eight distinct completed trials purchased "
                    f"in this draw. An omitted predictor uses the standing submission. Price: {prices['score_predictor']} credits. "
                    "Returns aggregate skill_primary (per-record floored at -1), skill_raw, mean_normalized_mse "
                    "and divergence_count on those records. "
                    "Valid ranges are in the parameter schema. Interface-only example: "
                    '{"experiment_ids":["exp-example"],"max_samples":16}.'
                )
            elif name == "register_prediction":
                function["description"] = (function["description"].replace('"c0"', json.dumps(self.outputs[0]))
                                           .replace("in Hz", "in inverse trial time units"))
        return tools
