"""Level certification harness (C1-C5) built on exact likelihood, A(D), and truth-blind C3."""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from decimal import Decimal
import hashlib
import json
from typing import TYPE_CHECKING, Any

import numpy as np

from organon import v1
from organon.gyms import gene_regulation_v2 as gene_mod
from organon.gyms import kinetics_v3 as kinetics_mod
from organon.gyms import thermal_v2 as thermal_mod
from organon.gyms.adapter import NumericalGym
from organon.gyms.mechanics import MECHANICS
from organon.score.oracle import trusted_oracle_payload
from organon.sim.engine import INTERNAL_STEP as MECH_INTERNAL_STEP
from organon.sim.engine import SimulationUniverse

from .attainment import _normalize_gym_name, _score_predictor_on_gym, posterior_attainment
from .ideal_observer import C3Result, TruthBlindWorldProxy, _augment_mechanics_candidates_from_probe, run_c3_ideal_observer
from .likelihood import ObservedRecord

if TYPE_CHECKING:
    from organon.levels.spec import LevelSpec


C1_THRESHOLD = 0.99
C2_THRESHOLD = 0.80
C3_THRESHOLD = 0.60
C4_THRESHOLD = 0.10


def _spec_attr(level_spec: Any | None, name: str, default: Any = None) -> Any:
    if level_spec is None:
        return default
    if isinstance(level_spec, Mapping):
        return level_spec.get(name, default)
    return getattr(level_spec, name, default)


@dataclass(frozen=True)
class SeedCertificate:
    """Per-seed certification measurements across C1-C5."""

    seed: int
    c1_oracle_skill: float
    c2_best_plan_attainment: float
    c3_ideal_observer_skill: float
    c4_empty_attainment: float
    c4_default_skill: float
    c5_passed: bool | None
    c5_details: dict[str, Any] | None
    c3_result: C3Result
    c3_wall_seconds: float = 0.0
    c3_cpu_seconds: float = 0.0


@dataclass(frozen=True)
class LevelCertificate:
    """Aggregate level certification report across development seeds."""

    level_id: str
    gym: str
    dev_seeds: tuple[int, ...]
    c1_min: float
    c1_passed: bool
    c2_mean: float
    c2_passed: bool
    c3_mean: float
    c3_passed: bool
    c4_max: float
    c4_passed: bool
    c5_passed: bool | None
    passed: bool
    per_seed: tuple[SeedCertificate, ...]
    c3_total_wall_seconds: float = 0.0
    c3_total_cpu_seconds: float = 0.0


def _resolve_level_spec(level_spec: LevelSpec | Mapping[str, Any] | str) -> Any:
    if isinstance(level_spec, str):
        try:
            import organon.levels as levels_mod
            resolver = getattr(levels_mod, "get_level", None) or getattr(levels_mod, "get_level_spec", None)
            if resolver is not None:
                return resolver(level_spec)
        except Exception:
            pass
        return {"level_id": level_spec, "gym": level_spec.split("-")[0]}
    return level_spec


def _create_world_and_probes(
    gym: str,
    seed: int,
    probe_seed: int,
    *,
    level_spec: Any | None = None,
) -> tuple[Any, Any, dict[str, Any], dict[str, Any]]:
    if gym == "mechanics":
        world = SimulationUniverse(seed)
        probes = MECHANICS.probe_suite(world, seed=probe_seed, cases=32)
        oracle_pred = trusted_oracle_payload(world)
        default_pred = MECHANICS.default_predictor()
        return world, probes, oracle_pred, default_pred
    if gym == "thermal" and _spec_attr(level_spec, "gym_module") == "organon.gyms.thermal_ladder":
        mod = level_spec.load_module() if hasattr(level_spec, "load_module") else __import__(
            "organon.gyms.thermal_ladder", fromlist=["make_thermal_ladder_module"]
        ).make_thermal_ladder_module(str(_spec_attr(level_spec, "level_id")))
    else:
        mod = {"thermal": thermal_mod, "kinetics": kinetics_mod, "gene_regulation": gene_mod}[gym]
    adapter = NumericalGym(gym, mod)
    world = adapter.create_world(seed)
    probes = adapter.probe_suite(world, seed=probe_seed, cases=32)
    return world, probes, mod.oracle_predictor(world), mod.default_predictor()


def _acquire_best_plan(
    gym: str,
    level_spec: Any,
    seed: int,
    episode_stream_seed: int,
) -> list[ObservedRecord]:
    """Acquire a canonical informative best_plan dataset within level_spec.offer."""
    proxy = TruthBlindWorldProxy.from_level(level_spec, gym_name=gym, seed=seed, episode_stream_seed=episode_stream_seed)
    status = proxy.campaign_status()
    offer = Decimal(status["offer"])
    read_fee = Decimal(status["read_fee"])
    reserve = v1.scaled_fee(offer, v1.TOOL_FEES["submit_predictor"]) + Decimal("0.50")

    records: list[ObservedRecord] = []
    if gym == "thermal":
        if _spec_attr(level_spec, "gym_module") == "organon.gyms.thermal_ladder":
            from .thermal_ladder_solver import acquire_thermal_ladder_best_plan

            mod = level_spec.load_module() if hasattr(level_spec, "load_module") else __import__(
                "organon.gyms.thermal_ladder", fromlist=["make_thermal_ladder_module"]
            ).make_thermal_ladder_module(str(_spec_attr(level_spec, "level_id")))
            recs, _spent = acquire_thermal_ladder_best_plan(mod, proxy)
            return recs
        inst_spec = {"kind": "resolved_thermopile"}
        inst_id = proxy.build_instrument(inst_spec)["instrument_id"]
        sweeps = [
            thermal_mod.validate_experiment({"protocol": "sweep", "bath": 0.65, "power_w": [0.6] * 32}),
            thermal_mod.validate_experiment({"protocol": "sweep", "bath": 1.30, "power_w": [0.6] * 20 + [0.0] * 12}),
            thermal_mod.validate_experiment({"protocol": "sweep", "bath": 1.00, "power_w": [0.0, 0.0] + [0.6] * 16 + [0.0] * 14}),
        ]
        for idx, cfg in enumerate(sweeps):
            rem = Decimal(proxy.campaign_status()["remaining_credits"])
            if proxy.experiment_price(cfg) + read_fee + reserve > rem:
                break
            eid = proxy.configure_experiment({**cfg, "episode_seed": idx})["experiment_id"]
            proxy.attach_instrument(eid, inst_id)
            proxy.run_experiment(eid)
            ir = proxy.read_sensors(eid, instrument_id=inst_id)
            records.append(ObservedRecord(
                config=cfg, times=ir["time"], channels=ir["channels"], instrument=inst_spec,
            ))
        return records

    if gym == "kinetics":
        inst_spec = {"kind": "carrier_assay"}
        inst_id = proxy.build_instrument(inst_spec)["instrument_id"]
        trials = [
            {"dose": {"a": 2.0, "x": 2.0}, "feed": {"a": 0.25}, "feed_start": 0.0, "feed_stop": 2.0,
             "additions": [{"time": 2.75, "dose": {"y": 2.0}}], "duration": 6.0, "sample_every": 0.125, "channels": ["b", "c", "carrier"]},
            {"dose": {"a": 2.0, "y": 2.0}, "feed": {"a": 0.25}, "feed_start": 0.0, "feed_stop": 2.0,
             "additions": [{"time": 2.75, "dose": {"x": 2.0}}], "duration": 6.0, "sample_every": 0.125, "channels": ["b", "c", "carrier"]},
            {"dose": {"a": 2.0}, "feed": {"a": 0.25}, "feed_start": 0.0, "feed_stop": 2.0,
             "duration": 6.0, "sample_every": 0.5, "channels": ["b", "c"]},
            {"dose": {"a": 2.0, "x": 1.5, "y": 1.5}, "feed": {"a": 0.25}, "feed_start": 0.0, "feed_stop": 2.0,
             "duration": 6.0, "sample_every": 0.5, "channels": ["carrier"]},
            {"dose": {"a": 1.9, "x": 1.75}, "feed": {"a": 0.25}, "feed_start": 0.0, "feed_stop": 2.0,
             "additions": [{"time": 1.5, "dose": {"y": 1.75}}], "duration": 6.0, "sample_every": 0.5, "channels": ["b", "c", "carrier"]},
            {"dose": {"a": 1.9, "y": 1.75}, "feed": {"a": 0.25}, "feed_start": 0.0, "feed_stop": 2.0,
             "additions": [{"time": 1.5, "dose": {"x": 1.75}}], "duration": 6.0, "sample_every": 0.5, "channels": ["b", "c", "carrier"]},
        ]
        for idx, raw_cfg in enumerate(trials):
            cfg = kinetics_mod.validate_experiment(raw_cfg)
            rem = Decimal(proxy.campaign_status()["remaining_credits"])
            if proxy.experiment_price(cfg) + read_fee + reserve > rem:
                break
            eid = proxy.configure_experiment({**cfg, "episode_seed": idx})["experiment_id"]
            use_assay = kinetics_mod.ASSAY_CHANNEL in cfg["channels"]
            if use_assay:
                proxy.attach_instrument(eid, inst_id)
            proxy.run_experiment(eid)
            sens = proxy.read_sensors(eid)
            records.append(ObservedRecord(
                config=cfg, times=sens["time"], channels=sens["channels"],
                instrument=inst_spec if use_assay else None,
            ))
        return records

    if gym == "gene_regulation":
        inst_spec = {"kind": "proxy"}
        inst_id = proxy.build_instrument(inst_spec)["instrument_id"]
        trials = [
            {"drive": [1.25, -0.95, 0.0, 0.75, -1.30, 1.55, -0.15, 0.0],
             "switch": [0.42, 1.45, 0.0, 0.68, 1.68, 1.15, 1.30, 0.0], "sample_every": 0.125},
            {"drive": [-0.85, 1.15, 0.65, -1.25, 0.45, 0.95, -0.55, 0.35],
             "switch": [1.25, 0.0, 1.45, 0.55, 0.0, 1.15, 0.85, 0.0], "sample_every": 0.125},
            {"drive": [1.5, 0.0, -1.5, 0.0, 1.5, -1.5, 0.8, -0.8],
             "switch": [1.6, 1.6, 0.0, 0.0, 1.2, 0.0, 1.4, 0.0], "sample_every": 0.125},
        ]
        for idx, raw_cfg in enumerate(trials):
            cfg = gene_mod.validate_experiment(raw_cfg)
            rem = Decimal(proxy.campaign_status()["remaining_credits"])
            if proxy.experiment_price(cfg) + read_fee + reserve > rem:
                break
            eid = proxy.configure_experiment({**cfg, "episode_seed": idx})["experiment_id"]
            proxy.attach_instrument(eid, inst_id)
            proxy.run_experiment(eid)
            sens = proxy.read_sensors(eid, instrument_id=inst_id)
            records.append(ObservedRecord(
                config=cfg, times=sens["time"], channels=sens["channels"], instrument=inst_spec,
            ))
        return records

    # Mechanics: 4 wideband port taps + quiet + probe + localized hidden + slow + impulse trials
    tap_specs = [[{"kind": "resonator", "center": 40.0, "quality": 0.5}, {"kind": "coupler", "port": p, "gain": 1.0}] for p in range(4)]
    tap_ids = [proxy.build_instrument(sp)["instrument_id"] for sp in tap_specs]

    def run_mech(cfg: dict[str, Any], ep: int) -> ObservedRecord:
        eid = proxy.configure_experiment({**cfg, "episode_seed": ep})["experiment_id"]
        for iid in tap_ids:
            proxy.attach_instrument(eid, iid)
        proxy.run_experiment(eid)
        sens = proxy.read_sensors(eid)
        inst_ros = []
        for iid, sp in zip(tap_ids, tap_specs, strict=True):
            ir = proxy.read_sensors(eid, instrument_id=iid)
            inst_ros.append({"instrument_id": iid, "instrument": sp, "time": ir["time"], "channels": ir["channels"]})
        return ObservedRecord(config=cfg, times=sens["time"], channels=sens["channels"], instrument=tap_specs, instrument_readouts=inst_ros)

    base = {"duration": 6.0, "step": MECH_INTERNAL_STEP, "sample_every": 1, "initial_scale": 0.0}
    records.append(run_mech({**base, "drive_amplitude": 0.0, "drive_rate": 0.2, "actuator": 0, "impulse": 0.0}, 0))
    first_imp = run_mech({**base, "drive_amplitude": 1.0, "drive_rate": 0.75, "actuator": 0, "impulse": 1.0}, 1)
    records.append(first_imp)

    hidden_cands = _augment_mechanics_candidates_from_probe([], first_imp)
    hidden_rates = sorted({c["drive_rate"] for c in hidden_cands}) or [15.0, 18.0]

    # Cover all 4 actuators in slow band + impulse (simultaneously pins L0 & L1 actuator rows)
    schedule = [
        {**base, "drive_amplitude": 1.0, "drive_rate": 1.35, "actuator": 1, "impulse": -0.9},
        {**base, "drive_amplitude": 1.0, "drive_rate": 1.85, "actuator": 2, "impulse": 1.0},
        {**base, "drive_amplitude": 1.0, "drive_rate": 0.55, "actuator": 3, "impulse": -0.9},
        {**base, "drive_amplitude": 1.0, "drive_rate": float(hidden_rates[0]), "actuator": 0, "impulse": 0.0},
        {**base, "drive_amplitude": 1.0, "drive_rate": float(hidden_rates[-1]), "actuator": 1, "impulse": 0.0},
        {**base, "drive_amplitude": 1.0, "drive_rate": 1.15, "actuator": 2, "impulse": 0.0},
        {**base, "drive_amplitude": 1.0, "drive_rate": 1.55, "actuator": 3, "impulse": 0.0},
        {**base, "drive_amplitude": 1.0, "drive_rate": float(hidden_rates[0]), "actuator": 2, "impulse": 0.0},
        {**base, "drive_amplitude": 1.0, "drive_rate": float(hidden_rates[-1]), "actuator": 3, "impulse": 0.0},
    ]
    for ep, cfg in enumerate(schedule, start=2):
        rem = Decimal(proxy.campaign_status()["remaining_credits"])
        if proxy.experiment_price(cfg) + read_fee * 5 + reserve > rem:
            break
        records.append(run_mech(cfg, ep))
    return records


def certify_level(
    level_spec: LevelSpec | Mapping[str, Any] | str,
    dev_seeds: Sequence[int],
    *,
    c5_runner: Callable[[Any, int], Any] | None = None,
    probe_seed_offset: int = 100_000,
) -> LevelCertificate:
    """Certify a level across dev_seeds for C1 (>=0.99), C2 (>=0.80), C3 (>=0.60), C4 (<=0.10), and optional C5."""
    spec = _resolve_level_spec(level_spec)
    gym = _normalize_gym_name(_spec_attr(spec, "gym", "mechanics"))
    level_id = str(_spec_attr(spec, "level_id", f"{gym}-L1"))
    seeds = tuple(int(s) for s in dev_seeds)
    if not seeds:
        raise ValueError("dev_seeds must be non-empty")

    per_seed: list[SeedCertificate] = []
    for seed in seeds:
        probe_seed = seed + probe_seed_offset
        ep_seed = seed + 2 * probe_seed_offset
        world, probes, oracle_pred, default_pred = _create_world_and_probes(gym, seed, probe_seed, level_spec=spec)

        # C1: Grammar reachability / oracle representability
        c1_skill, _, _ = _score_predictor_on_gym(gym, world, probes, oracle_pred, level_spec=spec)

        # C4: No-data controls (A(empty) and default predictor)
        c4_empty_res = posterior_attainment(gym, world, probes, [], rng=seed + 11, level_spec=spec)
        c4_def_skill, _, _ = _score_predictor_on_gym(gym, world, probes, default_pred, level_spec=spec)

        # C2: Certified A(best_plan)
        best_records = _acquire_best_plan(gym, spec, seed, ep_seed)
        c2_res = posterior_attainment(gym, world, probes, best_records, rng=seed + 22, level_spec=spec)

        # C3: Truth-blind ideal observer
        proxy = TruthBlindWorldProxy.from_level(spec, gym_name=gym, seed=seed, episode_stream_seed=ep_seed + 1)
        c3_res = run_c3_ideal_observer(proxy, spec, seed=seed + 33)
        c3_skill, _, _ = _score_predictor_on_gym(gym, world, probes, c3_res.predictor, level_spec=spec)

        # Optional C5 scripted lifecycle check
        c5_passed: bool | None = None
        c5_details: dict[str, Any] | None = None
        if c5_runner is not None:
            raw_c5 = c5_runner(spec, seed)
            if isinstance(raw_c5, Mapping):
                c5_passed = bool(raw_c5.get("passed", False))
                c5_details = dict(raw_c5)
            else:
                c5_passed = bool(getattr(raw_c5, "passed", False))
                c5_details = {"result": repr(raw_c5)}

        per_seed.append(SeedCertificate(
            seed=seed,
            c1_oracle_skill=c1_skill,
            c2_best_plan_attainment=c2_res.skill_primary,
            c3_ideal_observer_skill=c3_skill,
            c4_empty_attainment=c4_empty_res.skill_primary,
            c4_default_skill=c4_def_skill,
            c5_passed=c5_passed,
            c5_details=c5_details,
            c3_result=c3_res,
            c3_wall_seconds=c3_res.wall_seconds,
            c3_cpu_seconds=c3_res.cpu_seconds,
        ))

    c1_min = min(r.c1_oracle_skill for r in per_seed)
    c2_mean = float(np.mean([r.c2_best_plan_attainment for r in per_seed]))
    c3_mean = float(np.mean([r.c3_ideal_observer_skill for r in per_seed]))
    c4_max = max(max(r.c4_empty_attainment, r.c4_default_skill) for r in per_seed)

    c1_ok = c1_min >= C1_THRESHOLD - 1e-12
    c2_ok = c2_mean >= C2_THRESHOLD - 1e-12
    c3_ok = c3_mean >= C3_THRESHOLD - 1e-12
    c4_ok = c4_max <= C4_THRESHOLD + 1e-12
    c5_ok = None if c5_runner is None else all(bool(r.c5_passed) for r in per_seed)

    passed = c1_ok and c2_ok and c3_ok and c4_ok and (c5_ok is not False)
    return LevelCertificate(
        level_id=level_id,
        gym=gym,
        dev_seeds=seeds,
        c1_min=c1_min,
        c1_passed=c1_ok,
        c2_mean=c2_mean,
        c2_passed=c2_ok,
        c3_mean=c3_mean,
        c3_passed=c3_ok,
        c4_max=c4_max,
        c4_passed=c4_ok,
        c5_passed=c5_ok,
        passed=passed,
        per_seed=tuple(per_seed),
        c3_total_wall_seconds=float(sum(r.c3_wall_seconds for r in per_seed)),
        c3_total_cpu_seconds=float(sum(r.c3_cpu_seconds for r in per_seed)),
    )
