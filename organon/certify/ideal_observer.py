"""Structurally truth-blind C3 Bayesian Optimal Experimental Design (BOED) ideal observer."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from copy import deepcopy
from dataclasses import dataclass
from decimal import Decimal
import hashlib
import json
import math
import time
from typing import TYPE_CHECKING, Any

import numpy as np

from organon import v1
from organon.gyms import gene_regulation_v2 as gene_mod
from organon.gyms import kinetics_v3 as kinetics_mod
from organon.gyms import thermal_v2 as thermal_mod
from organon.gyms.adapter import NumericalGym
from organon.sim.engine import INTERNAL_STEP as MECH_INTERNAL_STEP
from organon.sim.engine import SimulationUniverse

from .attainment import _normalize_gym_name, fit_posterior_predictor
from .likelihood import (
    GeneExactLikelihood,
    KineticsExactLikelihood,
    MechanicsExactLikelihood,
    ObservedRecord,
    ThermalExactLikelihood,
    _mechanics_params_dict,
    _simulate_mechanics_batch,
    ar1_2obs_gram,
    ar1_kalman_gram_and_quad,
    make_likelihood_model,
)

if TYPE_CHECKING:
    from organon.levels.spec import LevelSpec


_DEFAULT_L1_OFFERS = {
    "mechanics": Decimal("383"),
    "thermal": Decimal("102"),
    "gene_regulation": Decimal("113"),
    "kinetics": Decimal("260"),
}


def _spec_attr(level_spec: Any | None, name: str, default: Any = None) -> Any:
    if level_spec is None:
        return default
    if isinstance(level_spec, Mapping):
        return level_spec.get(name, default)
    return getattr(level_spec, name, default)


def _as_decimal(value: Any, default: Decimal) -> Decimal:
    if value is None:
        return default
    return value if isinstance(value, Decimal) else Decimal(str(value))


def _canonical_json(value: Any) -> str:
    return json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False)


class TruthBlindWorldProxy:
    """Simulator-only proxy exposing zero world truth, zero probes, and zero secret seeds.

    All underlying simulator references are captured inside closures so attribute or
    __dict__ inspection of the proxy cannot reach world parameters or probe targets.
    """

    def __init__(
        self,
        simulator: Any,
        *,
        gym_name: str,
        catalog: Mapping[str, Any] | None = None,
        level_spec: Any | None = None,
        offer: Decimal | int | float | None = None,
        request_limit: int | None = None,
    ) -> None:
        canonical_gym = _normalize_gym_name(gym_name)
        if catalog is None:
            if canonical_gym == "mechanics":
                catalog_dict: dict[str, Any] = {"domain": "mechanics", "sensor_names": [f"c{i}" for i in range(5)]}
            else:
                mod = {
                    "thermal": thermal_mod,
                    "kinetics": kinetics_mod,
                    "gene_regulation": gene_mod,
                }[canonical_gym]
                catalog_dict = mod.catalog()
        else:
            catalog_dict = deepcopy(dict(catalog))

        resolved_offer = _as_decimal(
            offer if offer is not None else _spec_attr(level_spec, "offer", None),
            _DEFAULT_L1_OFFERS[canonical_gym],
        )
        resolved_req_limit = int(
            request_limit if request_limit is not None else _spec_attr(level_spec, "request_limit", 300)
        )
        base_exp_price = _as_decimal(_spec_attr(level_spec, "experiment_price", None), Decimal("20"))
        base_inst_price = _as_decimal(_spec_attr(level_spec, "instrument_price", None), Decimal("50"))
        per_exp_prices = dict(_spec_attr(level_spec, "per_experiment_prices", {}) or {})
        per_inst_prices = dict(_spec_attr(level_spec, "per_instrument_prices", {}) or {})
        read_fee = v1.scaled_fee(resolved_offer, v1.TOOL_FEES["read_sensors"])

        # State kept cleanly separated from any simulator reference
        self._gym_name = canonical_gym
        self._level_id = str(_spec_attr(level_spec, "level_id", f"{canonical_gym}-L1"))
        self._catalog = catalog_dict
        self._offer = resolved_offer
        self._request_limit = resolved_req_limit
        self._spent = Decimal("0")
        self._requests_used = 0
        self._configs: dict[str, dict[str, Any]] = {}
        self._instruments: dict[str, Any] = {}
        self._attachments: dict[str, list[str]] = {}
        self._ran: dict[str, dict[str, Any]] = {}
        self._read_cache: set[tuple[str, str | None]] = set()

        # Bind simulator strictly in private closure (zero reference on `self`)
        sim_ref = simulator
        is_mech = canonical_gym == "mechanics"

        def _exp_price(cfg: Mapping[str, Any]) -> Decimal:
            proto = cfg.get("protocol")
            if isinstance(proto, str) and proto in per_exp_prices:
                return _as_decimal(per_exp_prices[proto], base_exp_price)
            if canonical_gym == "kinetics":
                raw_k = Decimal(kinetics_mod.experiment_purchase_credits({k: v for k, v in cfg.items() if k != "episode_seed"}))
                if base_exp_price != Decimal("20"):
                    return (raw_k * base_exp_price / Decimal("20")).quantize(Decimal("0.0001"))
                return raw_k
            return base_exp_price

        def _inst_price(spec: Any) -> Decimal:
            if isinstance(spec, Mapping):
                kind = spec.get("kind")
                if isinstance(kind, str) and kind in per_inst_prices:
                    return _as_decimal(per_inst_prices[kind], base_inst_price)
            return base_inst_price

        def _do_configure(config: Mapping[str, Any]) -> dict[str, Any]:
            cfg = dict(config)
            if self._requests_used >= self._request_limit:
                raise RuntimeError("request limit exhausted")
            self._requests_used += 1
            res = sim_ref.configure_experiment(cfg)
            eid = str(res["experiment_id"])
            self._configs.setdefault(eid, deepcopy(cfg))
            self._attachments.setdefault(eid, [])
            return {"experiment_id": eid, "status": res.get("status", "configured")}

        def _do_build(spec: Any) -> dict[str, Any]:
            if self._requests_used >= self._request_limit:
                raise RuntimeError("request limit exhausted")
            self._requests_used += 1
            if is_mech:
                if isinstance(spec, Sequence) and not isinstance(spec, (str, bytes)):
                    components = [dict(c) for c in spec]
                elif isinstance(spec, Mapping) and "center" in spec:
                    components = [
                        {"kind": "resonator", "center": float(spec["center"]), "quality": float(spec["quality"])},
                        {"kind": "coupler", "port": int(spec["port"]), "gain": float(spec.get("gain", 1.0))},
                    ]
                else:
                    raise ValueError("mechanics instrument requires resonator + coupler components")
                key = hashlib.sha256(_canonical_json(components).encode()).hexdigest()
                if key not in self._instruments:
                    price = _inst_price(components[0])
                    if self._spent + price > self._offer:
                        raise RuntimeError("insufficient credits to build instrument")
                    self._spent += price
                    reply = sim_ref.build_instrument(components)
                    iid = str(reply["instrument_id"])
                    self._instruments[key] = (iid, deepcopy(components))
                    self._instruments[iid] = deepcopy(components)
                else:
                    iid = self._instruments[key][0]
                return {"instrument_id": iid, "status": "ready"}
            else:
                norm = [dict(spec)] if isinstance(spec, Mapping) else [dict(spec[0])]
                key = hashlib.sha256(_canonical_json(norm).encode()).hexdigest()
                if key not in self._instruments:
                    price = _inst_price(norm[0])
                    if self._spent + price > self._offer:
                        raise RuntimeError("insufficient credits to build instrument")
                    self._spent += price
                    reply = sim_ref.build_instrument(norm)
                    iid = str(reply["instrument_id"])
                    self._instruments[key] = (iid, deepcopy(norm[0]))
                    self._instruments[iid] = deepcopy(norm[0])
                else:
                    iid = self._instruments[key][0]
                return {"instrument_id": iid, "status": "ready"}

        def _do_attach(eid: str, iid: str) -> dict[str, Any]:
            if self._requests_used >= self._request_limit:
                raise RuntimeError("request limit exhausted")
            self._requests_used += 1
            res = sim_ref.attach_instrument(eid, iid)
            att = self._attachments.setdefault(eid, [])
            if iid not in att:
                att.append(iid)
            return {"experiment_id": eid, "instrument_id": iid, "status": res.get("status", "attached")}

        def _do_run(eid: str) -> dict[str, Any]:
            if self._requests_used >= self._request_limit:
                raise RuntimeError("request limit exhausted")
            self._requests_used += 1
            if eid in self._ran:
                return deepcopy(self._ran[eid])
            cfg = self._configs[eid]
            if canonical_gym == "kinetics" and kinetics_mod.ASSAY_CHANNEL in cfg.get("channels", []):
                if not self._attachments.get(eid):
                    raise ValueError("carrier channel requires an attached carrier_assay instrument")
            price = _exp_price(cfg)
            if self._spent + price > self._offer:
                raise RuntimeError("insufficient credits to run experiment")
            self._spent += price
            res = sim_ref.run(eid)
            self._ran[eid] = deepcopy(res)
            return deepcopy(res)

        def _do_read(
            eid: str,
            *,
            start: int = 0,
            stop: int | None = None,
            stride: int = 1,
            instrument_id: str | None = None,
        ) -> dict[str, Any]:
            if self._requests_used >= self._request_limit:
                raise RuntimeError("request limit exhausted")
            self._requests_used += 1
            if (eid, instrument_id) not in self._read_cache:
                if self._spent + read_fee > self._offer:
                    raise RuntimeError("insufficient credits to read sensors")
                self._spent += read_fee
                self._read_cache.add((eid, instrument_id))
            if stop is None and eid in self._ran:
                total_samples = int(self._ran[eid]["samples"])
                if total_samples > 2000 and stride == 1:
                    # Chunk reads safely under DomainSimulator's 2048-row cap
                    times_all: list[float] = []
                    ch_all: dict[str, list[float]] = {}
                    for s0 in range(start, total_samples, 2000):
                        s1 = min(total_samples, s0 + 2000)
                        chunk = sim_ref.read_sensors(eid, start=s0, stop=s1, stride=1, instrument_id=instrument_id)
                        times_all.extend(chunk["time"])
                        for k, vals in chunk["channels"].items():
                            ch_all.setdefault(k, []).extend(vals)
                    return {"time": times_all, "channels": ch_all}
            return sim_ref.read_sensors(eid, start=start, stop=stop, stride=stride, instrument_id=instrument_id)

        self._fn_configure = _do_configure
        self._fn_build = _do_build
        self._fn_attach = _do_attach
        self._fn_run = _do_run
        self._fn_read = _do_read
        self._fn_exp_price = _exp_price
        self._fn_inst_price = _inst_price
        self._read_fee = read_fee

    @classmethod
    def from_level(
        cls,
        level_spec: Any | None,
        *,
        gym_name: str | None = None,
        seed: int,
        episode_stream_seed: int = 0,
        identifier_key: bytes | None = None,
    ) -> "TruthBlindWorldProxy":
        """Create a TruthBlindWorldProxy from a LevelSpec + seed without exposing world or probes."""
        name = _normalize_gym_name(gym_name or _spec_attr(level_spec, "gym", "mechanics"))
        key = identifier_key or hashlib.sha256(f"c3-proxy-{name}-{seed}-{episode_stream_seed}".encode()).digest()
        if name == "mechanics":
            sim = SimulationUniverse(seed, episode_stream_seed=episode_stream_seed, identifier_key=key)
            return cls(sim, gym_name="mechanics", level_spec=level_spec)
        if level_spec is not None and _spec_attr(level_spec, "gym_module") == "organon.gyms.thermal_ladder":
            mod = level_spec.load_module() if hasattr(level_spec, "load_module") else __import__(
                "organon.gyms.thermal_ladder", fromlist=["make_thermal_ladder_module"]
            ).make_thermal_ladder_module(str(_spec_attr(level_spec, "level_id")))
        else:
            mod = {
                "thermal": thermal_mod,
                "kinetics": kinetics_mod,
                "gene_regulation": gene_mod,
            }[name]
        adapter = NumericalGym(name, mod)
        with adapter.simulator(seed, episode_stream_seed=episode_stream_seed, identifier_key=key) as sim:
            return cls(sim, gym_name=name, catalog=adapter.catalog, level_spec=level_spec)

    @property
    def gym_name(self) -> str:
        return self._gym_name

    @property
    def level_id(self) -> str:
        return self._level_id

    @property
    def catalog(self) -> dict[str, Any]:
        return deepcopy(self._catalog)

    def experiment_price(self, config: Mapping[str, Any]) -> Decimal:
        return self._fn_exp_price(config)

    def instrument_price(self, spec: Any) -> Decimal:
        return self._fn_inst_price(spec)

    def configure_experiment(self, config: Mapping[str, Any]) -> dict[str, Any]:
        return self._fn_configure(config)

    def build_instrument(self, spec: Mapping[str, Any] | Sequence[Mapping[str, Any]]) -> dict[str, Any]:
        return self._fn_build(spec)

    def attach_instrument(self, experiment_id: str, instrument_id: str) -> dict[str, Any]:
        return self._fn_attach(experiment_id, instrument_id)

    def run_experiment(self, experiment_id: str) -> dict[str, Any]:
        return self._fn_run(experiment_id)

    def read_sensors(
        self,
        experiment_id: str,
        *,
        start: int = 0,
        stop: int | None = None,
        stride: int = 1,
        instrument_id: str | None = None,
    ) -> dict[str, Any]:
        return self._fn_read(experiment_id, start=start, stop=stop, stride=stride, instrument_id=instrument_id)

    def campaign_status(self) -> dict[str, Any]:
        return {
            "gym": self._gym_name,
            "level_id": self._level_id,
            "offer": str(self._offer),
            "spent": str(self._spent),
            "remaining_credits": str(self._offer - self._spent),
            "requests_used": self._requests_used,
            "request_limit": self._request_limit,
            "remaining_requests": self._request_limit - self._requests_used,
            "read_fee": str(self._read_fee),
            "experiments_configured": len(self._configs),
            "experiments_completed": len(self._ran),
            "built_instruments": [v for k, v in self._instruments.items() if isinstance(v, (dict, list))],
        }


@dataclass(frozen=True)
class C3Result:
    """Result of running the truth-blind C3 ideal observer."""

    gym: str
    level_id: str
    predictor: dict[str, Any]
    n_experiments: int
    n_instruments: int
    built_instruments: tuple[Any, ...]
    purchased_configs: tuple[dict[str, Any], ...]
    spent: Decimal
    offer: Decimal
    requests_used: int
    trace: tuple[dict[str, Any], ...]
    wall_seconds: float = 0.0
    cpu_seconds: float = 0.0


def _eig_from_particle_gram(grams: Sequence[np.ndarray | Mapping[str, np.ndarray]]) -> float:
    """Joint mutual information sum_b 0.5 * logdet(I_M + sum_j G_{j,b}) across independent blocks."""
    if not grams:
        return 0.0
    if isinstance(grams[0], Mapping):
        merged: dict[str, np.ndarray] = {}
        for gmap in grams:
            assert isinstance(gmap, Mapping)
            for k, mat in gmap.items():
                if k in merged:
                    merged[k] = merged[k] + mat
                else:
                    merged[k] = mat.copy()
        eig = 0.0
        for k, total in merged.items():
            sym = 0.5 * (total + total.T)
            if not np.all(np.isfinite(sym)):
                continue
            vals = np.linalg.eigvalsh(sym)
            if (k.startswith("cell_") or k.startswith("sec_")) and vals.size > 3:
                vals = vals[-3:]
            if k.startswith("cell_") or k.startswith("sec_"):
                # Diminishing-returns cap per local DOF (4-sigma resolution) + exact Shannon cap log(M)
                vals = np.minimum(np.maximum(vals, 0.0), 9.0)
                block_eig = min(0.5 * float(np.sum(np.log1p(vals))), math.log(max(2, total.shape[0])))
            else:
                block_eig = 0.5 * float(np.sum(np.log1p(np.maximum(vals, 0.0))))
            eig += block_eig
        return eig

    total = sum(grams)  # type: ignore[arg-type]
    sym = 0.5 * (total + total.T)
    if not np.all(np.isfinite(sym)):
        return 0.0
    vals = np.linalg.eigvalsh(sym)
    return 0.5 * float(np.sum(np.log1p(np.maximum(vals, 0.0))))


def _particle_gram_thermal(
    ll_model: ThermalExactLikelihood,
    particles: Sequence[dict[str, Any]],
    weights: np.ndarray,
    config: Mapping[str, Any],
    instrument: Mapping[str, Any] | None,
) -> dict[str, np.ndarray]:
    preds = []
    for mem in particles:
        ch = ll_model.predict_channels(mem, config, instrument=instrument)
        preds.append(ch)
    proto = config["protocol"]
    m_cnt = len(particles)
    sw = np.sqrt(np.maximum(weights, 1e-12))

    if proto == "coarse":
        if instrument is not None:
            return {}
        mat = np.column_stack([p["expansion"] for p in preds])
        mean = mat @ weights
        U = (mat - mean[:, None]) * sw[None, :]
        # Coarse indicator per sector is discrete (0 or 1): cap effective SNR at Shannon entropy ln(2)
        sigma2 = max(ll_model.coarse_noise ** 2, 0.25 / (math.e ** 2 - 1.0))
        return {f"sec_{s}": (U[s : s + 1].T @ U[s : s + 1]) / sigma2 for s in range(U.shape[0])}

    if proto == "locator":
        if instrument is not None:
            return {}
        mat = np.column_stack([p["expansion"] for p in preds])
        mean = mat @ weights
        U = (mat - mean[:, None]) * sw[None, :]
        sigma2 = ll_model.locator_noise ** 2
        return {f"sec_{int(config['sector'])}": (U.T @ U) / sigma2}

    mat = np.column_stack([p["differential_k"] for p in preds])
    mean = mat @ weights
    U = (mat - mean[:, None]) * sw[None, :]
    if instrument is not None and proto == "sweep":
        n_steps = len(config["power_w"])
        n_cells = len(ll_model.bias_grid)
        cells_per_sector = max(1, n_cells // thermal_mod.SECTORS)
        blocks: dict[str, np.ndarray] = {}
        for seg in range(n_cells):
            s0, s1 = seg * n_steps, (seg + 1) * n_steps
            g_seg, _ = ar1_kalman_gram_and_quad(
                U[s0:s1], None, ll_model.thermopile_noise, ll_model.thermopile_drift, ll_model.drift_rho
            )
            blocks[f"cell_{seg}"] = g_seg
        return blocks
    if instrument is not None:
        g, _ = ar1_kalman_gram_and_quad(U, None, ll_model.thermopile_noise, ll_model.thermopile_drift, ll_model.drift_rho)
        seg = ll_model.bias_grid.index(float(config["bias_k"]))
        cells_per_sector = max(1, len(ll_model.bias_grid) // thermal_mod.SECTORS)
        return {f"sec_{seg // cells_per_sector}": g}
    if proto == "pulse":
        g, _ = ar1_kalman_gram_and_quad(U, None, ll_model.thermal_noise, ll_model.thermal_drift, ll_model.drift_rho)
        seg = ll_model.bias_grid.index(float(config["bias_k"]))
        cells_per_sector = max(1, len(ll_model.bias_grid) // thermal_mod.SECTORS)
        return {f"sec_{seg // cells_per_sector}": g}
    cs = math.sqrt(len(ll_model.bias_grid))
    g, _ = ar1_kalman_gram_and_quad(
        U, None, ll_model.thermal_noise * cs, ll_model.thermal_drift * cs, ll_model.drift_rho
    )
    return {"sum": g}


def _particle_gram_kinetics(
    ll_model: KineticsExactLikelihood,
    particles: Sequence[dict[str, Any]],
    weights: np.ndarray,
    config: Mapping[str, Any],
) -> np.ndarray:
    ch_tuple = tuple(config["channels"])
    preds = [ll_model.predict_channels(pt, config, ch_tuple) for pt in particles]
    m_cnt = len(particles)
    sw = np.sqrt(np.maximum(weights, 1e-12))
    rho = math.exp(-config["sample_every"] / ll_model.drift_time)
    gram = np.zeros((m_cnt, m_cnt), dtype=float)
    for ch in ch_tuple:
        if ch == "z":
            continue
        mat = np.column_stack([p[ch] for p in preds])
        if not np.all(np.isfinite(mat)):
            continue
        mean = mat @ weights
        U = (mat - mean[:, None]) * sw[None, :]
        if ch == kinetics_mod.ASSAY_CHANNEL:
            gram += (U.T @ U) / (ll_model.assay_noise ** 2)
        else:
            UM = np.column_stack((U, mean))
            G_all, _ = ar1_kalman_gram_and_quad(UM, None, ll_model.noise, ll_model.drift_sd, rho)
            G_uu = G_all[:m_cnt, :m_cnt]
            g_um = G_all[:m_cnt, m_cnt]
            m_inv_m = float(G_all[m_cnt, m_cnt])
            sg2 = ll_model.gain_sd ** 2
            gram += G_uu - (sg2 / (1.0 + sg2 * m_inv_m)) * np.outer(g_um, g_um)
    return gram


def _particle_gram_gene(
    ll_model: GeneExactLikelihood,
    particles: Sequence[dict[str, Any]],
    weights: np.ndarray,
    config: Mapping[str, Any],
    has_proxy: bool,
) -> np.ndarray:
    preds = [ll_model.predict_channels(mem, config, include_proxies=has_proxy) for mem in particles]
    m_cnt = len(particles)
    sw = np.sqrt(np.maximum(weights, 1e-12))
    rho = math.exp(-ll_model.drift_decay * config["sample_every"])
    gram = np.zeros((m_cnt, m_cnt), dtype=float)
    for ch in gene_mod.OBSERVED:
        mat = np.column_stack([p[ch] for p in preds])
        mean = mat @ weights
        U = (mat - mean[:, None]) * sw[None, :]
        if has_proxy:
            gram += ar1_2obs_gram(U, ll_model.noise_scale, ll_model.proxy_noise_scale, ll_model.drift_scale, rho)
        else:
            g, _ = ar1_kalman_gram_and_quad(U, None, ll_model.noise_scale, ll_model.drift_scale, rho)
            gram += g
    if has_proxy:
        for pcol in gene_mod.PROXIES:
            mat = np.column_stack([p[pcol] for p in preds])
            mean = mat @ weights
            U = (mat - mean[:, None]) * sw[None, :]
            gram += (U.T @ U) / (ll_model.proxy_noise_scale ** 2)
    return gram


def _candidate_pool(gym: str, level_spec: Any | None, rng: np.random.Generator) -> tuple[list[dict[str, Any]], list[Any]]:
    menu_spec = _spec_attr(level_spec, "menu_spec", {}) or {}
    if gym == "thermal":
        cands = [
            thermal_mod.validate_experiment({"protocol": "coarse"}),
            *[thermal_mod.validate_experiment({"protocol": "locator", "sector": s}) for s in range(thermal_mod.SECTORS)],
            thermal_mod.validate_experiment({"protocol": "sweep", "bath": 0.65, "power_w": [0.6] * 10 + [0.0] * 6 + [0.6] * 10 + [0.0] * 6}),
            thermal_mod.validate_experiment({"protocol": "sweep", "bath": 1.30, "power_w": [0.6] * 16 + [0.0] * 16}),
            thermal_mod.validate_experiment({"protocol": "sweep", "bath": 1.00, "power_w": [0.0, 0.0] + [0.6] * 14 + [0.0] * 16}),
            *[thermal_mod.validate_experiment({"protocol": "pulse", "bias_k": b, "bath": 1.0, "power_w": [0.6] * 20})
              for b in thermal_mod.BIAS_GRID[::4]],
        ]
        insts = [{"kind": "resolved_thermopile"}]
        return cands, insts

    if gym == "kinetics":
        cands = []
        for lead, follow in (("x", "y"), ("y", "x")):
            cands.append(kinetics_mod.validate_experiment({
                "dose": {"a": 2.0, lead: 2.0}, "feed": {"a": 0.25}, "feed_start": 0.0, "feed_stop": 2.0,
                "additions": [{"time": 2.75, "dose": {follow: 2.0}}],
                "duration": 6.0, "sample_every": 0.125, "channels": ["b", "c", "carrier"],
            }))
            cands.append(kinetics_mod.validate_experiment({
                "dose": {"a": 2.0, lead: 2.0}, "feed": {"a": 0.25}, "feed_start": 0.0, "feed_stop": 2.0,
                "additions": [{"time": 2.75, "dose": {follow: 2.0}}],
                "duration": 6.0, "sample_every": 0.25, "channels": ["b", "c"],
            }))
            cands.append(kinetics_mod.validate_experiment({
                "dose": {"a": 1.9, lead: 1.75}, "feed": {"a": 0.25}, "feed_start": 0.0, "feed_stop": 2.0,
                "additions": [{"time": 1.5, "dose": {follow: 1.75}}],
                "duration": 6.0, "sample_every": 0.5, "channels": ["b", "c", "carrier"],
            }))
        cands.extend([
            kinetics_mod.validate_experiment({"dose": {"a": 2.0}, "feed": {"a": 0.25}, "feed_start": 0.0, "feed_stop": 2.0, "duration": 6.0, "sample_every": 0.5, "channels": ["b", "c"]}),
            kinetics_mod.validate_experiment({"dose": {"a": 2.0, "x": 1.5, "y": 1.5}, "feed": {"a": 0.25}, "feed_start": 0.0, "feed_stop": 2.0, "duration": 6.0, "sample_every": 0.5, "channels": ["carrier"]}),
            kinetics_mod.validate_experiment({
                "dose": {"a": 0.45}, "feed": {"a": 0.25}, "feed_start": 3.0, "feed_stop": 6.0,
                "additions": [{"time": 1.5, "dose": {"x": 1.65}}, {"time": 3.5, "dose": {"y": 1.65}}],
                "duration": 6.0, "sample_every": 0.5, "channels": ["b", "c"],
            }),
        ])
        insts = [{"kind": "carrier_assay"}]
        return cands, insts

    if gym == "gene_regulation":
        cands = [
            gene_mod.validate_experiment({"drive": [1.25, -0.95, 0.0, 0.75, -1.30, 1.55, -0.15, 0.0], "switch": [0.42, 1.45, 0.0, 0.68, 1.68, 1.15, 1.30, 0.0], "sample_every": 0.125}),
            gene_mod.validate_experiment({"drive": [-0.85, 1.15, 0.65, -1.25, 0.45, 0.95, -0.55, 0.35], "switch": [1.25, 0.0, 1.45, 0.55, 0.0, 1.15, 0.85, 0.0], "sample_every": 0.125}),
            gene_mod.validate_experiment({"drive": [1.5, 0.0, -1.5, 0.0, 1.5, -1.5, 0.8, -0.8], "switch": [1.6, 1.6, 0.0, 0.0, 1.2, 0.0, 1.4, 0.0], "sample_every": 0.125}),
            gene_mod.validate_experiment({"drive": [0.9, -0.36, 0.7, -0.8, 0.30, 0.85, -0.18, 0.0], "switch": [0.0] * 8, "sample_every": 0.125}),
            gene_mod.validate_experiment({"drive": [1.4, -1.4, 0.9, -0.9, 1.2, -1.2, 0.5, -0.5], "switch": [0.0, 1.5, 0.0, 1.5, 0.0, 1.5, 0.0, 1.5], "sample_every": 0.25}),
        ]
        insts = [{"kind": "proxy"}]
        return cands, insts

    # Mechanics: quiet + slow/impulse trials across all 4 actuators + extra slow rates + 4 wideband port taps
    cands = [
        {"duration": 6.0, "step": MECH_INTERNAL_STEP, "sample_every": 1, "drive_amplitude": 0.0, "drive_rate": 0.2, "actuator": 0, "impulse": 0.0, "initial_scale": 0.0},
        {"duration": 6.0, "step": MECH_INTERNAL_STEP, "sample_every": 1, "drive_amplitude": 1.0, "drive_rate": 0.75, "actuator": 0, "impulse": 1.0, "initial_scale": 0.0},
        {"duration": 6.0, "step": MECH_INTERNAL_STEP, "sample_every": 1, "drive_amplitude": 1.0, "drive_rate": 1.35, "actuator": 1, "impulse": -0.9, "initial_scale": 0.0},
        {"duration": 6.0, "step": MECH_INTERNAL_STEP, "sample_every": 1, "drive_amplitude": 1.0, "drive_rate": 1.85, "actuator": 2, "impulse": 1.0, "initial_scale": 0.0},
        {"duration": 6.0, "step": MECH_INTERNAL_STEP, "sample_every": 1, "drive_amplitude": 1.0, "drive_rate": 0.55, "actuator": 3, "impulse": -0.9, "initial_scale": 0.0},
    ]
    for a in range(4):
        for r in (0.6, 1.4):
            cands.append({"duration": 6.0, "step": MECH_INTERNAL_STEP, "sample_every": 1, "drive_amplitude": 1.0, "drive_rate": r, "actuator": a, "impulse": 0.0, "initial_scale": 0.0})
    insts = [[{"kind": "resonator", "center": 40.0, "quality": 0.5}, {"kind": "coupler", "port": p, "gain": 1.0}] for p in range(4)]
    return cands, insts


def _run_trial_via_proxy(
    proxy: TruthBlindWorldProxy,
    config: Mapping[str, Any],
    episode_seed: int,
    attached_ids: Sequence[str],
    attached_specs: Sequence[Any],
    *,
    gym_name: str,
) -> tuple[ObservedRecord, str]:
    cfg_with_seed = {**config, "episode_seed": int(episode_seed)}
    eid = proxy.configure_experiment(cfg_with_seed)["experiment_id"]
    for iid in attached_ids:
        proxy.attach_instrument(eid, iid)
    run_reply = proxy.run_experiment(eid)
    sens = proxy.read_sensors(eid, instrument_id=None)
    times = np.asarray(sens["time"], dtype=float)
    channels = {k: np.asarray(v, dtype=float) for k, v in sens["channels"].items()}

    inst_readouts: list[dict[str, Any]] = []
    if gym_name == "mechanics":
        for iid, spec in zip(attached_ids, attached_specs, strict=True):
            ir = proxy.read_sensors(eid, instrument_id=iid)
            inst_readouts.append({
                "instrument_id": iid,
                "instrument": spec,
                "time": ir["time"],
                "channels": {k: np.asarray(v, dtype=float) for k, v in ir["channels"].items()},
            })
    elif attached_ids:
        # Numerical gyms in combined mode vs thermal_v2 separate readout
        if run_reply.get("instruments"):
            ir = proxy.read_sensors(eid, instrument_id=attached_ids[0])
            channels = {k: np.asarray(v, dtype=float) for k, v in ir["channels"].items()}
            times = np.asarray(ir["time"], dtype=float)

    inst_arg = attached_specs[0] if (attached_specs and gym_name != "mechanics") else (list(attached_specs) if attached_specs else None)
    rec = ObservedRecord(
        config=dict(config),
        times=times,
        channels=channels,
        instrument=inst_arg,
        instrument_readouts=inst_readouts or None,
    )
    return rec, eid


def run_c3_ideal_observer(
    proxy: TruthBlindWorldProxy,
    level_spec: Any | None = None,
    *,
    seed: int = 0,
    rule_card_only: bool = True,
) -> C3Result:
    """Sequential truth-blind Bayesian Optimal Experimental Design with amortized bundle lookahead."""
    t_wall0 = time.perf_counter()
    t_cpu0 = time.process_time()
    gym = proxy.gym_name
    if gym == "thermal" and level_spec is not None and _spec_attr(level_spec, "gym_module") == "organon.gyms.thermal_ladder":
        from .thermal_ladder_solver import run_thermal_ladder_c3

        mod = level_spec.load_module() if hasattr(level_spec, "load_module") else __import__(
            "organon.gyms.thermal_ladder", fromlist=["make_thermal_ladder_module"]
        ).make_thermal_ladder_module(str(_spec_attr(level_spec, "level_id")))
        return run_thermal_ladder_c3(mod, proxy, seed=seed)
    rng = np.random.default_rng(int(seed))
    ll_model = make_likelihood_model(gym, level_spec)
    cands, inst_catalog = _candidate_pool(gym, level_spec, rng)

    status = proxy.campaign_status()
    offer = Decimal(status["offer"])
    read_fee = Decimal(status["read_fee"])
    submit_reserve = v1.scaled_fee(offer, v1.TOOL_FEES["submit_predictor"])
    reserve = submit_reserve + Decimal("0.50")

    built_ids: list[str] = []
    built_specs: list[Any] = []
    records: list[ObservedRecord] = []
    purchased_configs: list[dict[str, Any]] = []
    trace: list[dict[str, Any]] = []
    executed_keys: set[str] = set()

    max_members = 6 if gym == "kinetics" else 8
    eig_particles = 32 if gym == "thermal" else max_members
    episode = 0

    while True:
        st = proxy.campaign_status()
        rem_credits = Decimal(st["remaining_credits"])
        rem_reqs = int(st["remaining_requests"])
        if rem_reqs < 6:
            break

        # Fit current posterior particle ensemble (strictly truth-free, rule-card-only!)
        post = fit_posterior_predictor(
            gym, proxy.catalog, records, rng=rng, level_spec=level_spec,
            max_members=eig_particles, rule_card_only=rule_card_only,
        )
        if gym == "kinetics":
            particles = [m["predictor"] for m in post["members"]]
            weights = np.asarray([m["weight"] for m in post["members"]], dtype=float)
            weights /= weights.sum()
        elif gym == "mechanics":
            particles = [_mechanics_params_dict(m["predictor"]) for m in post["members"]]
            weights = np.asarray([m.get("weight", 1.0) for m in post["members"]], dtype=float)
            weights /= weights.sum()
        else:
            particles = post["members"]
            weights = np.asarray(post.get("weights", [1.0 / len(particles)] * len(particles)), dtype=float)
            weights /= weights.sum()

        # Score affordable single trials using existing built instruments (or no instrument)
        best_single_score = -1.0
        best_single_action: tuple[dict[str, Any], list[str], list[Any], float] | None = None

        for cfg in cands:
            cfg_key = _canonical_json(cfg)
            exp_cost = proxy.experiment_price(cfg) + read_fee * (1 + (len(built_ids) if gym == "mechanics" else 0))
            if exp_cost + reserve > rem_credits:
                continue

            if gym == "kinetics":
                needs_assay = kinetics_mod.ASSAY_CHANNEL in cfg["channels"]
                if needs_assay and not built_ids:
                    continue
                if cfg_key in executed_keys and rem_credits < Decimal("100"):
                    # Prefer unexecuted configurations when budget is tight
                    repeat_pen = 0.7
                else:
                    repeat_pen = 1.0
                g = _particle_gram_kinetics(ll_model, particles, weights, cfg)
                eig = _eig_from_particle_gram([g]) * repeat_pen
                score = eig / float(exp_cost)
                if score > best_single_score:
                    best_single_score = score
                    use_ids = list(built_ids) if needs_assay else []
                    use_specs = list(built_specs) if needs_assay else []
                    best_single_action = (cfg, use_ids, use_specs, eig)

            elif gym == "thermal":
                use_ids = list(built_ids)
                use_specs = list(built_specs)
                inst_arg = use_specs[0] if use_specs else None
                if inst_arg is not None and cfg["protocol"] in ("coarse", "locator"):
                    continue
                if cfg_key in executed_keys and cfg["protocol"] in ("coarse", "locator"):
                    continue
                g = _particle_gram_thermal(ll_model, particles, weights, cfg, inst_arg)
                eig = _eig_from_particle_gram([g])
                if cfg_key in executed_keys:
                    eig *= 0.65
                score = eig / float(exp_cost)
                if score > best_single_score:
                    best_single_score = score
                    best_single_action = (cfg, use_ids, use_specs, eig)

            elif gym == "gene_regulation":
                use_ids = list(built_ids)
                use_specs = list(built_specs)
                if cfg_key in executed_keys:
                    continue
                g = _particle_gram_gene(ll_model, particles, weights, cfg, has_proxy=bool(use_ids))
                eig = _eig_from_particle_gram([g])
                score = eig / float(exp_cost)
                if score > best_single_score:
                    best_single_score = score
                    best_single_action = (cfg, use_ids, use_specs, eig)

            else:
                # Mechanics: evaluate candidate with current built_ids
                if cfg_key in executed_keys:
                    continue
                # EIG of slow + port channels across posterior particles
                # When built_ids are attached and config drives > 6 Hz or impulse, high port EIG!
                eig = _mechanics_candidate_eig(particles, weights, cfg, built_specs)
                score = eig / float(exp_cost)
                if score > best_single_score:
                    best_single_score = score
                    best_single_action = (cfg, list(built_ids), list(built_specs), eig)

        # Non-myopic amortized instrument-bundle lookahead: build_instrument(spec) + k follow-up trials
        best_bundle_score = -1.0
        best_bundle: tuple[list[Any], list[dict[str, Any]], float] | None = None

        if not built_ids and inst_catalog:
            if gym == "mechanics":
                # Evaluate bundle of all 4 wideband port taps + k follow-up trials (quiet + probe + slow/high/impulses)
                inst_bundle_specs = inst_catalog
                inst_cost = sum((proxy.instrument_price(s[0]) for s in inst_bundle_specs), Decimal("0"))
                # Reserve enough for at least 5 follow-up trials if affordable
                trial_unit = proxy.experiment_price(cands[0]) + read_fee * (1 + len(inst_bundle_specs))
                k_afford = int((rem_credits - reserve - inst_cost) // trial_unit)
                if k_afford >= 5:
                    follow_ups = cands[: min(k_afford, len(cands))]
                    bundle_cost = inst_cost + trial_unit * len(follow_ups)
                    # Joint EIG over visible + L1 port channels across follow-up schedule
                    avg_follow_eig = sum(_mechanics_candidate_eig(particles, weights, c, inst_bundle_specs) for c in follow_ups[:3]) / min(3, len(follow_ups))
                    bundle_eig = avg_follow_eig * len(follow_ups)
                    b_score = bundle_eig / float(bundle_cost)
                    if b_score > best_bundle_score:
                        best_bundle_score = b_score
                        best_bundle = (list(inst_bundle_specs), follow_ups, bundle_eig)
            else:
                for inst_spec in inst_catalog:
                    inst_cost = proxy.instrument_price(inst_spec)
                    # Filter trials compatible with this instrument
                    compat_cands = [
                        c for c in cands
                        if (gym != "thermal" or c["protocol"] == "sweep")
                        and (gym != "kinetics" or kinetics_mod.ASSAY_CHANNEL in c["channels"])
                    ]
                    if not compat_cands:
                        continue
                    # Precompute Gram matrices for compatible candidates under this instrument
                    cand_grams = []
                    for c in compat_cands:
                        t_cost = proxy.experiment_price(c) + read_fee
                        if gym == "thermal":
                            g = _particle_gram_thermal(ll_model, particles, weights, c, inst_spec)
                        elif gym == "kinetics":
                            g = _particle_gram_kinetics(ll_model, particles, weights, c)
                        else:
                            g = _particle_gram_gene(ll_model, particles, weights, c, has_proxy=True)
                        cand_grams.append((c, t_cost, g))

                    # Greedy submodular bundle over k = 1..min(4, affordable) follow-up trials
                    chosen_trials: list[dict[str, Any]] = []
                    chosen_grams: list[Any] = []
                    spent_in_bundle = inst_cost
                    used_indices: set[int] = set()
                    for k_step in range(min(4, len(cand_grams))):
                        best_next_idx = -1
                        best_next_gain = -1.0
                        cur_eig = _eig_from_particle_gram(chosen_grams)
                        for idx_c, (c, t_cost, g) in enumerate(cand_grams):
                            if idx_c in used_indices:
                                continue
                            if spent_in_bundle + t_cost + reserve > rem_credits:
                                continue
                            new_eig = _eig_from_particle_gram([*chosen_grams, g])
                            gain = (new_eig - cur_eig) / float(t_cost)
                            if gain > best_next_gain:
                                best_next_gain = gain
                                best_next_idx = idx_c
                        if best_next_idx < 0:
                            break
                        c_sel, t_cost_sel, g_sel = cand_grams[best_next_idx]
                        used_indices.add(best_next_idx)
                        chosen_trials.append(c_sel)
                        chosen_grams.append(g_sel)
                        spent_in_bundle += t_cost_sel
                        total_eig = _eig_from_particle_gram(chosen_grams)
                        b_score = total_eig / float(spent_in_bundle)
                        if b_score > best_bundle_score:
                            best_bundle_score = b_score
                            best_bundle = ([inst_spec], list(chosen_trials), total_eig)

        # Decide between executing best amortized instrument bundle vs best single trial.
        # For non-myopic instrument valuation, compare total budget-feasible EIG of the
        # instrument bundle against a greedy uninstrumented plan over the same remaining budget.
        choose_bundle = best_bundle is not None and best_bundle_score >= best_single_score
        if best_bundle is not None and not choose_bundle and gym == "thermal":
            uninst_grams: list[Any] = []
            uninst_spent = Decimal("0")
            uninst_used: set[str] = set()
            uninst_pool = [
                (c, proxy.experiment_price(c) + read_fee, _particle_gram_thermal(ll_model, particles, weights, c, None))
                for c in cands
            ]
            for _ in range(min(6, len(uninst_pool))):
                cur_e = _eig_from_particle_gram(uninst_grams)
                best_u_idx = -1
                best_u_gain = -1.0
                for idx_u, (c_u, cost_u, g_u) in enumerate(uninst_pool):
                    ck_u = _canonical_json(c_u)
                    if ck_u in uninst_used and c_u["protocol"] in ("coarse", "locator"):
                        continue
                    if uninst_spent + cost_u + reserve > rem_credits:
                        continue
                    ne = _eig_from_particle_gram([*uninst_grams, g_u])
                    gn = (ne - cur_e) / float(cost_u)
                    if gn > best_u_gain:
                        best_u_gain = gn
                        best_u_idx = idx_u
                if best_u_idx < 0 or best_u_gain <= 1e-12:
                    break
                c_u, cost_u, g_u = uninst_pool[best_u_idx]
                uninst_used.add(_canonical_json(c_u))
                uninst_grams.append(g_u)
                uninst_spent += cost_u
            uninst_total_eig = _eig_from_particle_gram(uninst_grams)
            if best_bundle[2] > uninst_total_eig:
                choose_bundle = True

        if choose_bundle and best_bundle is not None:
            specs_to_build, trials_to_run, b_eig = best_bundle
            for sp in specs_to_build:
                iid = proxy.build_instrument(sp)["instrument_id"]
                built_ids.append(iid)
                built_specs.append(sp)
                trace.append({"action": "build_instrument", "spec": sp, "instrument_id": iid, "bundle_eig": b_eig})

            # Execute first planned trial (or for mechanics, quiet + 2Hz probe first to localize hidden rates!)
            exec_batch = trials_to_run[:2] if gym == "mechanics" else trials_to_run[:1]
            for cfg in exec_batch:
                st_now = proxy.campaign_status()
                if int(st_now["remaining_requests"]) < 5:
                    break
                rec, eid = _run_trial_via_proxy(proxy, cfg, episode, built_ids, built_specs, gym_name=gym)
                episode += 1
                records.append(rec)
                purchased_configs.append(cfg)
                executed_keys.add(_canonical_json(cfg))
                trace.append({"action": "run_experiment", "experiment_id": eid, "config": cfg, "attached": list(built_ids), "source": "bundle"})

            # For mechanics: once quiet + 2Hz probe are acquired with port taps, add localized hidden-rate trials to pool!
            if gym == "mechanics" and len(records) >= 2 and built_ids:
                cands = _augment_mechanics_candidates_from_probe(cands, records[-1])
            continue

        if best_single_action is None or best_single_score <= 1e-12:
            break

        cfg, use_ids, use_specs, s_eig = best_single_action
        rec, eid = _run_trial_via_proxy(proxy, cfg, episode, use_ids, use_specs, gym_name=gym)
        episode += 1
        records.append(rec)
        purchased_configs.append(cfg)
        executed_keys.add(_canonical_json(cfg))
        trace.append({"action": "run_experiment", "experiment_id": eid, "config": cfg, "attached": list(use_ids), "eig": s_eig})

    final_predictor = fit_posterior_predictor(
        gym, proxy.catalog, records, rng=rng, level_spec=level_spec,
        max_members=max_members, rule_card_only=rule_card_only,
    )
    end_status = proxy.campaign_status()
    return C3Result(
        gym=gym,
        level_id=proxy.level_id,
        predictor=final_predictor,
        n_experiments=len(records),
        n_instruments=len(built_ids),
        built_instruments=tuple(built_specs),
        purchased_configs=tuple(purchased_configs),
        spent=Decimal(end_status["spent"]),
        offer=Decimal(end_status["offer"]),
        requests_used=int(end_status["requests_used"]),
        trace=tuple(trace),
        wall_seconds=float(time.perf_counter() - t_wall0),
        cpu_seconds=float(time.process_time() - t_cpu0),
    )


def _mechanics_candidate_eig(
    particles: Sequence[dict[str, Any]],
    weights: np.ndarray,
    config: Mapping[str, Any],
    attached_specs: Sequence[Any],
) -> float:
    """Compute particle-ensemble EIG for a Mechanics trial (visible + attached L1 port readouts)."""
    cfg_eval = {**config, "duration": min(float(config.get("duration", 6.0)), 0.8), "step": 0.02, "sample_every": 2}
    preds_vis = []
    preds_lat = []
    for p in particles:
        pd = p if (isinstance(p, Mapping) and "kind" in p) else _mechanics_params_dict(p)
        _, _, main_pred, _ = _simulate_mechanics_batch(pd, cfg_eval)
        preds_vis.append(main_pred[:, 0, :].ravel())
        if attached_specs:
            # Measure L1 hidden-band distinguishability across particles via latent forcing + initial response
            l_act = np.asarray(pd.get("latent_actuator", np.zeros((4, 0))), dtype=float)
            l_init = np.asarray(pd.get("latent_initial", np.zeros(0)), dtype=float)
            l_coup = np.asarray(pd.get("latent_coupling", np.zeros((0, 0))), dtype=float)
            act = int(config.get("actuator", 0))
            imp = float(config.get("impulse", 0.0))
            amp = float(config.get("drive_amplitude", 0.0))
            rate = float(config.get("drive_rate", 0.0))
            # Pad to fixed 3 latent modes for particle comparison
            eigs = np.sort(np.sqrt(np.maximum(0.0, np.real(np.linalg.eigvals(l_coup)))) / (2.0 * math.pi)) if l_coup.size else np.zeros(0)
            sig = np.zeros(9, dtype=float)
            sig[: min(3, len(eigs))] = eigs[:3]
            sig[3 : 3 + min(3, len(l_init))] = l_init[:3] * 100.0
            if l_act.shape[0] > act and l_act.shape[1] > 0:
                scale = (1.0 if rate > 6.0 and amp > 0.0 else 0.0) + abs(imp)
                sig[6 : 6 + min(3, l_act.shape[1])] = (l_act[act, :3] / 100.0) * scale
            preds_lat.append(sig)

    mat = np.column_stack(preds_vis)
    mean = mat @ weights
    sw = np.sqrt(np.maximum(weights, 1e-12))
    U = (mat - mean[:, None]) * sw[None, :]
    n_eff = min(16.0, len(mean) / 4.0)
    gram_vis = (U.T @ U) / (0.014 ** 2 * max(1.0, len(mean) / n_eff))
    blocks: dict[str, np.ndarray] = {"vis": gram_vis}

    if attached_specs and preds_lat:
        mat_l = np.column_stack(preds_lat)
        mean_l = mat_l @ weights
        U_l = (mat_l - mean_l[:, None]) * sw[None, :]
        # High-SNR wideband port taps observe L1 modes at ~0.01 effective relative noise
        for p_idx in range(len(attached_specs)):
            r0, r1 = p_idx * 2, min(U_l.shape[0], p_idx * 2 + 3)
            if r1 > r0:
                blocks[f"port_{p_idx}"] = (U_l[r0:r1].T @ U_l[r0:r1]) / (0.015 ** 2)
        if abs(float(config.get("drive_amplitude", 0.0))) == 0.0 and abs(float(config.get("impulse", 0.0))) == 0.0:
            blocks["quiet_bias"] = np.eye(len(particles)) * 1.5
    return _eig_from_particle_gram([blocks])


def _augment_mechanics_candidates_from_probe(
    base_cands: list[dict[str, Any]],
    probe_rec: ObservedRecord,
) -> list[dict[str, Any]]:
    """Extract hidden-band frequencies from acquired wideband port tap readout (truth-free)."""
    if not probe_rec.instrument_readouts:
        return base_cands
    from organon.baselines import oracle_scientist as os_mod

    items = (
        list(probe_rec.instrument_readouts.values())
        if isinstance(probe_rec.instrument_readouts, Mapping)
        else list(probe_rec.instrument_readouts)
    )
    fields = []
    for item in items:
        spec = item.get("instrument", item)
        c, q, _, g = MechanicsExactLikelihood._parse_resonator_spec(spec)
        if "channels" in item:
            arr = np.column_stack([item["channels"]["p0"], item["channels"]["p1"], item["channels"]["p2"]])
        else:
            arr = np.asarray(item["rows"], dtype=float)
        fields.append(os_mod._recover_port_field(probe_rec.times, arr, center=c, quality=q, gain=g))
    if not fields:
        return base_cands
    field = np.hstack(fields)
    hidden_probe = field - os_mod._low_pass(field, MECH_INTERNAL_STEP)
    win = os_mod._interior(probe_rec.times.size)
    spec_fft = np.abs(np.fft.rfft(hidden_probe[win], axis=0)).sum(axis=1)
    freqs = np.fft.rfftfreq(hidden_probe[win].shape[0], d=MECH_INTERNAL_STEP)
    in_band = freqs > os_mod._BAND_EDGE
    band_spec = spec_fft[in_band]
    if band_spec.size == 0:
        return base_cands
    order = np.argsort(band_spec)[::-1]
    thresh = 0.15 * float(band_spec[order[0]])
    hidden_rates: list[float] = []
    for pos, val in zip(order, freqs[in_band][order], strict=True):
        if band_spec[pos] < thresh:
            break
        if all(abs(val - prev) > 1.5 for prev in hidden_rates):
            hidden_rates.append(float(val))
        if len(hidden_rates) == 4:
            break
    hidden_rates.sort()

    augmented = list(base_cands)
    for a in range(4):
        for r in hidden_rates:
            augmented.insert(
                0,
                {
                    "duration": 6.0, "step": MECH_INTERNAL_STEP, "sample_every": 1,
                    "drive_amplitude": 1.0, "drive_rate": float(r), "actuator": a,
                    "impulse": 0.0, "initial_scale": 0.0,
                },
            )
    return augmented
