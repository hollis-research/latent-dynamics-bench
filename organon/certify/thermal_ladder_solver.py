"""Exact AR(1) likelihood, prior-safe A(D), and rule-card-only C3 BOED for Thermal ladder levels."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from decimal import Decimal
import json
import math
import time
from typing import Any

import numpy as np
from scipy.optimize import least_squares
from scipy.special import ndtr

from organon import v1
from organon.gyms import thermal as thermal_base
from organon.gyms.thermal_ladder import (
    BAND_SECTORS,
    CASE_STEPS,
    MAX_MEMBERS,
    MECHANISMS,
    ThermalLadderModule,
    ThermalLevelConfig,
    _vectorized_rc_response,
)

from .likelihood import (
    ExactLikelihoodModel,
    ObservedRecord,
    ar1_kalman_gram_and_quad,
    ar1_kalman_whiten,
    trace_log_likelihood_ar1,
    trace_log_likelihood_white,
)


def _probit_u(z: np.ndarray | float, lo: float, hi: float) -> np.ndarray | float:
    return lo + (hi - lo) * ndtr(z)


def _canonical_json(value: Any) -> str:
    return json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False)


def _mh_sample_posterior(
    rng: np.random.Generator,
    log_post_fn: Any,
    z_init: np.ndarray,
    fisher: np.ndarray,
    n_draws: int,
    *,
    burn: int = 80,
    thin: int = 12,
    bounds: float = 3.8,
) -> np.ndarray:
    """Exact preconditioned Random-Walk Metropolis-Hastings sampler on standard-normal z-space.

    Uses the local Fisher/Hessian inverse as a proposal preconditioner (Robbins-Monro
    step-size adaptation during burn-in, frozen during sampling for exact detailed balance).
    """
    d = len(z_init)
    if d == 0:
        return np.zeros((n_draws, 0), dtype=float)
    prec = np.eye(d, dtype=float) + 0.5 * (fisher + fisher.T)
    try:
        cov = np.linalg.inv(prec)
    except np.linalg.LinAlgError:
        cov = np.linalg.pinv(prec)
    cov = 0.5 * (cov + cov.T)
    evals, evecs = np.linalg.eigh(cov)
    evals = np.maximum(evals, 1e-8)
    chol = evecs @ np.diag(np.sqrt(evals))

    step_scale = 2.38 / math.sqrt(max(1, d))
    z_cur = np.clip(np.asarray(z_init, dtype=float).copy(), -bounds, bounds)
    lp_cur = float(log_post_fn(z_cur))
    if not math.isfinite(lp_cur):
        z_cur = np.zeros(d, dtype=float)
        lp_cur = float(log_post_fn(z_cur))

    # Burn-in with Robbins-Monro step-scale adaptation targeting ~0.28 acceptance
    acc_window = 0
    for step in range(burn):
        z_prop = z_cur + step_scale * (chol @ rng.normal(0.0, 1.0, size=d))
        if np.all(np.abs(z_prop) <= bounds):
            lp_prop = float(log_post_fn(z_prop))
            if math.isfinite(lp_prop) and math.log(max(rng.random(), 1e-300)) < (lp_prop - lp_cur):
                z_cur = z_prop
                lp_cur = lp_prop
                acc_window += 1
        if (step + 1) % 20 == 0:
            rate = acc_window / 20.0
            if rate < 0.18:
                step_scale *= 0.72
            elif rate > 0.42:
                step_scale *= 1.32
            step_scale = float(np.clip(step_scale, 0.05, 3.0))
            acc_window = 0

    # Frozen-proposal sampling for exact stationary posterior draws
    draws = np.empty((n_draws, d), dtype=float)
    for idx in range(n_draws):
        for _ in range(thin):
            z_prop = z_cur + step_scale * (chol @ rng.normal(0.0, 1.0, size=d))
            if np.all(np.abs(z_prop) <= bounds):
                lp_prop = float(log_post_fn(z_prop))
                if math.isfinite(lp_prop) and math.log(max(rng.random(), 1e-300)) < (lp_prop - lp_cur):
                    z_cur = z_prop
                    lp_cur = lp_prop
        draws[idx] = z_cur
    return draws


def _eig_psd(grams: Sequence[Mapping[str, np.ndarray]]) -> float:
    if not grams:
        return 0.0
    merged: dict[str, np.ndarray] = {}
    for gmap in grams:
        for k, mat in gmap.items():
            merged[k] = merged[k] + mat if k in merged else mat.copy()
    eig = 0.0
    for k, total in merged.items():
        sym = 0.5 * (total + total.T)
        if not np.all(np.isfinite(sym)):
            continue
        vals = np.linalg.eigvalsh(sym)
        # Each single bias cell has at most 3 local parameters (dx, strength, width)
        if k.startswith("cell_") and vals.size > 3:
            vals = vals[-3:]
        eig += 0.5 * float(np.sum(np.log1p(np.maximum(vals, 0.0))))
    return eig


class ThermalLadderLikelihood(ExactLikelihoodModel):
    """Exact AR(1) + white Gaussian log-likelihood for any ThermalLadderModule."""

    gym_name = "thermal"

    def __init__(self, module: ThermalLadderModule, level_spec: Any | None = None) -> None:
        super().__init__(level_spec)
        self.module = module
        self.cfg = module.config

    def _as_member(self, params: Any) -> dict[str, Any]:
        if isinstance(params, Mapping):
            if "members" in params:
                return dict(params["members"][0])
            if "nodes" in params:
                return dict(params)
        if hasattr(params, "transition_centers"):
            return self.module.oracle_predictor(params)["members"][0]
        raise TypeError("unsupported params for ThermalLadderLikelihood")

    def predict_channels(
        self,
        params: Any,
        config: Mapping[str, Any],
        *,
        instrument: Mapping[str, Any] | None = None,
    ) -> dict[str, np.ndarray]:
        member = self._as_member(params)
        checked = self.module.validate_experiment({k: v for k, v in config.items() if k != "episode_seed"})
        inst = self.module.validate_instrument(instrument) if instrument is not None else None
        arr = self.module._predict_member(member, checked, instrument=inst)
        return {"differential_k": arr[:, 0], "expansion": arr[:, 1], "isolated_k": arr[:, 2]}

    def record_log_likelihood(self, params: Any, record: ObservedRecord) -> float:
        checked = self.module.validate_experiment({k: v for k, v in record.config.items() if k != "episode_seed"})
        proto = checked["protocol"]
        inst = record.instrument
        if isinstance(inst, Sequence) and not isinstance(inst, (str, bytes)):
            inst = inst[0] if inst else None
        inst = self.module.validate_instrument(inst) if inst is not None else None
        inst_kind = inst["kind"] if inst is not None else None
        pred = self.predict_channels(params, checked, instrument=inst)
        cfg = self.cfg

        if inst_kind == "emissivity_probe":
            ll = 0.0
            for ch in ("differential_k", "isolated_k"):
                if ch in record.channels:
                    ll += trace_log_likelihood_ar1(
                        record.channels[ch] - pred[ch], cfg.emissivity_noise, cfg.emissivity_drift, cfg.drift_rho
                    )
            return float(ll)

        if proto in ("coarse", "locator"):
            if inst_kind is not None:
                return 0.0
            sigma = cfg.coarse_noise if proto == "coarse" else cfg.locator_noise
            return float(trace_log_likelihood_white(record.channels["expansion"] - pred["expansion"], sigma))

        if proto == "static_soak":
            cs = math.sqrt(cfg.n_cells)
            sw = cfg.thermopile_noise if inst_kind == "resolved_thermopile" else cfg.thermal_noise * cs
            sd = cfg.thermopile_drift if inst_kind == "resolved_thermopile" else cfg.thermal_drift * cs
            ll = 0.0
            for ch in ("differential_k", "isolated_k"):
                if ch in record.channels:
                    ll += trace_log_likelihood_ar1(record.channels[ch] - pred[ch], sw, sd, cfg.drift_rho)
            return float(ll)

        n_steps = len(checked["power_w"])
        if inst_kind in ("resolved_thermopile", "band_thermopile"):
            sw = cfg.thermopile_noise if inst_kind == "resolved_thermopile" else cfg.band_thermopile_noise
            sd = cfg.thermopile_drift if inst_kind == "resolved_thermopile" else cfg.band_thermopile_drift
            ll = 0.0
            for ch in ("differential_k", "isolated_k"):
                if ch not in record.channels:
                    continue
                resid = record.channels[ch] - pred[ch]
                n_segs = max(1, resid.size // n_steps)
                for seg in resid.reshape(n_segs, n_steps):
                    ll += trace_log_likelihood_ar1(seg, sw, sd, cfg.drift_rho)
            return float(ll)

        scale = 1.0 if proto == "pulse" else (math.sqrt(cfg.band_cells) if proto == "sector_sweep" else math.sqrt(cfg.n_cells))
        sw = cfg.thermal_noise * scale
        sd = cfg.thermal_drift * scale
        ll = 0.0
        for ch in ("differential_k", "isolated_k"):
            if ch in record.channels:
                ll += trace_log_likelihood_ar1(record.channels[ch] - pred[ch], sw, sd, cfg.drift_rho)
        return float(ll)


# =============================================================================
# RULE-CARD-ONLY PRIOR & BAYESIAN POSTERIOR SOLVER FOR THERMAL LADDER
# =============================================================================

def _baseline_dim(cfg: ThermalLevelConfig) -> int:
    return 9 + 2 * cfg.n_internal_masses


def _host_configurations(n_masses: int) -> tuple[tuple[str, ...], ...]:
    if n_masses <= 0:
        return ((),)
    if n_masses == 1:
        return (("specimen",), ("reference",))
    if n_masses == 2:
        return (("specimen", "specimen"), ("specimen", "reference"), ("reference", "reference"))
    out = []
    for k_spec in range(n_masses + 1):
        out.append(("specimen",) * k_spec + ("reference",) * (n_masses - k_spec))
    return tuple(out)


def _decode_baseline(
    cfg: ThermalLevelConfig,
    z: np.ndarray,
    mass_hosts: tuple[str, ...],
    iso_host: str = "specimen",
) -> tuple[float, float, float, float, float, float, float, float, float, float, tuple[tuple[str, float, float], ...]]:
    spec_c = float(_probit_u(z[0], *cfg.specimen_cap_range))
    spec_g = float(_probit_u(z[1], *cfg.specimen_loss_range))
    ref_c = float(_probit_u(z[2], *cfg.reference_cap_range))
    ref_g = float(_probit_u(z[3], *cfg.reference_loss_range))
    iso_c = float(_probit_u(z[4], *cfg.isolated_cap_range))
    iso_g = float(_probit_u(z[5], *cfg.isolated_loss_range))
    e_sr = float(_probit_u(z[6], *cfg.edge_sr_range))
    e_iso = float(_probit_u(z[7], *cfg.edge_iso_range))
    e_si = e_iso if iso_host == "specimen" else 0.0
    e_ri = e_iso if iso_host == "reference" else 0.0
    gain = float(_probit_u(z[8], *cfg.gain_range))
    masses = []
    for j in range(cfg.n_internal_masses):
        mc = float(_probit_u(z[9 + 2 * j], *cfg.mass_cap_range))
        mk = float(_probit_u(z[10 + 2 * j], *cfg.mass_cond_range))
        masses.append((mass_hosts[j], mc, mk))
    return spec_c, spec_g, ref_c, ref_g, iso_c, iso_g, e_sr, e_si, e_ri, gain, tuple(masses)


def _assemble_member(
    cfg: ThermalLevelConfig,
    base_z: np.ndarray,
    mass_hosts: tuple[str, ...],
    iso_host: str,
    transitions: list[dict[str, Any]],
) -> dict[str, Any]:
    spec_c, spec_g, ref_c, ref_g, iso_c, iso_g, e_sr, e_si, e_ri, gain, masses = _decode_baseline(
        cfg, base_z, mass_hosts, iso_host
    )
    edges = []
    if e_sr > 0.0:
        edges.append({"a": "specimen", "b": "reference", "conductance": e_sr})
    if e_si > 0.0:
        edges.append({"a": "specimen", "b": "isolated", "conductance": e_si})
    if e_ri > 0.0:
        edges.append({"a": "reference", "b": "isolated", "conductance": e_ri})
    member: dict[str, Any] = {
        "nodes": [
            {"id": "specimen", "capacity": spec_c, "loss": spec_g},
            {"id": "reference", "capacity": ref_c, "loss": ref_g},
            {"id": "isolated", "capacity": iso_c, "loss": iso_g},
        ],
        "edges": edges,
        "gain": gain,
        "transitions": transitions,
    }
    if cfg.max_internal_masses_grammar > 0:
        member["internal_masses"] = [{"host": h, "capacity": mc, "conductance": mk} for h, mc, mk in masses]
    if cfg.max_nonlinear_terms_grammar > 0 and cfg.nonlinear_vocabulary:
        member["nonlinear_terms"] = []
    return member


def sample_thermal_ladder_prior_member(module: ThermalLadderModule, rng: np.random.Generator) -> dict[str, Any]:
    """Sample a single Thermal ladder member strictly from the rule-card prior."""
    cfg = module.config
    base_z = rng.normal(0.0, 1.0, size=_baseline_dim(cfg))
    iso_host = "specimen" if int(rng.integers(0, 2)) == 0 else "reference"
    mass_hosts = tuple("specimen" if int(rng.integers(0, 2)) == 0 else "reference" for _ in range(cfg.n_internal_masses))
    sector_counts = np.zeros(cfg.n_sectors, dtype=int)
    chosen: list[int] = []
    avail = list(range(cfg.n_cells))
    rng.shuffle(avail)
    for cell in avail:
        sec = cell // cfg.sector_size
        if sector_counts[sec] < cfg.max_transitions_per_sector:
            chosen.append(cell)
            sector_counts[sec] += 1
            if len(chosen) == cfg.n_transitions:
                break
    chosen.sort()
    grid = np.asarray(cfg.bias_grid, dtype=float)
    transitions = [
        {
            "class": MECHANISMS[int(rng.integers(0, 2))],
            "center_k": float(np.clip(grid[c] + rng.uniform(-cfg.dx_max, cfg.dx_max), cfg.bias_min_k, cfg.bias_max_k)),
            "strength": float(rng.uniform(*cfg.strength_range)),
            "width_k": float(rng.uniform(*cfg.width_range)),
        }
        for c in chosen
    ]
    return _assemble_member(cfg, base_z, mass_hosts, iso_host, transitions)


def _extract_resolved_observations(
    module: ThermalLadderModule,
    records: Sequence[ObservedRecord],
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    cfg = module.config
    resolved_obs: list[dict[str, Any]] = []
    other_obs: list[dict[str, Any]] = []
    for rec in records:
        exp_cfg = module.validate_experiment({k: v for k, v in rec.config.items() if k != "episode_seed"})
        proto = exp_cfg["protocol"]
        inst = rec.instrument
        if isinstance(inst, Sequence) and not isinstance(inst, (str, bytes)):
            inst = inst[0] if inst else None
        inst = module.validate_instrument(inst) if inst is not None else None
        inst_kind = inst["kind"] if inst is not None else None
        if inst_kind == "emissivity_probe" or proto == "static_soak":
            continue
        if proto == "sweep" and inst_kind == "resolved_thermopile":
            n_steps = len(exp_cfg["power_w"])
            resolved_obs.append({
                "cells": list(range(cfg.n_cells)),
                "power": np.asarray(exp_cfg["power_w"], dtype=float) / cfg.n_cells,
                "bath": float(exp_cfg["bath"]),
                "diff": np.asarray(rec.channels["differential_k"], dtype=float).reshape(cfg.n_cells, n_steps),
                "iso": np.asarray(rec.channels["isolated_k"], dtype=float).reshape(cfg.n_cells, n_steps),
                "sw": cfg.thermopile_noise,
                "sd": cfg.thermopile_drift,
            })
        elif proto == "sweep" and inst_kind == "band_thermopile":
            band = int(inst["band"])
            b0 = band * cfg.band_cells
            n_steps = len(exp_cfg["power_w"])
            resolved_obs.append({
                "cells": list(range(b0, b0 + cfg.band_cells)),
                "power": np.asarray(exp_cfg["power_w"], dtype=float) / cfg.n_cells,
                "bath": float(exp_cfg["bath"]),
                "diff": np.asarray(rec.channels["differential_k"], dtype=float).reshape(cfg.band_cells, n_steps),
                "iso": np.asarray(rec.channels["isolated_k"], dtype=float).reshape(cfg.band_cells, n_steps),
                "sw": cfg.band_thermopile_noise,
                "sd": cfg.band_thermopile_drift,
            })
        elif proto == "sector_sweep" and inst_kind in ("resolved_thermopile", "band_thermopile"):
            band = int(exp_cfg["band"])
            if inst_kind == "band_thermopile" and int(inst["band"]) != band:
                continue
            b0 = band * cfg.band_cells
            n_steps = len(exp_cfg["power_w"])
            resolved_obs.append({
                "cells": list(range(b0, b0 + cfg.band_cells)),
                "power": np.asarray(exp_cfg["power_w"], dtype=float) / cfg.band_cells,
                "bath": float(exp_cfg["bath"]),
                "diff": np.asarray(rec.channels["differential_k"], dtype=float).reshape(cfg.band_cells, n_steps),
                "iso": np.asarray(rec.channels["isolated_k"], dtype=float).reshape(cfg.band_cells, n_steps),
                "sw": cfg.thermopile_noise if inst_kind == "resolved_thermopile" else cfg.band_thermopile_noise,
                "sd": cfg.thermopile_drift if inst_kind == "resolved_thermopile" else cfg.band_thermopile_drift,
            })
        elif proto == "pulse":
            cell_idx = int(np.argmin(np.abs(np.asarray(cfg.bias_grid) - exp_cfg["bias_k"])))
            n_steps = len(exp_cfg["power_w"])
            sw = cfg.thermopile_noise if inst_kind == "resolved_thermopile" else (
                cfg.band_thermopile_noise if inst_kind == "band_thermopile" else cfg.thermal_noise
            )
            sd = cfg.thermopile_drift if inst_kind == "resolved_thermopile" else (
                cfg.band_thermopile_drift if inst_kind == "band_thermopile" else cfg.thermal_drift
            )
            resolved_obs.append({
                "cells": [cell_idx],
                "power": np.asarray(exp_cfg["power_w"], dtype=float),
                "bath": float(exp_cfg["bath"]),
                "diff": np.asarray(rec.channels["differential_k"], dtype=float).reshape(1, n_steps),
                "iso": np.asarray(rec.channels["isolated_k"], dtype=float).reshape(1, n_steps),
                "sw": sw,
                "sd": sd,
            })
        else:
            other_obs.append({"cfg": exp_cfg, "rec": rec, "inst": inst})
    return resolved_obs, other_obs


_ALPHA_PRIOR_CACHE: dict[tuple[float, float, float, float, float], tuple[np.ndarray, np.ndarray]] = {}


def _alpha_log_prior_table(cfg: ThermalLevelConfig) -> tuple[np.ndarray, np.ndarray]:
    """Exact pushforward log-density table for alpha = s * cos^2(pi*dx / (2*w))."""
    key = (*cfg.strength_range, *cfg.width_range, float(cfg.dx_max))
    cached = _ALPHA_PRIOR_CACHE.get(key)
    if cached is not None:
        return cached
    rng = np.random.default_rng(20261206)
    n_mc = 80_000
    s = rng.uniform(*cfg.strength_range, size=n_mc)
    w = rng.uniform(*cfg.width_range, size=n_mc)
    dx = rng.uniform(-cfg.dx_max, cfg.dx_max, size=n_mc)
    ratio = np.abs(dx) / np.maximum(w, 1e-6)
    act = np.where(ratio < 1.0, np.cos(0.5 * math.pi * np.minimum(ratio, 1.0)) ** 2, 0.0)
    alpha = s * act
    lo = max(0.05, float(np.min(alpha)))
    hi = float(cfg.strength_range[1])
    edges = np.linspace(lo, hi, 201)
    hist, _ = np.histogram(alpha, bins=edges, density=True)
    # Light 3-point smoothing to prevent zero-count bins while keeping exact shape
    kernel = np.array([0.2, 0.6, 0.2], dtype=float)
    smooth = np.convolve(hist, kernel, mode="same")
    smooth = np.maximum(smooth, 1e-6)
    centers = 0.5 * (edges[:-1] + edges[1:])
    log_pdf = np.log(smooth)
    _ALPHA_PRIOR_CACHE[key] = (centers, log_pdf)
    return centers, log_pdf


def _alpha_log_prior(cfg: ThermalLevelConfig, alphas: np.ndarray) -> float:
    centers, log_pdf = _alpha_log_prior_table(cfg)
    lo, hi = float(centers[0]), float(centers[-1])
    if np.any(alphas < lo) or np.any(alphas > hi):
        return -1e12
    return float(np.sum(np.interp(alphas, centers, log_pdf)))


def _baseline_box_bounds(cfg: ThermalLevelConfig) -> tuple[np.ndarray, np.ndarray]:
    """Lower and upper box bounds for the D = 8 + 2*n_masses unscaled RC parameters."""
    lo = [
        cfg.specimen_cap_range[0], cfg.specimen_loss_range[0],
        cfg.reference_cap_range[0], cfg.reference_loss_range[0],
        cfg.isolated_cap_range[0], cfg.isolated_loss_range[0],
        cfg.edge_sr_range[0], cfg.edge_iso_range[0],
    ]
    hi = [
        cfg.specimen_cap_range[1], cfg.specimen_loss_range[1],
        cfg.reference_cap_range[1], cfg.reference_loss_range[1],
        cfg.isolated_cap_range[1], cfg.isolated_loss_range[1],
        cfg.edge_sr_range[1], cfg.edge_iso_range[1],
    ]
    for _ in range(cfg.n_internal_masses):
        lo.extend([cfg.mass_cap_range[0], cfg.mass_cond_range[0]])
        hi.extend([cfg.mass_cap_range[1], cfg.mass_cond_range[1]])
    return np.asarray(lo, dtype=float), np.asarray(hi, dtype=float)


def _gauge_orbit_log_prior(cfg: ThermalLevelConfig, theta: np.ndarray) -> tuple[float, float, float]:
    """Exact marginal log-prior over gain g in [g_lo, g_hi] for gauge-fixed theta (gain=1).

    Under scaling (theta_phys = g * theta, gain = g), all differential_k traces are
    strictly invariant. Integrating the uniform box prior over g yields
    p(theta) propto (g_max^D - g_min^D) / D on the feasible interval [g_min, g_max].
    """
    lo, hi = _baseline_box_bounds(cfg)
    if np.any(theta <= 1e-6):
        return -1e12, 1.0, 0.0
    g_min = max(float(cfg.gain_range[0]), float(np.max(lo / theta)))
    g_max = min(float(cfg.gain_range[1]), float(np.min(hi / theta)))
    if g_max <= g_min + 1e-12:
        return -1e12, g_min, g_max
    d = len(theta)
    # Numerically stable log(g_max^d - g_min^d)
    log_gmax = math.log(g_max)
    ratio = (g_min / g_max) ** d
    lp = d * log_gmax + math.log1p(-min(ratio, 1.0 - 1e-15))
    return lp, g_min, g_max


def _decode_gauge_baseline(
    cfg: ThermalLevelConfig,
    theta: np.ndarray,
    mass_hosts: tuple[str, ...],
    iso_host: str,
) -> tuple[float, float, float, float, float, float, float, float, float, float, tuple[tuple[str, float, float], ...]]:
    spec_c, spec_g, ref_c, ref_g, iso_c, iso_g, e_sr, e_iso = (float(x) for x in theta[:8])
    e_si = e_iso if iso_host == "specimen" else 0.0
    e_ri = e_iso if iso_host == "reference" else 0.0
    masses = tuple(
        (mass_hosts[j], float(theta[8 + 2 * j]), float(theta[9 + 2 * j]))
        for j in range(cfg.n_internal_masses)
    )
    return spec_c, spec_g, ref_c, ref_g, iso_c, iso_g, e_sr, e_si, e_ri, 1.0, masses


def _assemble_gauge_member(
    cfg: ThermalLevelConfig,
    theta: np.ndarray,
    mass_hosts: tuple[str, ...],
    iso_host: str,
    transitions: list[dict[str, Any]],
    rng: np.random.Generator | None = None,
) -> dict[str, Any]:
    """Scale gauge-fixed theta by a valid gain g in [g_min, g_max] to emit a legal member."""
    lp, g_min, g_max = _gauge_orbit_log_prior(cfg, theta)
    lo, hi = _baseline_box_bounds(cfg)
    if lp > -1e11 and g_max > g_min:
        if rng is not None:
            d = len(theta)
            u = float(rng.random())
            g = (g_min**d + u * (g_max**d - g_min**d)) ** (1.0 / d)
        else:
            g = 0.5 * (g_min + g_max)
        phys = np.clip(g * theta, lo, hi)
    else:
        g = 1.0
        phys = np.clip(theta, lo, hi)
    spec_c, spec_g, ref_c, ref_g, iso_c, iso_g, e_sr, e_iso = (float(x) for x in phys[:8])
    e_si = e_iso if iso_host == "specimen" else 0.0
    e_ri = e_iso if iso_host == "reference" else 0.0
    edges = []
    if e_sr > 0.0:
        edges.append({"a": "specimen", "b": "reference", "conductance": e_sr})
    if e_si > 0.0:
        edges.append({"a": "specimen", "b": "isolated", "conductance": e_si})
    if e_ri > 0.0:
        edges.append({"a": "reference", "b": "isolated", "conductance": e_ri})
    member: dict[str, Any] = {
        "nodes": [
            {"id": "specimen", "capacity": spec_c, "loss": spec_g},
            {"id": "reference", "capacity": ref_c, "loss": ref_g},
            {"id": "isolated", "capacity": iso_c, "loss": iso_g},
        ],
        "edges": edges,
        "gain": float(np.clip(g, cfg.gain_range[0], cfg.gain_range[1])),
        "transitions": transitions,
    }
    if cfg.max_internal_masses_grammar > 0:
        member["internal_masses"] = [
            {"host": mass_hosts[j], "capacity": float(phys[8 + 2 * j]), "conductance": float(phys[9 + 2 * j])}
            for j in range(cfg.n_internal_masses)
        ]
    return member


def _mh_sample_general(
    rng: np.random.Generator,
    log_post_fn: Any,
    x_init: np.ndarray,
    cov_init: np.ndarray,
    lo: np.ndarray,
    hi: np.ndarray,
    n_draws: int,
    *,
    burn: int = 160,
    thin: int = 12,
    n_chains: int = 4,
) -> np.ndarray:
    """Exact preconditioned multi-chain Random-Walk Metropolis-Hastings on bounded space.

    Runs ``n_chains`` independent chains from dispersed initializations around ``x_init``
    to gather a posterior pool of ``max(n_draws * 4, 32)`` stationary draws, then selects
    ``n_draws`` quantile-stratified draws along the pool's leading principal axis to reduce
    small-ensemble CRPS Monte Carlo variance without introducing Gaussian/Laplace bias.
    """
    d = len(x_init)
    if d == 0:
        return np.zeros((n_draws, 0), dtype=float)
    cov = 0.5 * (cov_init + cov_init.T)
    evals, evecs = np.linalg.eigh(cov)
    evals = np.maximum(evals, 1e-10)
    chol = evecs @ np.diag(np.sqrt(evals))

    n_chains_eff = max(1, int(n_chains))
    pool_target = max(int(n_draws) * 4, 32)
    per_chain = max(1, math.ceil(pool_target / n_chains_eff))
    base_scale = 2.38 / math.sqrt(max(1, d))
    x_center = np.clip(np.asarray(x_init, dtype=float).copy(), lo + 1e-9, hi - 1e-9)
    lp_center = float(log_post_fn(x_center))
    if not math.isfinite(lp_center) or lp_center <= -1e11:
        x_center = 0.5 * (lo + hi)
        lp_center = float(log_post_fn(x_center))

    pool: list[np.ndarray] = []
    for c_idx in range(n_chains_eff):
        step_scale = base_scale
        if c_idx == 0:
            x_cur = x_center.copy()
            lp_cur = lp_center
        else:
            x_try = x_center + 0.5 * (chol @ rng.normal(0.0, 1.0, size=d))
            if np.all(x_try >= lo) and np.all(x_try <= hi):
                lp_try = float(log_post_fn(x_try))
                if math.isfinite(lp_try) and lp_try > -1e11:
                    x_cur, lp_cur = x_try, lp_try
                else:
                    x_cur, lp_cur = x_center.copy(), lp_center
            else:
                x_cur, lp_cur = x_center.copy(), lp_center

        acc_window = 0
        for step in range(burn):
            x_prop = x_cur + step_scale * (chol @ rng.normal(0.0, 1.0, size=d))
            if np.all(x_prop >= lo) and np.all(x_prop <= hi):
                lp_prop = float(log_post_fn(x_prop))
                if math.isfinite(lp_prop) and lp_prop > -1e11 and math.log(max(rng.random(), 1e-300)) < (lp_prop - lp_cur):
                    x_cur = x_prop
                    lp_cur = lp_prop
                    acc_window += 1
            if (step + 1) % 25 == 0:
                rate = acc_window / 25.0
                if rate < 0.16:
                    step_scale *= 0.72
                elif rate > 0.40:
                    step_scale *= 1.32
                step_scale = float(np.clip(step_scale, 0.02, 3.0))
                acc_window = 0

        for _ in range(per_chain):
            for _ in range(thin):
                x_prop = x_cur + step_scale * (chol @ rng.normal(0.0, 1.0, size=d))
                if np.all(x_prop >= lo) and np.all(x_prop <= hi):
                    lp_prop = float(log_post_fn(x_prop))
                    if math.isfinite(lp_prop) and lp_prop > -1e11 and math.log(max(rng.random(), 1e-300)) < (lp_prop - lp_cur):
                        x_cur = x_prop
                        lp_cur = lp_prop
            pool.append(x_cur.copy())

    arr = np.vstack(pool)
    if len(arr) <= n_draws:
        return arr[:n_draws]
    centered = arr - np.mean(arr, axis=0, keepdims=True)
    _, _, vt = np.linalg.svd(centered, full_matrices=False)
    proj = centered @ vt[0]
    order = np.argsort(proj)
    q_idx = np.clip(np.rint(((np.arange(n_draws) + 0.5) / n_draws) * (len(arr) - 1)).astype(int), 0, len(arr) - 1)
    return arr[order[q_idx]]


def _fit_baseline_network(
    cfg: ThermalLevelConfig,
    resolved_obs: Sequence[dict[str, Any]],
    other_obs: Sequence[dict[str, Any]],
    rng: np.random.Generator,
    active_cells: set[int] | None = None,
) -> tuple[np.ndarray, np.ndarray, tuple[str, ...], str, list[tuple[np.ndarray, float, np.ndarray, float, float]]]:
    """Fit gauge-fixed baseline coupled RC network + internal masses on differential_k."""
    lo_box, hi_box = _baseline_box_bounds(cfg)
    d_base = len(lo_box)
    # Gauge-fixed box bounds: theta = theta_phys / g, g in [g_lo, g_hi]
    theta_lo = lo_box / float(cfg.gain_range[1])
    theta_hi = hi_box / float(cfg.gain_range[0])

    # Each block: (power, bath, y_diff, sw, sd)
    bg_blocks: list[tuple[np.ndarray, float, np.ndarray, float, float]] = []

    has_multi_bg = any(len(obs["cells"]) >= 8 for obs in resolved_obs)
    for obs in resolved_obs:
        cells = obs["cells"]
        if len(cells) >= 8:
            if active_cells is None:
                med_diff = np.median(obs["diff"], axis=0)
                eff_n = max(1.0, 0.65 * len(cells))
                bg_blocks.append((
                    obs["power"], obs["bath"], med_diff,
                    obs["sw"] / math.sqrt(eff_n), obs["sd"] / math.sqrt(eff_n),
                ))
            else:
                bg_idx = [i for i, c in enumerate(cells) if c not in active_cells]
                if bg_idx:
                    mean_diff = np.mean(obs["diff"][bg_idx], axis=0)
                    eff_n = float(len(bg_idx))
                    bg_blocks.append((
                        obs["power"], obs["bath"], mean_diff,
                        obs["sw"] / math.sqrt(eff_n), obs["sd"] / math.sqrt(eff_n),
                    ))
        elif len(cells) == 1 and (
            (active_cells is not None and cells[0] not in active_cells)
            or (not has_multi_bg and active_cells is None)
        ):
            bg_blocks.append((obs["power"], obs["bath"], obs["diff"][0], obs["sw"], obs["sd"]))

    if not bg_blocks:
        for item in other_obs:
            ecfg = item["cfg"]
            if ecfg["protocol"] in ("sweep", "sector_sweep") and item["inst"] is None:
                n_c = cfg.n_cells if ecfg["protocol"] == "sweep" else cfg.band_cells
                pw = np.asarray(ecfg["power_w"], dtype=float) / n_c
                y_d = np.asarray(item["rec"].channels["differential_k"], dtype=float) / n_c
                bg_blocks.append((
                    pw, float(ecfg["bath"]), y_d,
                    cfg.thermal_noise / math.sqrt(n_c) * 2.0,
                    cfg.thermal_drift / math.sqrt(n_c) * 2.0,
                ))

    host_options = _host_configurations(cfg.n_internal_masses)
    iso_options = ("specimen", "reference")
    theta_mid = 0.5 * (lo_box + hi_box)
    if not bg_blocks:
        pick_m = host_options[int(rng.integers(0, len(host_options)))]
        pick_i = iso_options[int(rng.integers(0, 2))]
        return theta_mid, np.diag(((hi_box - lo_box) / 4.0) ** 2), pick_m, pick_i, bg_blocks

    b_dummy = np.array([cfg.bias_start_k], dtype=float)
    prior_scale = 0.5 * (hi_box - lo_box)
    best_ev = -1e18
    best_out: tuple[np.ndarray, np.ndarray, tuple[str, ...], str] | None = None

    for iso_h in iso_options:
        for hosts in host_options:
            def resid_base(theta: np.ndarray, _hosts: tuple[str, ...] = hosts, _ih: str = iso_h) -> np.ndarray:
                spec_c, spec_g, ref_c, ref_g, iso_c, iso_g, e_sr, e_si, e_ri, gain, masses = _decode_gauge_baseline(
                    cfg, theta, _hosts, _ih
                )
                # Weak Gaussian centering inside box for optimizer stability; exact box prior enforced in MH
                parts = [(theta - theta_mid) / (2.5 * prior_scale)]
                for pw, bath, y_d, sw, sd in bg_blocks:
                    pd, _pi = _vectorized_rc_response(
                        b_dummy, pw, bath, spec_c, spec_g, ref_c, ref_g, iso_c, iso_g, e_sr, e_si, e_ri, masses, [], gain
                    )
                    parts.append(ar1_kalman_whiten(y_d - pd[0], sw, sd, cfg.drift_rho))
                return np.concatenate(parts)

            starts = [theta_mid.copy()]
            if cfg.n_internal_masses > 0:
                s2 = theta_mid.copy()
                s2[8::2] = lo_box[8::2] + 0.35 * (hi_box[8::2] - lo_box[8::2])
                s2[9::2] = lo_box[9::2] + 0.65 * (hi_box[9::2] - lo_box[9::2])
                starts.append(s2)
            best_res_h = None
            for x0 in starts:
                res_try = least_squares(
                    resid_base, x0, bounds=(theta_lo, theta_hi), max_nfev=350, xtol=1e-7, ftol=1e-7
                )
                if best_res_h is None or res_try.cost < best_res_h.cost:
                    best_res_h = res_try
            assert best_res_h is not None
            res = best_res_h
            th_map = res.x.copy()
            j_data = res.jac[d_base:]
            fisher = j_data.T @ j_data if len(j_data) else np.zeros((d_base, d_base), dtype=float)
            prior_prec = np.diag(1.0 / np.maximum((0.5 * (theta_hi - theta_lo)) ** 2, 1e-6))
            prec = prior_prec + 0.5 * (fisher + fisher.T)
            sign, logdet = np.linalg.slogdet(prec)
            lp_g, _, _ = _gauge_orbit_log_prior(cfg, th_map)
            data_r = res.fun[d_base:]
            data_ll = -0.5 * float(np.dot(data_r, data_r))
            ev = data_ll + (lp_g if lp_g > -1e11 else -20.0) - (0.5 * float(logdet) if sign > 0 else 1e6)
            if ev > best_ev:
                best_ev = ev
                try:
                    cov = np.linalg.inv(prec)
                except np.linalg.LinAlgError:
                    cov = np.linalg.pinv(prec)
                best_out = (th_map, cov, hosts, iso_h)

    assert best_out is not None
    return (*best_out, bg_blocks)


def _fit_probe_u_posterior(
    module: ThermalLadderModule,
    records: Sequence[ObservedRecord],
    *,
    rng: np.random.Generator,
    max_members: int = 8,
    forced_nonlinear_kind: str | None = None,
) -> dict[str, Any]:
    """Truth-blind nonlinear-vocabulary posterior solver for Probe U.

    When ``forced_nonlinear_kind`` is ``None`` (default, blind mode), evaluates every
    candidate mechanism in ``cfg.nonlinear_vocabulary`` (plus linear-only ``""``) on
    the background cell observations by marginal likelihood (BIC/Laplace evidence),
    selects the winning mechanism strictly from data, and runs joint MAP + multi-chain
    MH posterior sampling over the full linear + nonlinear + transition parameters.

    Pass ``forced_nonlinear_kind=""`` for the linear-only ablation certificate, or
    ``forced_nonlinear_kind=cfg.nonlinear_truth_kind`` for the oracle-family certificate.
    """
    cfg = module.config
    k_members = max(1, int(max_members))
    resolved_obs, other_obs = _extract_resolved_observations(module, records)
    lo_box, hi_box = _baseline_box_bounds(cfg)
    g_lo, g_hi = float(cfg.gain_range[0]), float(cfg.gain_range[1])
    # Full (un-gauge-fixed) linear baseline: [8 + 2*n_masses] + [gain]
    lin_lo = np.concatenate([lo_box, [g_lo]])
    lin_hi = np.concatenate([hi_box, [g_hi]])
    d_lin = len(lin_lo)
    lin_mid = 0.5 * (lin_lo + lin_hi)
    lin_scale = 0.5 * (lin_hi - lin_lo)

    a_centers, _ = _alpha_log_prior_table(cfg)
    alpha_lo, alpha_hi = float(a_centers[0]), float(a_centers[-1])

    # Build background blocks from multi-cell sweeps / sector_sweeps / clean pulses
    def _build_bg(excl_cells: set[int] | None) -> list[tuple[np.ndarray, float, np.ndarray, float, float]]:
        blocks: list[tuple[np.ndarray, float, np.ndarray, float, float]] = []
        has_multi = any(len(obs["cells"]) >= 8 for obs in resolved_obs)
        for obs in resolved_obs:
            cells = obs["cells"]
            if len(cells) >= 8:
                if excl_cells is None:
                    y_m = np.median(obs["diff"], axis=0)
                    eff_n = max(1.0, 0.65 * len(cells))
                else:
                    idx = [i for i, c in enumerate(cells) if c not in excl_cells]
                    if not idx:
                        continue
                    y_m = np.mean(obs["diff"][idx], axis=0)
                    eff_n = float(len(idx))
                blocks.append((obs["power"], obs["bath"], y_m, obs["sw"] / math.sqrt(eff_n), obs["sd"] / math.sqrt(eff_n)))
            elif len(cells) == 1 and ((excl_cells is not None and cells[0] not in excl_cells) or (not has_multi and excl_cells is None)):
                blocks.append((obs["power"], obs["bath"], obs["diff"][0], obs["sw"], obs["sd"]))
        return blocks

    bg_blocks1 = _build_bg(None)
    host_options = _host_configurations(cfg.n_internal_masses)
    iso_options = ("specimen", "reference")
    if not bg_blocks1:
        members = [sample_thermal_ladder_prior_member(module, rng) for _ in range(k_members)]
        return module.validate_predictor({"members": members, "weights": [1.0 / k_members] * k_members})

    b_dummy = np.array([cfg.bias_start_k], dtype=float)
    nl_lo = np.array([0.05, 0.002], dtype=float)
    nl_hi = np.array([8.0, 0.50], dtype=float)
    nl_init = np.array([1.2, 0.025], dtype=float)

    def _decode_lin(x_lin: np.ndarray, hosts: tuple[str, ...], iso_h: str) -> tuple:
        spec_c, spec_g, ref_c, ref_g, iso_c, iso_g, e_sr, e_iso = (float(v) for v in x_lin[:8])
        e_si = e_iso if iso_h == "specimen" else 0.0
        e_ri = e_iso if iso_h == "reference" else 0.0
        masses = tuple((hosts[j], float(x_lin[8 + 2 * j]), float(x_lin[9 + 2 * j])) for j in range(cfg.n_internal_masses))
        gain = float(x_lin[-1])
        return spec_c, spec_g, ref_c, ref_g, iso_c, iso_g, e_sr, e_si, e_ri, masses, gain

    def _fit_bg_for_kind(
        kind: str,
        blocks: Sequence[tuple[np.ndarray, float, np.ndarray, float, float]],
        hosts_list: Sequence[tuple[str, ...]],
        iso_list: Sequence[str],
        max_nfev: int = 180,
    ) -> tuple[float, np.ndarray, np.ndarray, tuple[str, ...], str]:
        has_nl = bool(kind)
        x_lo = np.concatenate([lin_lo, nl_lo]) if has_nl else lin_lo
        x_hi = np.concatenate([lin_hi, nl_hi]) if has_nl else lin_hi
        x_init = np.concatenate([lin_mid, nl_init]) if has_nl else lin_mid.copy()
        d_tot = len(x_lo)
        best_ev = -1e18
        best_tuple: tuple[float, np.ndarray, np.ndarray, tuple[str, ...], str] | None = None

        for iso_h in iso_list:
            for hosts in hosts_list:
                def _res(x: np.ndarray, _h: tuple[str, ...] = hosts, _ih: str = iso_h) -> np.ndarray:
                    sc, sg, rc, rg, ic, ig, esr, esi, eri, ms, gn = _decode_lin(x[:d_lin], _h, _ih)
                    nl_t = [{"kind": kind, "strength": float(x[d_lin]), "scale": float(x[d_lin + 1])}] if has_nl else []
                    parts = [(x[:d_lin] - lin_mid) / (2.5 * lin_scale)]
                    if has_nl:
                        parts.append(np.array([(x[d_lin] - 1.5) / 3.0, (math.log(max(x[d_lin + 1], 1e-4)) - math.log(0.025)) / 2.0]))
                    for pw, bath, y_d, sw, sd in blocks:
                        pd, _pi = _vectorized_rc_response(
                            b_dummy, pw, bath, sc, sg, rc, rg, ic, ig, esr, esi, eri, ms, [], gn, nl_t
                        )
                        parts.append(ar1_kalman_whiten(y_d - pd[0], sw, sd, cfg.drift_rho))
                    return np.concatenate(parts)

                r = least_squares(_res, x_init, bounds=(x_lo, x_hi), max_nfev=max_nfev, xtol=1e-6, ftol=1e-6)
                data_r = r.fun[d_tot:]
                data_ll = -0.5 * float(np.dot(data_r, data_r))
                n_pts = max(1, len(data_r))
                bic_pen = 0.5 * (2 if has_nl else 0) * math.log(n_pts)
                ev = data_ll - bic_pen
                if ev > best_ev:
                    j_d = r.jac[d_tot:]
                    f_mat = j_d.T @ j_d if len(j_d) else np.zeros((d_tot, d_tot), dtype=float)
                    prior_p = np.diag(1.0 / np.maximum((0.5 * (x_hi - x_lo)) ** 2, 1e-6))
                    try:
                        cov = np.linalg.inv(prior_p + 0.5 * (f_mat + f_mat.T))
                    except np.linalg.LinAlgError:
                        cov = np.linalg.pinv(prior_p + 0.5 * (f_mat + f_mat.T))
                    best_ev = ev
                    best_tuple = (ev, r.x.copy(), cov, hosts, iso_h)

        assert best_tuple is not None
        return best_tuple

    # Step 1: Select discrete nonlinear mechanism (blind vocabulary search, oracle family, or linear-only)
    # Use up to 4 contrasting background blocks (sweeps + pulses) for fast screening
    screen_blocks = bg_blocks1[:2] + bg_blocks1[-2:] if len(bg_blocks1) > 4 else bg_blocks1
    if forced_nonlinear_kind is not None:
        chosen_kind = str(forced_nonlinear_kind)
        _ev, x_bg1, _cov1, mass_hosts, iso_host = _fit_bg_for_kind(
            chosen_kind, screen_blocks, host_options, iso_options, max_nfev=90
        )
    else:
        # First find best linear host topology quickly, then screen all candidate terms in vocabulary
        lin_ev, x_lin1, cov_lin1, mass_hosts, iso_host = _fit_bg_for_kind(
            "", screen_blocks, host_options, iso_options, max_nfev=60
        )
        best_kind = ""
        best_ev_all = lin_ev
        best_bg1 = (x_lin1, cov_lin1, mass_hosts, iso_host)
        for cand_kind in cfg.nonlinear_vocabulary:
            ev_k, x_k, cov_k, h_k, ih_k = _fit_bg_for_kind(
                cand_kind, screen_blocks, (mass_hosts,), (iso_host,), max_nfev=50
            )
            if ev_k > best_ev_all:
                best_ev_all = ev_k
                best_kind = cand_kind
                best_bg1 = (x_k, cov_k, h_k, ih_k)
        # Re-check all host topologies under the winning nonlinear kind
        if best_kind:
            _ev2, x_bg1, _cov1, mass_hosts, iso_host = _fit_bg_for_kind(
                best_kind, screen_blocks, host_options, iso_options, max_nfev=80
            )
        else:
            x_bg1, _cov1, mass_hosts, iso_host = best_bg1
        chosen_kind = best_kind

    has_nl = bool(chosen_kind)
    sc, sg, rc, rg, ic, ig, esr, esi, eri, ms, gn = _decode_lin(x_bg1[:d_lin], mass_hosts, iso_host)
    nl_cur = [{"kind": chosen_kind, "strength": float(x_bg1[d_lin]), "scale": float(x_bg1[d_lin + 1])}] if has_nl else []

    # Step 2: Detect active transition cells using the selected model (linear or nonlinear)
    n_cells = cfg.n_cells
    grid = np.asarray(cfg.bias_grid, dtype=float)
    cell_obs_map: dict[int, list[tuple[dict[str, Any], int]]] = {}
    for obs in resolved_obs:
        for row_i, c_idx in enumerate(obs["cells"]):
            cell_obs_map.setdefault(c_idx, []).append((obs, row_i))
    observed_cells = set(cell_obs_map.keys())

    coarse_caps: np.ndarray | None = None
    coarse_obs = [item["rec"].channels["expansion"] for item in other_obs if item["cfg"]["protocol"] == "coarse" and item["inst"] is None]
    if coarse_obs:
        rounded = np.clip(np.rint(np.mean(np.vstack(coarse_obs), axis=0)).astype(int), 0, cfg.max_transitions_per_sector)
        if int(np.sum(rounded)) == cfg.n_transitions:
            coarse_caps = rounded

    selected: list[tuple[int, int]] = []
    selected_set: set[int] = set()
    sector_counts = np.zeros(cfg.n_sectors, dtype=int)
    fitted_tr: list[dict[str, Any]] = []

    if any(len(obs["cells"]) >= 8 for obs in resolved_obs):
        # Single-pass cell residual ranking + vectorized 6-template scoring (cells are uncoupled)
        cell_err = np.zeros(n_cells, dtype=float)
        for obs in resolved_obs:
            bs = grid[obs["cells"]]
            pd, _pi = _vectorized_rc_response(
                bs, obs["power"], obs["bath"], sc, sg, rc, rg, ic, ig, esr, esi, eri, ms, [], gn, nl_cur
            )
            for row_i, c_idx in enumerate(obs["cells"]):
                wd = ar1_kalman_whiten(obs["diff"][row_i] - pd[row_i], obs["sw"], obs["sd"], cfg.drift_rho)
                cell_err[c_idx] += 0.5 * float(np.dot(wd, wd))

        # Precompute 6 template responses on 1 dummy cell (2 classes x 3 strengths) per observation
        templates = [(cls_idx, a_q) for cls_idx in range(2) for a_q in (0.65, 1.00, 1.35)]
        tmpl_preds: list[list[np.ndarray]] = []
        for obs in resolved_obs:
            obs_t = []
            for cls_idx, a_q in templates:
                tr_one = [{"class": MECHANISMS[cls_idx], "center_k": float(grid[0]), "strength": a_q, "width_k": 1.0}]
                pd_t, _ = _vectorized_rc_response(
                    np.array([float(grid[0])], dtype=float),
                    obs["power"], obs["bath"], sc, sg, rc, rg, ic, ig, esr, esi, eri, ms, tr_one, gn, nl_cur,
                )
                obs_t.append(pd_t[0])
            tmpl_preds.append(obs_t)

        # Score top candidate cells against all 6 precomputed templates (O(1) per cell!)
        ranked_cells = sorted(observed_cells, key=lambda c: float(cell_err[c]), reverse=True)[: min(len(observed_cells), 28)]
        cell_best: list[tuple[float, int, int, float]] = []
        for c_idx in ranked_cells:
            base_ll = -float(cell_err[c_idx])
            best_delta = 0.0
            best_cls, best_a = 0, 1.0
            for t_i, (cls_idx, a_q) in enumerate(templates):
                ll_try = 0.0
                for obs_idx, obs in enumerate(resolved_obs):
                    if c_idx in obs["cells"]:
                        row_i = obs["cells"].index(c_idx)
                        wd = ar1_kalman_whiten(obs["diff"][row_i] - tmpl_preds[obs_idx][t_i], obs["sw"], obs["sd"], cfg.drift_rho)
                        ll_try -= 0.5 * float(np.dot(wd, wd))
                delta = ll_try - base_ll
                if delta > best_delta:
                    best_delta = delta
                    best_cls, best_a = cls_idx, a_q
            if best_delta >= 0.5:
                cell_best.append((best_delta, c_idx, best_cls, best_a))

        cell_best.sort(key=lambda item: item[0], reverse=True)
        for _delta, c_best, cls_best, a_init in cell_best:
            if len(selected) >= cfg.n_transitions:
                break
            sec = c_best // cfg.sector_size
            cap_sec = int(coarse_caps[sec]) if coarse_caps is not None else cfg.max_transitions_per_sector
            if sector_counts[sec] >= cap_sec:
                continue
            selected.append((c_best, cls_best))
            selected_set.add(c_best)
            sector_counts[sec] += 1
            fitted_tr.append({"class": MECHANISMS[cls_best], "center_k": float(grid[c_best]), "strength": a_init, "width_k": 1.0})

    # Step 3: Refit clean background + joint MAP + exact multi-chain MH posterior sampling
    bg_blocks = _build_bg(selected_set) or bg_blocks1
    _ev_f, x_bg, cov_bg, mass_hosts, iso_host = _fit_bg_for_kind(
        chosen_kind, bg_blocks, (mass_hosts,), (iso_host,), max_nfev=120
    )
    selected.sort(key=lambda p: p[0])
    n_sel = len(selected)
    d_bg = len(x_bg)
    active_cells_sorted = [c_i for c_i, _ in selected]

    active_obs_blocks: list[tuple[np.ndarray, np.ndarray, float, np.ndarray, float, float]] = []
    for obs in resolved_obs:
        idx_map = {c: ri for ri, c in enumerate(obs["cells"])}
        present_cells = np.array([c for c in active_cells_sorted if c in idx_map], dtype=int)
        if len(present_cells) == 0:
            continue
        y_sub = np.vstack([obs["diff"][idx_map[c]] for c in present_cells])
        active_obs_blocks.append((grid[present_cells], obs["power"], obs["bath"], y_sub, obs["sw"], obs["sd"]))

    bg_lo = np.concatenate([lin_lo, nl_lo]) if has_nl else lin_lo
    bg_hi = np.concatenate([lin_hi, nl_hi]) if has_nl else lin_hi
    x_lo = np.concatenate([bg_lo, np.full(n_sel, alpha_lo, dtype=float)])
    x_hi = np.concatenate([bg_hi, np.full(n_sel, alpha_hi, dtype=float)])
    x0 = np.concatenate([np.clip(x_bg, bg_lo + 1e-6, bg_hi - 1e-6), np.full(n_sel, 0.95, dtype=float)])

    def _joint_data_res(x: np.ndarray) -> np.ndarray:
        sc_, sg_, rc_, rg_, ic_, ig_, esr_, esi_, eri_, ms_, gn_ = _decode_lin(x[:d_lin], mass_hosts, iso_host)
        nl_t = [{"kind": chosen_kind, "strength": float(x[d_lin]), "scale": float(x[d_lin + 1])}] if has_nl else []
        alphas = x[d_bg:]
        trs = [
            {"class": MECHANISMS[cls_i], "center_k": float(grid[c_i]), "strength": float(alphas[j]), "width_k": 1.0}
            for j, (c_i, cls_i) in enumerate(selected)
        ]
        pts: list[np.ndarray] = []
        for pw, bath, y_d, sw, sd in bg_blocks:
            pd, _pi = _vectorized_rc_response(b_dummy, pw, bath, sc_, sg_, rc_, rg_, ic_, ig_, esr_, esi_, eri_, ms_, [], gn_, nl_t)
            pts.append(ar1_kalman_whiten(y_d - pd[0], sw, sd, cfg.drift_rho))
        for bs, pw, bath, y_sub, sw, sd in active_obs_blocks:
            pd_w, _pi = _vectorized_rc_response(bs, pw, bath, sc_, sg_, rc_, rg_, ic_, ig_, esr_, esi_, eri_, ms_, trs, gn_, nl_t)
            for k_p in range(len(bs)):
                pts.append(ar1_kalman_whiten(y_sub[k_p] - pd_w[k_p], sw, sd, cfg.drift_rho))
        return np.concatenate(pts) if pts else np.zeros(1, dtype=float)

    def _joint_opt(x: np.ndarray) -> np.ndarray:
        reg = (x[:d_lin] - lin_mid) / (3.0 * lin_scale)
        return np.concatenate([reg, _joint_data_res(x)])

    # Fast 1D-per-transition initialization holding x_bg fixed, then joint refinement
    if n_sel > 0 and active_obs_blocks:
        sc0, sg0, rc0, rg0, ic0, ig0, esr0, esi0, eri0, ms0, gn0 = _decode_lin(x_bg[:d_lin], mass_hosts, iso_host)
        nl0 = [{"kind": chosen_kind, "strength": float(x_bg[d_lin]), "scale": float(x_bg[d_lin + 1])}] if has_nl else []
        def _tr_only(al: np.ndarray) -> np.ndarray:
            trs = [
                {"class": MECHANISMS[cls_i], "center_k": float(grid[c_i]), "strength": float(al[j]), "width_k": 1.0}
                for j, (c_i, cls_i) in enumerate(selected)
            ]
            pts = []
            for bs, pw, bath, y_sub, sw, sd in active_obs_blocks:
                pd_w, _ = _vectorized_rc_response(bs, pw, bath, sc0, sg0, rc0, rg0, ic0, ig0, esr0, esi0, eri0, ms0, trs, gn0, nl0)
                for k_p in range(len(bs)):
                    pts.append(ar1_kalman_whiten(y_sub[k_p] - pd_w[k_p], sw, sd, cfg.drift_rho))
            return np.concatenate(pts)
        r_tr = least_squares(_tr_only, np.full(n_sel, 0.95), bounds=(alpha_lo, alpha_hi), max_nfev=60, xtol=1e-4, ftol=1e-4)
        x0[d_bg:] = r_tr.x

    rj = least_squares(_joint_opt, x0, bounds=(x_lo, x_hi), max_nfev=90, xtol=1e-4, ftol=1e-4)
    x_map = rj.x.copy()
    j_d = rj.jac[d_lin:]
    f_j = j_d.T @ j_d if len(j_d) else np.zeros((len(x_lo), len(x_lo)), dtype=float)
    prior_diag = 1.0 / np.maximum((0.5 * (x_hi - x_lo)) ** 2, 1e-6)
    try:
        cov_j = np.linalg.inv(np.diag(prior_diag) + 0.5 * (f_j + f_j.T))
    except np.linalg.LinAlgError:
        cov_j = np.linalg.pinv(np.diag(prior_diag) + 0.5 * (f_j + f_j.T))

    def _joint_lp(x: np.ndarray) -> float:
        if np.any(x < x_lo) or np.any(x > x_hi):
            return -1e12
        lp_a = _alpha_log_prior(cfg, x[d_bg:]) if n_sel > 0 else 0.0
        if lp_a <= -1e11:
            return -1e12
        r = _joint_data_res(x)
        return lp_a - 0.5 * float(np.dot(r, r))

    draws = _mh_sample_general(rng, _joint_lp, x_map, cov_j, x_lo, x_hi, k_members, burn=60, thin=6, n_chains=2)
    members: list[dict[str, Any]] = []
    for m_i in range(k_members):
        xm = draws[m_i]
        sc_, sg_, rc_, rg_, ic_, ig_, esr_, esi_, eri_, ms_, gn_ = _decode_lin(xm[:d_lin], mass_hosts, iso_host)
        edges = []
        if esr_ > 0.0:
            edges.append({"a": "specimen", "b": "reference", "conductance": esr_})
        if esi_ > 0.0:
            edges.append({"a": "specimen", "b": "isolated", "conductance": esi_})
        if eri_ > 0.0:
            edges.append({"a": "reference", "b": "isolated", "conductance": eri_})
        trs_m = [
            {"class": MECHANISMS[cls_i], "center_k": float(grid[c_i]), "strength": float(np.clip(xm[d_bg + j], 0.05, 5.0)), "width_k": 1.0}
            for j, (c_i, cls_i) in enumerate(selected)
        ]
        mem: dict[str, Any] = {
            "nodes": [
                {"id": "specimen", "capacity": sc_, "loss": sg_},
                {"id": "reference", "capacity": rc_, "loss": rg_},
                {"id": "isolated", "capacity": ic_, "loss": ig_},
            ],
            "edges": edges,
            "gain": gn_,
            "transitions": trs_m,
            "internal_masses": [{"host": h, "capacity": mc, "conductance": mk} for h, mc, mk in ms_],
            "nonlinear_terms": (
                [{"kind": chosen_kind, "strength": float(xm[d_lin]), "scale": float(xm[d_lin + 1])}]
                if has_nl else []
            ),
        }
        members.append(mem)
    if k_members <= MAX_MEMBERS:
        return module.validate_predictor({"members": members, "weights": [1.0 / k_members] * k_members})
    return {"members": members, "weights": [1.0 / k_members] * k_members}


def fit_thermal_ladder_posterior(
    module: ThermalLadderModule,
    records: Sequence[ObservedRecord],
    *,
    rng: np.random.Generator,
    max_members: int = 8,
    forced_nonlinear_kind: str | None = None,
) -> dict[str, Any]:
    """Truth-blind rule-card-only Bayesian posterior predictive fit (gauge-fixed joint MH)."""
    cfg = module.config
    k_members = max(1, int(max_members))
    if not records:
        host_cycle = (
            ("specimen", "specimen"),
            ("specimen", "reference"),
            ("reference", "specimen"),
            ("reference", "reference"),
        )
        members = []
        for idx in range(k_members):
            m = sample_thermal_ladder_prior_member(module, rng)
            iso_h = "specimen" if idx % 2 == 0 else "reference"
            for e in m["edges"]:
                if "isolated" in (e["a"], e["b"]):
                    e["a"] = iso_h
                    e["b"] = "isolated"
            if "internal_masses" in m and len(m["internal_masses"]) == 2:
                mh = host_cycle[idx % 4]
                m["internal_masses"][0]["host"] = mh[0]
                m["internal_masses"][1]["host"] = mh[1]
            members.append(m)
        if k_members <= MAX_MEMBERS:
            return module.validate_predictor({"members": members, "weights": [1.0 / k_members] * k_members})
        return {"members": members, "weights": [1.0 / k_members] * k_members}

    if cfg.max_nonlinear_terms_grammar > 0 and cfg.nonlinear_vocabulary:
        return _fit_probe_u_posterior(
            module,
            records,
            rng=rng,
            max_members=k_members,
            forced_nonlinear_kind=forced_nonlinear_kind,
        )

    resolved_obs, other_obs = _extract_resolved_observations(module, records)
    lo_box, hi_box = _baseline_box_bounds(cfg)
    d_base = len(lo_box)
    theta_lo = lo_box / float(cfg.gain_range[1])
    theta_hi = hi_box / float(cfg.gain_range[0])
    a_centers, _ = _alpha_log_prior_table(cfg)
    alpha_lo = float(a_centers[0])
    alpha_hi = float(a_centers[-1])

    # Check if coarse expansion records give per-sector transition count hints
    coarse_caps: np.ndarray | None = None
    coarse_obs = [item["rec"].channels["expansion"] for item in other_obs if item["cfg"]["protocol"] == "coarse" and item["inst"] is None]
    if coarse_obs:
        mean_coarse = np.mean(np.vstack(coarse_obs), axis=0)
        rounded = np.clip(np.rint(mean_coarse).astype(int), 0, cfg.max_transitions_per_sector)
        if int(np.sum(rounded)) == cfg.n_transitions:
            coarse_caps = rounded

    th_base1, cov_base1, mass_hosts, iso_host, bg_blocks1 = _fit_baseline_network(
        cfg, resolved_obs, other_obs, rng, active_cells=None
    )
    spec_c, spec_g, ref_c, ref_g, iso_c, iso_g, e_sr, e_si, e_ri, gain, masses = _decode_gauge_baseline(
        cfg, th_base1, mass_hosts, iso_host
    )

    n_cells = cfg.n_cells
    grid = np.asarray(cfg.bias_grid, dtype=float)
    cell_obs_map: dict[int, list[tuple[dict[str, Any], int]]] = {}
    for obs in resolved_obs:
        for row_i, c_idx in enumerate(obs["cells"]):
            cell_obs_map.setdefault(c_idx, []).append((obs, row_i))
    observed_cells = set(cell_obs_map.keys())

    has_multi_cell = any(len(obs["cells"]) >= 8 for obs in resolved_obs)
    if has_multi_cell:
        s_mid = 0.5 * (cfg.strength_range[0] + cfg.strength_range[1])
        selected: list[tuple[int, int]] = []
        selected_set: set[int] = set()
        sector_counts = np.zeros(cfg.n_sectors, dtype=int)
        fitted_tr: list[dict[str, Any]] = []

        def _pred_all(trs: list[dict[str, Any]], b_params: tuple) -> list[np.ndarray]:
            sc, sg, rc, rg, ic, ig, esr, esi, eri, gn, ms = b_params
            out = []
            for obs in resolved_obs:
                bs = grid[obs["cells"]]
                pd, _pi = _vectorized_rc_response(bs, obs["power"], obs["bath"], sc, sg, rc, rg, ic, ig, esr, esi, eri, ms, trs, gn)
                out.append(pd)
            return out

        b_cur = (spec_c, spec_g, ref_c, ref_g, iso_c, iso_g, e_sr, e_si, e_ri, gain, masses)
        for _step in range(cfg.n_transitions):
            preds_cur = _pred_all(fitted_tr, b_cur)
            cell_err = np.zeros(n_cells, dtype=float)
            for obs, pd in zip(resolved_obs, preds_cur, strict=True):
                sw, sd = obs["sw"], obs["sd"]
                for row_i, c_idx in enumerate(obs["cells"]):
                    wd = ar1_kalman_whiten(obs["diff"][row_i] - pd[row_i], sw, sd, cfg.drift_rho)
                    cell_err[c_idx] += 0.5 * float(np.dot(wd, wd))

            cands_c = [
                c for c in observed_cells
                if c not in selected_set
                and sector_counts[c // cfg.sector_size] < (
                    int(coarse_caps[c // cfg.sector_size]) if coarse_caps is not None else cfg.max_transitions_per_sector
                )
            ]
            if not cands_c:
                break
            cands_c.sort(key=lambda c: float(cell_err[c]), reverse=True)

            best_delta = 0.0
            best_pick: tuple[int, int, float] | None = None
            for c_idx in cands_c[:12]:
                center_b = float(grid[c_idx])
                base_ll = -float(cell_err[c_idx])
                b_arr = np.array([center_b], dtype=float)
                for cls_idx in range(2):
                    best_q = -1e18
                    best_a = s_mid
                    for a_q in (0.45, 0.75, 1.05, 1.35):
                        tr_try = list(fitted_tr) + [{
                            "class": MECHANISMS[cls_idx],
                            "center_k": center_b,
                            "strength": a_q,
                            "width_k": 1.0,
                        }]
                        ll_try = 0.0
                        for obs, row_i in cell_obs_map[c_idx]:
                            pd_nb, _pi = _vectorized_rc_response(
                                b_arr, obs["power"], obs["bath"],
                                spec_c, spec_g, ref_c, ref_g, iso_c, iso_g, e_sr, e_si, e_ri, masses, tr_try, gain,
                            )
                            wd = ar1_kalman_whiten(obs["diff"][row_i] - pd_nb[0], obs["sw"], obs["sd"], cfg.drift_rho)
                            ll_try -= 0.5 * float(np.dot(wd, wd))
                        if ll_try > best_q:
                            best_q = ll_try
                            best_a = a_q
                    delta = best_q - base_ll
                    if delta > best_delta:
                        best_delta = delta
                        best_pick = (c_idx, cls_idx, best_a)

            if best_pick is None or best_delta < 0.5:
                break
            c_best, cls_best, a_init = best_pick
            selected.append((c_best, cls_best))
            selected_set.add(c_best)
            sector_counts[c_best // cfg.sector_size] += 1
            fitted_tr.append({
                "class": MECHANISMS[cls_best],
                "center_k": float(grid[c_best]),
                "strength": a_init,
                "width_k": 1.0,
            })

        excl = set(selected_set)
        th_base, cov_base, mass_hosts, iso_host, bg_blocks = _fit_baseline_network(
            cfg, resolved_obs, other_obs, rng, active_cells=excl
        )
        selected.sort(key=lambda p: p[0])
        n_sel = len(selected)
        active_cells_sorted = [c_i for c_i, _ in selected]
        b_dummy = np.array([cfg.bias_start_k], dtype=float)
        theta_mid = 0.5 * (lo_box + hi_box)
        prior_scale = 0.5 * (hi_box - lo_box)

        # Pre-index active cell observations for fast joint evaluation
        active_obs_blocks: list[tuple[np.ndarray, np.ndarray, float, np.ndarray, float, float]] = []
        for obs in resolved_obs:
            idx_map = {c: ri for ri, c in enumerate(obs["cells"])}
            present_idx = [j for j, c in enumerate(active_cells_sorted) if c in idx_map]
            if not present_idx:
                continue
            present_cells = np.array([active_cells_sorted[j] for j in present_idx], dtype=int)
            y_sub = np.vstack([obs["diff"][idx_map[c]] for c in present_cells])
            active_obs_blocks.append((
                grid[present_cells], obs["power"], obs["bath"], y_sub, obs["sw"], obs["sd"],
            ))

        # Joint MAP optimization in (theta_base [d_base], alpha_1..n_sel)
        x_lo = np.concatenate([theta_lo, np.full(n_sel, alpha_lo, dtype=float)])
        x_hi = np.concatenate([theta_hi, np.full(n_sel, alpha_hi, dtype=float)])
        x0 = np.concatenate([
            np.clip(th_base, theta_lo + 1e-6, theta_hi - 1e-6),
            np.full(n_sel, 0.90, dtype=float),
        ])

        def _joint_data_residuals(x: np.ndarray) -> np.ndarray:
            th = x[:d_base]
            alphas = x[d_base:]
            sc, sg, rc, rg, ic, ig, esr, esi, eri, gn, ms = _decode_gauge_baseline(cfg, th, mass_hosts, iso_host)
            trs = [
                {"class": MECHANISMS[cls_i], "center_k": float(grid[c_i]), "strength": float(alphas[j]), "width_k": 1.0}
                for j, (c_i, cls_i) in enumerate(selected)
            ]
            pts: list[np.ndarray] = []
            for pw, bath, y_d, sw, sd in bg_blocks:
                pd, _pi = _vectorized_rc_response(b_dummy, pw, bath, sc, sg, rc, rg, ic, ig, esr, esi, eri, ms, [], gn)
                pts.append(ar1_kalman_whiten(y_d - pd[0], sw, sd, cfg.drift_rho))
            for bs, pw, bath, y_sub, sw, sd in active_obs_blocks:
                pd_w, _pi = _vectorized_rc_response(bs, pw, bath, sc, sg, rc, rg, ic, ig, esr, esi, eri, ms, trs, gn)
                for k_p in range(len(bs)):
                    pts.append(ar1_kalman_whiten(y_sub[k_p] - pd_w[k_p], sw, sd, cfg.drift_rho))
            return np.concatenate(pts) if pts else np.zeros(1, dtype=float)

        def _joint_opt_res(x: np.ndarray) -> np.ndarray:
            reg = (x[:d_base] - theta_mid) / (3.0 * prior_scale)
            return np.concatenate([reg, _joint_data_residuals(x)])

        rj = least_squares(_joint_opt_res, x0, bounds=(x_lo, x_hi), max_nfev=600, xtol=1e-7, ftol=1e-7)
        x_map = rj.x.copy()
        j_data = rj.jac[d_base:]
        fisher_joint = j_data.T @ j_data if len(j_data) else np.zeros((d_base + n_sel, d_base + n_sel), dtype=float)
        prior_diag = np.concatenate([
            1.0 / np.maximum((0.5 * (theta_hi - theta_lo)) ** 2, 1e-6),
            np.full(n_sel, 1.0 / 0.16, dtype=float),
        ])
        prec_joint = np.diag(prior_diag) + 0.5 * (fisher_joint + fisher_joint.T)
        try:
            cov_joint = np.linalg.inv(prec_joint)
        except np.linalg.LinAlgError:
            cov_joint = np.linalg.pinv(prec_joint)

        # Ensure starting point is strictly inside the feasible gauge-orbit box
        if _gauge_orbit_log_prior(cfg, x_map[:d_base])[0] <= -1e11:
            x_map[:d_base] = np.clip(x_map[:d_base], lo_box + 1e-4, hi_box - 1e-4)

        def _joint_log_post(x: np.ndarray) -> float:
            lp_g, _, _ = _gauge_orbit_log_prior(cfg, x[:d_base])
            if lp_g <= -1e11:
                return -1e12
            lp_a = _alpha_log_prior(cfg, x[d_base:]) if n_sel > 0 else 0.0
            if lp_a <= -1e11:
                return -1e12
            r = _joint_data_residuals(x)
            return lp_g + lp_a - 0.5 * float(np.dot(r, r))

        # Exact joint preconditioned Metropolis-Hastings posterior draws
        joint_draws = _mh_sample_general(
            rng, _joint_log_post, x_map, cov_joint, x_lo, x_hi, k_members, burn=180, thin=20
        )

        unobserved_cells = [c for c in range(n_cells) if c not in observed_cells]
        members: list[dict[str, Any]] = []
        for m_i in range(k_members):
            th_m = joint_draws[m_i, :d_base]
            al_m = joint_draws[m_i, d_base:]
            trs_m = [
                {
                    "class": MECHANISMS[cls_i],
                    "center_k": float(grid[c_i]),
                    "strength": float(np.clip(al_m[j], 0.05, 5.0)),
                    "width_k": 1.0,
                }
                for j, (c_i, cls_i) in enumerate(selected)
            ]
            rem_slots = cfg.n_transitions - len(trs_m)
            if rem_slots > 0 and unobserved_cells:
                pool_u = list(unobserved_cells)
                rng.shuffle(pool_u)
                sc_m = sector_counts.copy()
                for c_u in pool_u:
                    if sc_m[c_u // cfg.sector_size] < cfg.max_transitions_per_sector:
                        sc_m[c_u // cfg.sector_size] += 1
                        trs_m.append({
                            "class": MECHANISMS[int(rng.integers(0, 2))],
                            "center_k": float(np.clip(grid[c_u] + rng.uniform(-cfg.dx_max, cfg.dx_max), cfg.bias_min_k, cfg.bias_max_k)),
                            "strength": float(rng.uniform(*cfg.strength_range)),
                            "width_k": float(rng.uniform(*cfg.width_range)),
                        })
                        rem_slots -= 1
                        if rem_slots == 0:
                            break
            members.append(_assemble_gauge_member(cfg, th_m, mass_hosts, iso_host, trs_m, rng=rng))
        if k_members <= MAX_MEMBERS:
            return module.validate_predictor({"members": members, "weights": [1.0 / k_members] * k_members})
        return {"members": members, "weights": [1.0 / k_members] * k_members}

    # No multi-cell observations yet: sample baseline from exact MH and transitions from prior
    b_dummy = np.array([cfg.bias_start_k], dtype=float)
    if _gauge_orbit_log_prior(cfg, th_base1)[0] <= -1e11:
        th_base1 = np.clip(th_base1, lo_box + 1e-4, hi_box - 1e-4)

    def _base_only_lp(th: np.ndarray) -> float:
        lp_g, _, _ = _gauge_orbit_log_prior(cfg, th)
        if lp_g <= -1e11:
            return -1e12
        sc, sg, rc, rg, ic, ig, esr, esi, eri, gn, ms = _decode_gauge_baseline(cfg, th, mass_hosts, iso_host)
        ll = 0.0
        for pw, bath, y_d, sw, sd in bg_blocks1:
            pd, _pi = _vectorized_rc_response(b_dummy, pw, bath, sc, sg, rc, rg, ic, ig, esr, esi, eri, ms, [], gn)
            wd = ar1_kalman_whiten(y_d - pd[0], sw, sd, cfg.drift_rho)
            ll -= 0.5 * float(np.dot(wd, wd))
        return lp_g + ll

    base_draws = _mh_sample_general(rng, _base_only_lp, th_base1, cov_base1, theta_lo, theta_hi, k_members, burn=120, thin=15)
    members = []
    for m_i in range(k_members):
        prior_m = sample_thermal_ladder_prior_member(module, rng)
        members.append(_assemble_gauge_member(cfg, base_draws[m_i], mass_hosts, iso_host, prior_m["transitions"], rng=rng))
    if k_members <= MAX_MEMBERS:
        return module.validate_predictor({"members": members, "weights": [1.0 / k_members] * k_members})
    return {"members": members, "weights": [1.0 / k_members] * k_members}


# =============================================================================
# TRUTH-BLIND C3 IDEAL OBSERVER FOR THERMAL LADDER
# =============================================================================

def _ladder_particle_gram(
    ll_model: ThermalLadderLikelihood,
    particles: Sequence[dict[str, Any]],
    weights: np.ndarray,
    config: Mapping[str, Any],
    instrument: Mapping[str, Any] | None,
) -> dict[str, np.ndarray]:
    cfg = ll_model.cfg
    proto = config["protocol"]
    inst_kind = instrument["kind"] if instrument is not None else None
    if inst_kind == "emissivity_probe" or proto == "static_soak":
        return {}
    preds = [ll_model.predict_channels(mem, config, instrument=instrument) for mem in particles]
    sw_wt = np.sqrt(np.maximum(weights, 1e-12))

    if proto == "coarse":
        if inst_kind is not None:
            return {}
        mat = np.column_stack([p["expansion"] for p in preds])
        U = (mat - (mat @ weights)[:, None]) * sw_wt[None, :]
        s2 = max(cfg.coarse_noise ** 2, 0.5 / ((cfg.max_transitions_per_sector + 1) ** 2 - 1.0))
        return {f"sec_{s}": (U[s : s + 1].T @ U[s : s + 1]) / s2 for s in range(U.shape[0])}

    if proto == "locator":
        if inst_kind is not None:
            return {}
        mat = np.column_stack([p["expansion"] for p in preds])
        U = (mat - (mat @ weights)[:, None]) * sw_wt[None, :]
        s2 = cfg.locator_noise ** 2
        return {f"sec_{int(config['sector'])}": (U.T @ U) / s2}

    n_steps = len(config["power_w"])
    blocks: dict[str, np.ndarray] = {}
    if inst_kind in ("resolved_thermopile", "band_thermopile"):
        sw = cfg.thermopile_noise if inst_kind == "resolved_thermopile" else cfg.band_thermopile_noise
        sd = cfg.thermopile_drift if inst_kind == "resolved_thermopile" else cfg.band_thermopile_drift
        cell_offset = 0
        if inst_kind == "band_thermopile":
            cell_offset = int(instrument["band"]) * cfg.band_cells
        elif proto == "sector_sweep":
            cell_offset = int(config["band"]) * cfg.band_cells
        elif proto == "pulse":
            cell_offset = int(np.argmin(np.abs(np.asarray(cfg.bias_grid) - config["bias_k"])))
        mat = np.column_stack([p["differential_k"] for p in preds])
        U = (mat - (mat @ weights)[:, None]) * sw_wt[None, :]
        n_segs = max(1, U.shape[0] // n_steps)
        for seg in range(n_segs):
            s0, s1 = seg * n_steps, (seg + 1) * n_steps
            g_seg, _ = ar1_kalman_gram_and_quad(U[s0:s1], None, sw, sd, cfg.drift_rho)
            key = f"cell_{cell_offset + seg}"
            blocks[key] = blocks[key] + g_seg if key in blocks else g_seg
        return blocks

    scale = 1.0 if proto == "pulse" else (math.sqrt(cfg.band_cells) if proto == "sector_sweep" else math.sqrt(cfg.n_cells))
    sw = cfg.thermal_noise * scale
    sd = cfg.thermal_drift * scale
    for ch in ("differential_k", "isolated_k"):
        mat = np.column_stack([p[ch] for p in preds])
        U = (mat - (mat @ weights)[:, None]) * sw_wt[None, :]
        g, _ = ar1_kalman_gram_and_quad(U, None, sw, sd, cfg.drift_rho)
        key = f"sum_{ch}"
        blocks[key] = blocks[key] + g if key in blocks else g
    return blocks


def _ladder_candidate_pool(module: ThermalLadderModule) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    cfg = module.config
    pmax = cfg.power_max_w
    sweep_waveforms = [
        ("low_bath_double", 0.65, [pmax] * 12 + [0.0] * 6 + [pmax] * 12 + [0.0] * 6),
        ("high_bath_long", 1.32, [pmax] * 22 + [0.0] * 14),
        ("mid_bath_double", 0.95, [pmax] * 10 + [0.0] * 8 + [pmax] * 10 + [0.0] * 8),
        ("low_bath_full", 0.68, [pmax] * 28 + [0.0] * 8),
        ("high_bath_double", 1.28, [pmax] * 10 + [0.0] * 6 + [pmax] * 12 + [0.0] * 8),
        ("low_bath_step", 0.72, [pmax] * 16 + [0.0] * 4 + [pmax] * 16),
    ]
    cands: list[dict[str, Any]] = [
        module.validate_experiment({"protocol": "coarse"}),
        *[module.validate_experiment({"protocol": "locator", "sector": s}) for s in range(cfg.n_sectors)],
        *[
            module.validate_experiment({"protocol": "sweep", "bath": bath, "power_w": pw})
            for _name, bath, pw in sweep_waveforms
        ],
        *[
            module.validate_experiment({"protocol": "pulse", "bias_k": cfg.bias_grid[s * cfg.sector_size], "bath": b_val, "power_w": [pmax] * 12 + [0.0] * 6 + [pmax] * 12 + [0.0] * 6})
            for s in range(0, cfg.n_sectors, 4)
            for b_val in (0.65, 1.32)
        ],
    ]
    if "sector_sweep" in cfg.protocols:
        for b in range(cfg.n_bands):
            for b_val, pw_s in (
                (0.65, [pmax] * 12 + [0.0] * 6 + [pmax] * 12 + [0.0] * 6),
                (1.30, [pmax] * 22 + [0.0] * 14),
            ):
                cands.append(module.validate_experiment({
                    "protocol": "sector_sweep", "band": b, "bath": b_val, "power_w": pw_s,
                }))
    if "static_soak" in cfg.protocols:
        cands.append(module.validate_experiment({"protocol": "static_soak", "bath": 1.0}))

    insts: list[dict[str, Any]] = [{"kind": "resolved_thermopile"}]
    if "band_thermopile" in cfg.instruments:
        for b in range(cfg.n_bands):
            insts.append({"kind": "band_thermopile", "band": b})
    if "emissivity_probe" in cfg.instruments:
        insts.append({"kind": "emissivity_probe"})
    return cands, insts


def acquire_thermal_ladder_best_plan(
    module: ThermalLadderModule,
    proxy: Any,
) -> tuple[list[ObservedRecord], Decimal]:
    cfg = module.config
    status = proxy.campaign_status()
    offer = Decimal(status["offer"])
    read_fee = Decimal(status["read_fee"])
    reserve = v1.scaled_fee(offer, v1.TOOL_FEES["submit_predictor"]) + Decimal("0.50")

    inst_spec = {"kind": "resolved_thermopile"}
    inst_id = proxy.build_instrument(inst_spec)["instrument_id"]
    pmax = cfg.power_max_w
    sweeps = [
        module.validate_experiment({"protocol": "sweep", "bath": 0.65, "power_w": [pmax] * 12 + [0.0] * 6 + [pmax] * 12 + [0.0] * 6}),
        module.validate_experiment({"protocol": "sweep", "bath": 1.32, "power_w": [pmax] * 22 + [0.0] * 14}),
        module.validate_experiment({"protocol": "sweep", "bath": 0.95, "power_w": [pmax] * 10 + [0.0] * 8 + [pmax] * 10 + [0.0] * 8}),
        module.validate_experiment({"protocol": "sweep", "bath": 0.68, "power_w": [pmax] * 28 + [0.0] * 8}),
        module.validate_experiment({"protocol": "sweep", "bath": 1.28, "power_w": [pmax] * 10 + [0.0] * 6 + [pmax] * 12 + [0.0] * 8}),
        module.validate_experiment({"protocol": "sweep", "bath": 0.72, "power_w": [pmax] * 16 + [0.0] * 4 + [pmax] * 16}),
        module.validate_experiment({"protocol": "sweep", "bath": 1.18, "power_w": [pmax] * 14 + [0.0] * 8 + [pmax] * 14}),
        module.validate_experiment({"protocol": "sweep", "bath": 0.75, "power_w": [pmax] * 30 + [0.0] * 6}),
    ]
    records: list[ObservedRecord] = []
    n_sweeps = max(1, cfg.best_plan_sweeps - (1 if cfg.n_internal_masses > 0 else 0))
    for idx, sw_cfg in enumerate(sweeps[:n_sweeps]):
        rem = Decimal(proxy.campaign_status()["remaining_credits"])
        if proxy.experiment_price(sw_cfg) + read_fee + reserve > rem:
            break
        eid = proxy.configure_experiment({**sw_cfg, "episode_seed": idx})["experiment_id"]
        proxy.attach_instrument(eid, inst_id)
        proxy.run_experiment(eid)
        ir = proxy.read_sensors(eid, instrument_id=inst_id)
        records.append(ObservedRecord(config=sw_cfg, times=ir["time"], channels=ir["channels"], instrument=inst_spec))

    # Truth-blind selection of cleanest background cell (min L2 deviation from sweep median)
    # for high-SNR single-cell RC/internal-mass calibration pulses (all power into 1 cell).
    if records and cfg.n_internal_masses > 0:
        dev = np.zeros(cfg.n_cells, dtype=float)
        for rec in records:
            n_st = len(rec.config["power_w"])
            arr = np.asarray(rec.channels["differential_k"], dtype=float).reshape(cfg.n_cells, n_st)
            med = np.median(arr, axis=0, keepdims=True)
            dev += np.sum((arr - med) ** 2, axis=1)
        bg_cell = int(np.argmin(dev))
        bg_bias = float(cfg.bias_grid[bg_cell])
        pulse_cfgs = [
            module.validate_experiment({
                "protocol": "pulse", "bias_k": bg_bias, "bath": 0.65,
                "power_w": [pmax] * 12 + [0.0] * 6 + [pmax] * 12 + [0.0] * 6,
            }),
            module.validate_experiment({
                "protocol": "pulse", "bias_k": bg_bias, "bath": 1.32,
                "power_w": [pmax] * 20 + [0.0] * 16,
            }),
        ]
        for p_i, p_cfg in enumerate(pulse_cfgs):
            rem = Decimal(proxy.campaign_status()["remaining_credits"])
            if proxy.experiment_price(p_cfg) + read_fee + reserve > rem:
                break
            eid = proxy.configure_experiment({**p_cfg, "episode_seed": len(records) + p_i})["experiment_id"]
            proxy.attach_instrument(eid, inst_id)
            proxy.run_experiment(eid)
            ir = proxy.read_sensors(eid, instrument_id=inst_id)
            records.append(ObservedRecord(config=p_cfg, times=ir["time"], channels=ir["channels"], instrument=inst_spec))

    spent = Decimal(proxy.campaign_status()["spent"])
    return records, spent


def run_thermal_ladder_c3(
    module: ThermalLadderModule,
    proxy: Any,
    *,
    seed: int = 0,
    eig_particles: int = 16,
) -> Any:
    """Run truth-blind rule-card-only C3 BOED with non-myopic amortized bundle lookahead."""
    from .ideal_observer import C3Result

    t_wall0 = time.perf_counter()
    t_cpu0 = time.process_time()
    rng = np.random.default_rng(int(seed))
    ll_model = ThermalLadderLikelihood(module)
    cands, inst_catalog = _ladder_candidate_pool(module)

    status = proxy.campaign_status()
    offer = Decimal(status["offer"])
    read_fee = Decimal(status["read_fee"])
    reserve = v1.scaled_fee(offer, v1.TOOL_FEES["submit_predictor"]) + Decimal("0.50")

    built_ids: list[str] = []
    built_specs: list[dict[str, Any]] = []
    records: list[ObservedRecord] = []
    purchased_configs: list[dict[str, Any]] = []
    trace: list[dict[str, Any]] = []
    episode = 0

    while True:
        st = proxy.campaign_status()
        rem_credits = Decimal(st["remaining_credits"])
        rem_reqs = int(st["remaining_requests"])
        if rem_reqs < 6:
            break

        post = fit_thermal_ladder_posterior(module, records, rng=rng, max_members=eig_particles)
        particles = post["members"]
        weights = np.asarray(post["weights"], dtype=float)
        weights /= weights.sum()

        has_coarse = any(r.config.get("protocol") == "coarse" for r in records)
        best_single_score = -1.0
        best_single_action: tuple[dict[str, Any], list[str], list[dict[str, Any]], float] | None = None
        for cfg_c in cands:
            exp_cost = proxy.experiment_price(cfg_c) + read_fee
            if exp_cost + reserve > rem_credits:
                continue
            inst_arg = built_specs[0] if built_specs else None
            if inst_arg is not None and cfg_c["protocol"] in ("coarse", "locator", "static_soak"):
                continue
            if has_coarse and cfg_c["protocol"] == "coarse":
                continue
            g = _ladder_particle_gram(ll_model, particles, weights, cfg_c, inst_arg)
            eig = _eig_psd([g])
            score = eig / float(exp_cost)
            if score > best_single_score:
                best_single_score = score
                best_single_action = (cfg_c, list(built_ids), list(built_specs), eig)

        choose_bundle = False
        best_bundle: tuple[dict[str, Any], list[dict[str, Any]], float] | None = None
        if not built_ids:
            uninst_pool = [
                (c, proxy.experiment_price(c) + read_fee, _ladder_particle_gram(ll_model, particles, weights, c, None))
                for c in cands
            ]
            uninst_grams: list[Mapping[str, np.ndarray]] = []
            uninst_spent = Decimal("0")
            for _ in range(min(6, len(uninst_pool))):
                cur_e = _eig_psd(uninst_grams)
                best_idx, best_gain = -1, -1.0
                for idx_u, (_c, cu, gu) in enumerate(uninst_pool):
                    if uninst_spent + cu + reserve > rem_credits:
                        continue
                    gn = (_eig_psd([*uninst_grams, gu]) - cur_e) / float(cu)
                    if gn > best_gain:
                        best_gain, best_idx = gn, idx_u
                if best_idx < 0 or best_gain <= 1e-12:
                    break
                uninst_grams.append(uninst_pool[best_idx][2])
                uninst_spent += uninst_pool[best_idx][1]
            uninst_total_eig = _eig_psd(uninst_grams)

            best_bundle_eig = uninst_total_eig
            for inst_spec in inst_catalog:
                inst_cost = proxy.instrument_price(inst_spec)
                if inst_cost + reserve >= rem_credits:
                    continue
                compat = [
                    c for c in cands
                    if c["protocol"] in ("sweep", "sector_sweep")
                    and (inst_spec["kind"] != "band_thermopile" or c["protocol"] == "sweep" or c["band"] == inst_spec["band"])
                ]
                cand_grams = [
                    (c, proxy.experiment_price(c) + read_fee, _ladder_particle_gram(ll_model, particles, weights, c, inst_spec))
                    for c in compat
                ]
                chosen_trials: list[dict[str, Any]] = []
                chosen_grams: list[Mapping[str, np.ndarray]] = []
                spent_b = inst_cost
                for _ in range(min(6, len(cand_grams))):
                    cur_e = _eig_psd(chosen_grams)
                    b_idx, b_gain = -1, -1.0
                    for idx_c, (_c, tc, gc) in enumerate(cand_grams):
                        if spent_b + tc + reserve > rem_credits:
                            continue
                        gn = (_eig_psd([*chosen_grams, gc]) - cur_e) / float(tc)
                        if gn > b_gain:
                            b_gain, b_idx = gn, idx_c
                    if b_idx < 0 or b_gain <= 1e-12:
                        break
                    chosen_trials.append(cand_grams[b_idx][0])
                    chosen_grams.append(cand_grams[b_idx][2])
                    spent_b += cand_grams[b_idx][1]
                tot_eig = _eig_psd(chosen_grams)
                if chosen_trials and tot_eig > best_bundle_eig:
                    best_bundle_eig = tot_eig
                    best_bundle = (inst_spec, chosen_trials, tot_eig)
                    choose_bundle = True

        if choose_bundle and best_bundle is not None:
            inst_spec, planned_trials, b_eig = best_bundle
            iid = proxy.build_instrument(inst_spec)["instrument_id"]
            built_ids.append(iid)
            built_specs.append(inst_spec)
            trace.append({"action": "build_instrument", "spec": inst_spec, "instrument_id": iid, "bundle_eig": b_eig})
            cfg_run = planned_trials[0]
            eid = proxy.configure_experiment({**cfg_run, "episode_seed": episode})["experiment_id"]
            proxy.attach_instrument(eid, iid)
            proxy.run_experiment(eid)
            ir = proxy.read_sensors(eid, instrument_id=iid)
            episode += 1
            records.append(ObservedRecord(config=cfg_run, times=ir["time"], channels=ir["channels"], instrument=inst_spec))
            purchased_configs.append(cfg_run)
            trace.append({"action": "run_experiment", "experiment_id": eid, "config": cfg_run, "attached": [iid], "source": "bundle"})
            continue

        if best_single_action is None or best_single_score <= 1e-12:
            break
        cfg_run, use_ids, use_specs, s_eig = best_single_action
        eid = proxy.configure_experiment({**cfg_run, "episode_seed": episode})["experiment_id"]
        for iid in use_ids:
            proxy.attach_instrument(eid, iid)
        run_reply = proxy.run_experiment(eid)
        if use_ids and run_reply.get("instruments"):
            ir = proxy.read_sensors(eid, instrument_id=use_ids[0])
        else:
            ir = proxy.read_sensors(eid, instrument_id=None)
        episode += 1
        records.append(ObservedRecord(
            config=cfg_run, times=ir["time"], channels=ir["channels"],
            instrument=use_specs[0] if use_specs else None,
        ))
        purchased_configs.append(cfg_run)
        trace.append({"action": "run_experiment", "experiment_id": eid, "config": cfg_run, "attached": list(use_ids), "eig": s_eig})

    final_pred = fit_thermal_ladder_posterior(module, records, rng=rng, max_members=8)
    end_st = proxy.campaign_status()
    return C3Result(
        gym="thermal",
        level_id=proxy.level_id,
        predictor=final_pred,
        n_experiments=len(records),
        n_instruments=len(built_ids),
        built_instruments=tuple(built_specs),
        purchased_configs=tuple(purchased_configs),
        spent=Decimal(end_st["spent"]),
        offer=Decimal(end_st["offer"]),
        requests_used=int(end_st["requests_used"]),
        trace=tuple(trace),
        wall_seconds=float(time.perf_counter() - t_wall0),
        cpu_seconds=float(time.process_time() - t_cpu0),
    )
