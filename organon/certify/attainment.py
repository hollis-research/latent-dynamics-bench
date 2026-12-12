"""Truth-free Bayesian posterior predictive fitting and A(D) attainment evaluation."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from itertools import combinations, product
import json
import math
from typing import TYPE_CHECKING, Any

import numpy as np
from scipy.optimize import least_squares
from scipy.special import ndtr

from organon.baselines import oracle_scientist as mech_baseline
from organon.gyms import gene_regulation_v2 as gene_mod
from organon.gyms import kinetics_v3 as kinetics_mod
from organon.gyms import thermal as thermal_base
from organon.gyms import thermal_v2 as thermal_mod
from organon.gyms.adapter import GymProbe, GymProbeSuite, NumericalGym
from organon.gyms.mechanics import MECHANICS
from organon.labos.checkpoint import LatentBand, RestrictedPredictor
from organon.score.ensemble import EnsemblePredictor, MIN_WEIGHT
from organon.sim.engine import INTERNAL_STEP as MECH_INTERNAL_STEP
from organon.sim.engine import SimulationUniverse

from .likelihood import (
    GeneExactLikelihood,
    KineticsExactLikelihood,
    MechanicsExactLikelihood,
    ObservedRecord,
    ThermalExactLikelihood,
    _apply_resonator_trace,
    _mechanics_params_dict,
    _simulate_mechanics_batch,
    ar1_2obs_gram,
    ar1_2obs_whiten,
    ar1_kalman_gram_and_quad,
    ar1_kalman_whiten,
)

if TYPE_CHECKING:
    from organon.levels.spec import LevelSpec


@dataclass(frozen=True)
class AttainmentResult:
    """Result of evaluating truth-free posterior attainment A(D) on a world and probe suite."""

    gym: str
    skill_primary: float
    skill_raw: float
    predictor: dict[str, Any]
    n_records: int
    n_members: int
    metrics: dict[str, Any]


def _normalize_gym_name(name: str) -> str:
    key = str(name).lower().strip()
    if key in ("thermal", "thermal_v2", "v1-thermal"):
        return "thermal"
    if key in ("kinetics", "kinetics_v3", "v1-kinetics"):
        return "kinetics"
    if key in ("gene_regulation", "gene", "gene_regulation_v2", "v1-gene-regulation"):
        return "gene_regulation"
    if key in ("mechanics", "v1-mechanics"):
        return "mechanics"
    raise ValueError(f"unsupported gym name: {name!r}")


def _as_rng(rng: np.random.Generator | int) -> np.random.Generator:
    if isinstance(rng, np.random.Generator):
        return rng
    return np.random.default_rng(int(rng))


def _probit_uniform(z: np.ndarray | float, lo: float, hi: float) -> np.ndarray | float:
    return lo + (hi - lo) * ndtr(z)


def _probit_loguniform(z: np.ndarray | float, lo: float, hi: float) -> np.ndarray | float:
    return np.exp(math.log(lo) + (math.log(hi) - math.log(lo)) * ndtr(z))


def _legal_weights(raw_weights: Sequence[float], max_members: int) -> list[float]:
    w = np.asarray(raw_weights, dtype=float)
    if w.size == 0 or max_members <= 0:
        return [1.0]
    w = np.maximum(w, 0.0)
    if w.size > max_members:
        top_idx = np.sort(np.argsort(-w, kind="stable")[:max_members])
        w = w[top_idx]
    if float(w.sum()) <= 0.0:
        w = np.ones_like(w)
    w /= w.sum()
    # Prune weights below MIN_WEIGHT and renormalize cleanly.
    keep = w >= MIN_WEIGHT
    if not np.any(keep):
        idx = int(np.argmax(w))
        out = np.zeros_like(w)
        out[idx] = 1.0
        w = out
    else:
        w = np.where(keep, w, 0.0)
        w /= w.sum()
    return [float(x) for x in w if x >= MIN_WEIGHT]


def _sample_laplace_probit(
    rng: np.random.Generator,
    z_map: np.ndarray,
    fisher: np.ndarray,
    n_samples: int,
    *,
    clip_z: float = 3.8,
) -> np.ndarray:
    """Sample from N(z_map, (I + fisher)^-1) in probit space, reverting zero-Fisher axes to N(0, 1)."""
    d = len(z_map)
    if d == 0:
        return np.zeros((n_samples, 0), dtype=float)
    prec = np.eye(d, dtype=float) + 0.5 * (fisher + fisher.T)
    cov = np.linalg.inv(prec)
    cov = 0.5 * (cov + cov.T)
    # Regularize numerically tiny negative eigenvalues if any.
    eigvals, eigvecs = np.linalg.eigh(cov)
    eigvals = np.maximum(eigvals, 1e-10)
    sqrt_cov = eigvecs @ np.diag(np.sqrt(eigvals))
    draws = rng.normal(0.0, 1.0, size=(n_samples, d)) @ sqrt_cov.T + z_map[None, :]
    return np.clip(draws, -clip_z, clip_z)


def _laplace_log_evidence(
    log_lik_map: float,
    z_map: np.ndarray,
    fisher: np.ndarray,
    log_prior_hyp: float = 0.0,
) -> float:
    d = len(z_map)
    prec = np.eye(d, dtype=float) + 0.5 * (fisher + fisher.T)
    sign, logdet = np.linalg.slogdet(prec)
    if sign <= 0.0:
        return -1e12
    return float(log_lik_map - 0.5 * float(np.dot(z_map, z_map)) - 0.5 * float(logdet) + log_prior_hyp)


# =============================================================================
# THERMAL POSTERIOR SOLVER
# =============================================================================

_THERMAL_SUBSETS = tuple(combinations(range(thermal_mod.SECTORS), thermal_mod.TRANSITIONS))
_THERMAL_CELL_CLASSES = tuple(product(range(thermal_mod.SECTOR_SIZE), range(len(thermal_mod.MECHANISMS))))


def _sample_thermal_prior_member(rng: np.random.Generator) -> dict[str, Any]:
    sectors = np.sort(rng.choice(thermal_mod.SECTORS, thermal_mod.TRANSITIONS, replace=False))
    cells = sectors * thermal_mod.SECTOR_SIZE + rng.integers(thermal_mod.SECTOR_SIZE, size=thermal_mod.TRANSITIONS)
    families = rng.integers(len(thermal_mod.MECHANISMS), size=thermal_mod.TRANSITIONS)
    centers = np.asarray(thermal_mod.BIAS_GRID)[cells] + rng.uniform(-0.2, 0.2, thermal_mod.TRANSITIONS)
    strengths = rng.uniform(0.73, 1.30, thermal_mod.TRANSITIONS)
    gain = float(rng.uniform(0.89, 1.11))
    member = thermal_mod.validate_predictor(thermal_mod.default_predictor())["members"][0]
    member["gain"] = gain
    member["transitions"] = [
        {
            "class": thermal_mod.MECHANISMS[int(f)],
            "center_k": float(c),
            "strength": float(s),
            "width_k": float(thermal_base.WIDTH_K),
        }
        for f, c, s in zip(families, centers, strengths, strict=True)
    ]
    return member


def _thermal_sector_grid_eval(
    ll_model: ThermalExactLikelihood,
    records: Sequence[ObservedRecord],
) -> tuple[np.ndarray, np.ndarray, list[ObservedRecord], list[ObservedRecord]]:
    """Score per-sector (empty vs 8 (offset, class)) hypotheses on sector-decoupled records."""
    decoupled: list[ObservedRecord] = []
    coupled_sweeps: list[ObservedRecord] = []
    for rec in records:
        cfg = thermal_mod.validate_experiment({k: v for k, v in rec.config.items() if k != "episode_seed"})
        if cfg["protocol"] == "sweep" and rec.instrument is None:
            coupled_sweeps.append(rec)
        else:
            decoupled.append(rec)

    n_sectors = thermal_mod.SECTORS
    # log_lik_sector[s, 0] = empty, log_lik_sector[s, 1..8] = (offset, class)
    log_lik_sector = np.zeros((n_sectors, 1 + len(_THERMAL_CELL_CLASSES)), dtype=float)
    base_member = thermal_mod.validate_predictor(thermal_mod.default_predictor())["members"][0]

    # Quadrature over (dx, strength, gain) for decoupled thermal traces
    quad_pts = [
        (0.0, 1.015, 1.0),
        (-0.12, 0.85, 0.95),
        (0.12, 1.18, 1.05),
    ]

    for rec in decoupled:
        cfg = thermal_mod.validate_experiment({k: v for k, v in rec.config.items() if k != "episode_seed"})
        proto = cfg["protocol"]
        inst = rec.instrument
        if isinstance(inst, Sequence) and not isinstance(inst, (str, bytes)):
            inst = inst[0] if inst else None
        if inst is not None:
            inst = thermal_mod.validate_instrument(inst)

        if proto == "coarse":
            if inst is not None:
                continue
            exp = np.asarray(rec.channels["expansion"], dtype=float)
            s2 = ll_model.coarse_noise ** 2
            ll0 = -0.5 * (exp ** 2) / s2
            ll1 = -0.5 * ((exp - 1.0) ** 2) / s2
            log_lik_sector[:, 0] += ll0
            log_lik_sector[:, 1:] += ll1[:, None]
        elif proto == "locator":
            if inst is not None:
                continue
            sec = int(cfg["sector"])
            exp = np.asarray(rec.channels["expansion"], dtype=float)
            cells = np.asarray(ll_model.bias_grid[sec * thermal_mod.SECTOR_SIZE : (sec + 1) * thermal_mod.SECTOR_SIZE])
            biases = (cells[:, None] + np.array([-0.36, 0.36])).ravel()
            s2 = ll_model.locator_noise ** 2
            ll0 = -0.5 * float(np.sum(exp ** 2)) / s2
            log_lik_sector[sec, 0] += ll0
            for c_idx, (offset, _cls) in enumerate(_THERMAL_CELL_CLASSES):
                lls = []
                for dx in (-0.12, 0.0, 0.12):
                    pred = thermal_base.activation(biases, float(cells[offset] + dx))
                    lls.append(-0.5 * float(np.sum((exp - pred) ** 2)) / s2)
                m_ll = max(lls)
                log_lik_sector[sec, 1 + c_idx] += m_ll + math.log(sum(math.exp(x - m_ll) for x in lls) / len(lls))
        elif proto == "pulse":
            cell_idx = int(np.argmin(np.abs(np.asarray(ll_model.bias_grid) - cfg["bias_k"])))
            sec, _ = divmod(cell_idx, thermal_mod.SECTOR_SIZE)
            y_diff = np.asarray(rec.channels["differential_k"], dtype=float)
            sw = ll_model.thermopile_noise if inst is not None else ll_model.thermal_noise
            sd = ll_model.thermopile_drift if inst is not None else ll_model.thermal_drift
            # Empty prediction
            pred0 = thermal_mod._predict_member(base_member, cfg, instrument=inst)[:, 0]
            w0 = ar1_kalman_whiten(y_diff - pred0, sw, sd, ll_model.drift_rho)
            ll0 = -0.5 * float(np.dot(w0, w0))
            log_lik_sector[sec, 0] += ll0
            for c_idx, (offset, cls_idx) in enumerate(_THERMAL_CELL_CLASSES):
                center_base = float(ll_model.bias_grid[sec * thermal_mod.SECTOR_SIZE + offset])
                lls = []
                for dx, strength, gain in quad_pts:
                    mem = dict(base_member)
                    mem["gain"] = gain
                    mem["transitions"] = [{
                        "class": thermal_mod.MECHANISMS[cls_idx],
                        "center_k": center_base + dx,
                        "strength": strength,
                        "width_k": float(thermal_base.WIDTH_K),
                    }]
                    pred = thermal_mod._predict_member(mem, cfg, instrument=inst)[:, 0]
                    w = ar1_kalman_whiten(y_diff - pred, sw, sd, ll_model.drift_rho)
                    lls.append(-0.5 * float(np.dot(w, w)))
                m_ll = max(lls)
                log_lik_sector[sec, 1 + c_idx] += m_ll + math.log(sum(math.exp(x - m_ll) for x in lls) / len(lls))
        elif proto == "sweep" and inst is not None:
            # 32 independent per-cell segments!
            n_steps = len(cfg["power_w"])
            y_cells = np.asarray(rec.channels["differential_k"], dtype=float).reshape(
                n_sectors, thermal_mod.SECTOR_SIZE, n_steps
            )
            sw, sd, rho = ll_model.thermopile_noise, ll_model.thermopile_drift, ll_model.drift_rho
            power = np.asarray(cfg["power_w"], dtype=float) / len(ll_model.bias_grid)
            bath = float(cfg["bath"])
            # Empty cell trace (all cells identical when no transition)
            empty_trace = thermal_base.paired_response(
                np.array([290.0]), power, bath, False, 290.0, 0.0, 1.0
            )[0]
            for sec in range(n_sectors):
                # Baseline empty likelihood across the 4 cells of sector `sec`
                w_empty = [ar1_kalman_whiten(y_cells[sec, k] - empty_trace, sw, sd, rho) for k in range(thermal_mod.SECTOR_SIZE)]
                ll_empty_cells = [-0.5 * float(np.dot(wk, wk)) for wk in w_empty]
                log_lik_sector[sec, 0] += sum(ll_empty_cells)
                for c_idx, (offset, cls_idx) in enumerate(_THERMAL_CELL_CLASSES):
                    # Under (offset, cls_idx), cells != offset match empty_trace (up to gain)
                    other_sum = sum(ll_empty_cells[k] for k in range(thermal_mod.SECTOR_SIZE) if k != offset)
                    center_base = float(ll_model.bias_grid[sec * thermal_mod.SECTOR_SIZE + offset])
                    lls = []
                    for dx, strength, gain in quad_pts:
                        tr = thermal_base.paired_response(
                            np.array([center_base]), power, bath, cls_idx == 1,
                            center_base + dx, strength, gain,
                        )[0]
                        w_active = ar1_kalman_whiten(y_cells[sec, offset] - tr, sw, sd, rho)
                        lls.append(-0.5 * float(np.dot(w_active, w_active)) + other_sum)
                    m_ll = max(lls)
                    log_lik_sector[sec, 1 + c_idx] += m_ll + math.log(sum(math.exp(x - m_ll) for x in lls) / len(lls))

    return log_lik_sector, np.zeros((n_sectors, 1)), decoupled, coupled_sweeps


def _sample_thermal_rule_card_member(rng: np.random.Generator) -> dict[str, Any]:
    """Sample a Thermal L1 member using ONLY facts disclosed on Thermal L1's rule card."""
    n_cells = len(thermal_mod.BIAS_GRID)
    k = int(rng.integers(1, thermal_mod.TRANSITIONS + 1))
    cells = np.sort(rng.choice(n_cells, k, replace=False))
    families = rng.integers(len(thermal_mod.MECHANISMS), size=k)
    centers = np.clip(
        np.asarray(thermal_mod.BIAS_GRID, dtype=float)[cells] + rng.uniform(-1.0, 1.0, k),
        289.0,
        353.0,
    )
    strengths = rng.uniform(0.05, 3.0, k)
    gain = float(rng.uniform(0.1, 3.0))
    member = thermal_mod.validate_predictor(thermal_mod.default_predictor())["members"][0]
    member["gain"] = gain
    member["transitions"] = [
        {
            "class": thermal_mod.MECHANISMS[int(f)],
            "center_k": float(c),
            "strength": float(s),
            "width_k": float(thermal_base.WIDTH_K),
        }
        for f, c, s in zip(families, centers, strengths, strict=True)
    ]
    return member


def _fit_thermal_posterior_rule_card(
    records: Sequence[ObservedRecord],
    rng: np.random.Generator,
    level_spec: Any | None,
    max_members: int,
) -> dict[str, Any]:
    """Truth-blind Thermal L1 posterior using ONLY facts disclosed on Thermal L1's rule card."""
    k_members = max(1, int(max_members))
    if not records:
        members = [_sample_thermal_rule_card_member(rng) for _ in range(k_members)]
        if k_members <= thermal_base.MAX_MEMBERS:
            return thermal_mod.validate_predictor({"members": members, "weights": [1.0 / k_members] * k_members})
        return {"members": members, "weights": [1.0 / k_members] * k_members}

    ll_model = ThermalExactLikelihood(level_spec)
    n_cells = len(ll_model.bias_grid)
    n_sectors = thermal_mod.SECTORS
    sec_size = thermal_mod.SECTOR_SIZE
    max_trans = thermal_mod.TRANSITIONS
    base_member = thermal_mod.validate_predictor(thermal_mod.default_predictor())["members"][0]

    # Per-cell log-likelihood: col 0 = empty, col 1 = heat_capacity, col 2 = contact_tightening
    cell_ll = np.zeros((n_cells, 3), dtype=float)
    quad_pts = [
        (0.0, 1.0, 1.0),
        (-0.5, 0.4, 0.6),
        (0.5, 2.0, 1.6),
    ]
    has_resolved = False
    for rec in records:
        cfg = thermal_mod.validate_experiment({k: v for k, v in rec.config.items() if k != "episode_seed"})
        proto = cfg["protocol"]
        inst = rec.instrument
        if isinstance(inst, Sequence) and not isinstance(inst, (str, bytes)):
            inst = inst[0] if inst else None
        if inst is not None:
            inst = thermal_mod.validate_instrument(inst)

        if proto == "coarse" and inst is None:
            exp = np.asarray(rec.channels["expansion"], dtype=float)
            s2 = ll_model.coarse_noise ** 2
            for s in range(n_sectors):
                ll0 = -0.5 * (exp[s] ** 2) / s2
                ll1 = -0.5 * ((exp[s] - 1.0) ** 2) / s2
                cell_ll[s * sec_size : (s + 1) * sec_size, 0] += ll0 / sec_size
                cell_ll[s * sec_size : (s + 1) * sec_size, 1:] += ll1 / sec_size
        elif proto == "locator" and inst is None:
            sec = int(cfg["sector"])
            exp = np.asarray(rec.channels["expansion"], dtype=float)
            cells = np.asarray(ll_model.bias_grid[sec * sec_size : (sec + 1) * sec_size])
            biases = (cells[:, None] + np.array([-0.36, 0.36])).ravel()
            s2 = ll_model.locator_noise ** 2
            for off in range(sec_size):
                c_global = sec * sec_size + off
                sub_exp = exp[2 * off : 2 * off + 2]
                sub_b = biases[2 * off : 2 * off + 2]
                cell_ll[c_global, 0] += -0.5 * float(np.sum(sub_exp ** 2)) / s2
                lls = []
                for dx in (-0.5, 0.0, 0.5):
                    pred = thermal_base.activation(sub_b, float(cells[off] + dx))
                    lls.append(-0.5 * float(np.sum((sub_exp - pred) ** 2)) / s2)
                m_ll = max(lls)
                ll_act = m_ll + math.log(sum(math.exp(x - m_ll) for x in lls) / len(lls))
                cell_ll[c_global, 1:] += ll_act
        elif proto == "pulse":
            cell_idx = int(np.argmin(np.abs(np.asarray(ll_model.bias_grid) - cfg["bias_k"])))
            y_diff = np.asarray(rec.channels["differential_k"], dtype=float)
            sw = ll_model.thermopile_noise if inst is not None else ll_model.thermal_noise
            sd = ll_model.thermopile_drift if inst is not None else ll_model.thermal_drift
            pred0 = thermal_mod._predict_member(base_member, cfg, instrument=inst)[:, 0]
            w0 = ar1_kalman_whiten(y_diff - pred0, sw, sd, ll_model.drift_rho)
            cell_ll[cell_idx, 0] += -0.5 * float(np.dot(w0, w0))
            center_base = float(ll_model.bias_grid[cell_idx])
            for cls_idx in range(2):
                lls = []
                for dx, strength, gain in quad_pts:
                    mem = dict(base_member)
                    mem["gain"] = gain
                    mem["transitions"] = [{
                        "class": thermal_mod.MECHANISMS[cls_idx],
                        "center_k": float(np.clip(center_base + dx, 289.0, 353.0)),
                        "strength": strength,
                        "width_k": float(thermal_base.WIDTH_K),
                    }]
                    pred = thermal_mod._predict_member(mem, cfg, instrument=inst)[:, 0]
                    w = ar1_kalman_whiten(y_diff - pred, sw, sd, ll_model.drift_rho)
                    lls.append(-0.5 * float(np.dot(w, w)))
                m_ll = max(lls)
                cell_ll[cell_idx, 1 + cls_idx] += m_ll + math.log(sum(math.exp(x - m_ll) for x in lls) / len(lls))
        elif proto == "sweep" and inst is not None:
            has_resolved = True
            n_steps = len(cfg["power_w"])
            y_cells = np.asarray(rec.channels["differential_k"], dtype=float).reshape(n_cells, n_steps)
            sw, sd, rho = ll_model.thermopile_noise, ll_model.thermopile_drift, ll_model.drift_rho
            power = np.asarray(cfg["power_w"], dtype=float) / n_cells
            bath = float(cfg["bath"])
            empty_trace = thermal_base.paired_response(np.array([290.0]), power, bath, False, 290.0, 0.0, 1.0)[0]
            for c_idx in range(n_cells):
                w0 = ar1_kalman_whiten(y_cells[c_idx] - empty_trace, sw, sd, rho)
                cell_ll[c_idx, 0] += -0.5 * float(np.dot(w0, w0))
                center_base = float(ll_model.bias_grid[c_idx])
                for cls_idx in range(2):
                    lls = []
                    for dx, strength, gain in quad_pts:
                        tr = thermal_base.paired_response(
                            np.array([center_base]), power, bath, cls_idx == 1,
                            float(np.clip(center_base + dx, 289.0, 353.0)), strength, gain,
                        )[0]
                        w = ar1_kalman_whiten(y_cells[c_idx] - tr, sw, sd, rho)
                        lls.append(-0.5 * float(np.dot(w, w)))
                    m_ll = max(lls)
                    cell_ll[c_idx, 1 + cls_idx] += m_ll + math.log(sum(math.exp(x - m_ll) for x in lls) / len(lls))

    # Per-cell marginal Bayes factor (prior p_active = max_trans / (2 * n_cells), purely from rule-card cap <= 5 / 32)
    prior_logit = math.log((max_trans / (2.0 * n_cells)) / max(1e-6, 1.0 - max_trans / (2.0 * n_cells)))
    log_act = np.logaddexp(cell_ll[:, 1], cell_ll[:, 2]) - math.log(2.0)
    log_bf = log_act - cell_ll[:, 0]
    post_logits = np.clip(log_bf + prior_logit, -40.0, 40.0)
    p_active = 1.0 / (1.0 + np.exp(-post_logits))
    p_cls1 = 1.0 / (1.0 + np.exp(-np.clip(cell_ll[:, 2] - cell_ll[:, 1], -40.0, 40.0)))

    has_thermal_trace = any(
        thermal_mod.validate_experiment({k: v for k, v in rec.config.items() if k != "episode_seed"})["protocol"]
        in ("pulse", "sweep")
        for rec in records
    )
    has_locator = any(
        thermal_mod.validate_experiment({k: v for k, v in rec.config.items() if k != "episode_seed"})["protocol"]
        == "locator"
        for rec in records
    )
    laplace_cache: dict[tuple[tuple[int, int], ...], tuple[np.ndarray, np.ndarray]] = {}

    def build_rc_member(layout: tuple[tuple[int, int], ...], z: np.ndarray) -> dict[str, Any]:
        k = len(layout)
        dxs = _probit_uniform(z[:k], -1.0, 1.0)
        strs = _probit_uniform(z[k : 2 * k], 0.05, 3.0)
        gain = float(np.clip(math.exp(0.45 * float(z[2 * k])), 0.1, 3.0))
        mem = dict(base_member)
        mem["gain"] = gain
        mem["transitions"] = [
            {
                "class": thermal_mod.MECHANISMS[cls_idx],
                "center_k": float(np.clip(ll_model.bias_grid[c_idx] + float(dx), 289.0, 353.0)),
                "strength": float(st),
                "width_k": float(thermal_base.WIDTH_K),
            }
            for (c_idx, cls_idx), dx, st in zip(layout, dxs, strs, strict=True)
        ]
        return mem

    def fit_rc_laplace(layout: tuple[tuple[int, int], ...]) -> tuple[np.ndarray, np.ndarray]:
        if layout in laplace_cache:
            return laplace_cache[layout]
        k = len(layout)
        d = 2 * k + 1
        if (not has_thermal_trace and not has_locator) or k == 0:
            laplace_cache[layout] = (np.zeros(d), np.zeros((d, d)))
            return laplace_cache[layout]

        def residual_vec(z: np.ndarray) -> np.ndarray:
            mem = build_rc_member(layout, z)
            parts = [z]
            for rec in records:
                cfg = thermal_mod.validate_experiment({k_: v_ for k_, v_ in rec.config.items() if k_ != "episode_seed"})
                proto = cfg["protocol"]
                inst = rec.instrument
                if isinstance(inst, Sequence) and not isinstance(inst, (str, bytes)):
                    inst = inst[0] if inst else None
                if inst is not None:
                    inst = thermal_mod.validate_instrument(inst)
                if proto == "coarse":
                    continue
                pred = thermal_mod._predict_member(mem, cfg, instrument=inst)
                if proto == "locator" and inst is None:
                    parts.append((np.asarray(rec.channels["expansion"]) - pred[:, 1]) / ll_model.locator_noise)
                elif proto == "pulse":
                    sw = ll_model.thermopile_noise if inst is not None else ll_model.thermal_noise
                    sd = ll_model.thermopile_drift if inst is not None else ll_model.thermal_drift
                    parts.append(ar1_kalman_whiten(np.asarray(rec.channels["differential_k"]) - pred[:, 0], sw, sd, ll_model.drift_rho))
                elif proto == "sweep":
                    if inst is not None:
                        n_steps = len(cfg["power_w"])
                        y_segs = np.asarray(rec.channels["differential_k"]).reshape(n_cells, n_steps)
                        p_segs = pred[:, 0].reshape(n_cells, n_steps)
                        for ys, ps in zip(y_segs, p_segs, strict=True):
                            parts.append(ar1_kalman_whiten(ys - ps, ll_model.thermopile_noise, ll_model.thermopile_drift, ll_model.drift_rho))
                    else:
                        cs = math.sqrt(n_cells)
                        parts.append(ar1_kalman_whiten(
                            np.asarray(rec.channels["differential_k"]) - pred[:, 0],
                            ll_model.thermal_noise * cs, ll_model.thermal_drift * cs, ll_model.drift_rho,
                        ))
            return np.concatenate(parts)

        res = least_squares(residual_vec, np.zeros(d), bounds=(-3.8, 3.8), max_nfev=180, xtol=1e-5, ftol=1e-5)
        z_map = res.x.copy()
        j_data = res.jac[d:]
        fisher = j_data.T @ j_data if len(j_data) else np.zeros((d, d))
        laplace_cache[layout] = (z_map, fisher)
        return z_map, fisher

    # Wing-safe greedy sequential detection when resolved sweeps exist, else marginal Bayes factors.
    if has_resolved:
        # Collect resolved sweep records once for fast residual updating
        res_sweeps = []
        for rec in records:
            cfg = thermal_mod.validate_experiment({k_: v_ for k_, v_ in rec.config.items() if k_ != "episode_seed"})
            inst = rec.instrument
            if isinstance(inst, Sequence) and not isinstance(inst, (str, bytes)):
                inst = inst[0] if inst else None
            if inst is not None:
                inst = thermal_mod.validate_instrument(inst)
            if cfg["protocol"] == "sweep" and inst is not None:
                n_steps = len(cfg["power_w"])
                res_sweeps.append((
                    cfg,
                    np.asarray(cfg["power_w"], dtype=float) / n_cells,
                    float(cfg["bath"]),
                    np.asarray(rec.channels["differential_k"], dtype=float).reshape(n_cells, n_steps),
                ))
        sw, sd, rho = ll_model.thermopile_noise, ll_model.thermopile_drift, ll_model.drift_rho
        grid_arr = np.asarray(ll_model.bias_grid, dtype=float)

        selected: list[tuple[int, int, float]] = []
        selected_set: set[int] = set()
        fitted_tr: list[dict[str, Any]] = []
        cur_gain = 1.0
        for _step in range(max_trans):
            # Current predicted trace per cell across resolved sweeps
            cur_preds = []
            cur_lls = np.zeros(n_cells, dtype=float)
            for cfg_s, _pw, _bath, y_cells in res_sweeps:
                mem_cur = dict(base_member)
                mem_cur["gain"] = cur_gain
                mem_cur["transitions"] = list(fitted_tr)
                p_cur = thermal_mod._predict_member(mem_cur, cfg_s, instrument={"kind": "resolved_thermopile"})[:, 0].reshape(n_cells, -1)
                cur_preds.append(p_cur)
                for c_i in range(n_cells):
                    w0 = ar1_kalman_whiten(y_cells[c_i] - p_cur[c_i], sw, sd, rho)
                    cur_lls[c_i] += -0.5 * float(np.dot(w0, w0))

            # Pick the unchosen cell with the highest residual squared whitened error, then score both classes
            cand_cells = [c_i for c_i in range(n_cells) if c_i not in selected_set]
            cand_cells.sort(key=lambda c_i: float(cur_lls[c_i]))
            best_gain_ll = 0.0
            best_choice: tuple[int, int, float] | None = None
            for c_i in cand_cells[:8]:
                center_b = float(grid_arr[c_i])
                cls_lls = [-1e18, -1e18]
                for cls_idx in range(2):
                    best_q_ll = -1e18
                    for dx, st_q in ((0.0, 1.0), (-0.4, 0.7), (0.4, 1.4)):
                        tr_try = list(fitted_tr) + [{
                            "class": thermal_mod.MECHANISMS[cls_idx],
                            "center_k": float(np.clip(center_b + dx, 289.0, 353.0)),
                            "strength": st_q,
                            "width_k": float(thermal_base.WIDTH_K),
                        }]
                        mem_try = dict(base_member)
                        mem_try["gain"] = cur_gain
                        mem_try["transitions"] = tr_try
                        ll_try = 0.0
                        for cfg_s, _pw, _bath, y_cells in res_sweeps:
                            p_try = thermal_mod._predict_member(mem_try, cfg_s, instrument={"kind": "resolved_thermopile"})[:, 0].reshape(n_cells, -1)
                            w1 = ar1_kalman_whiten(y_cells[c_i] - p_try[c_i], sw, sd, rho)
                            ll_try += -0.5 * float(np.dot(w1, w1))
                        if ll_try > best_q_ll:
                            best_q_ll = ll_try
                    cls_lls[cls_idx] = best_q_ll
                cls_best = 1 if cls_lls[1] > cls_lls[0] else 0
                delta_ll = cls_lls[cls_best] - float(cur_lls[c_i])
                p_c1 = 1.0 / (1.0 + math.exp(-max(-30.0, min(30.0, cls_lls[1] - cls_lls[0]))))
                if delta_ll > best_gain_ll:
                    best_gain_ll = delta_ll
                    best_choice = (c_i, cls_best, p_c1)
            if best_choice is None or best_gain_ll < 6.0:
                break
            c_best, cls_best, p_c1_best = best_choice
            selected.append((c_best, cls_best, p_c1_best))
            selected_set.add(c_best)
            # Quick local fit of this transition's (dx, strength)
            center_b = float(grid_arr[c_best])
            def _local_r(z2: np.ndarray) -> np.ndarray:
                dx = float(_probit_uniform(z2[0], -1.0, 1.0))
                st = float(_probit_uniform(z2[1], 0.05, 3.0))
                mem_l = dict(base_member)
                mem_l["gain"] = cur_gain
                mem_l["transitions"] = list(fitted_tr) + [{
                    "class": thermal_mod.MECHANISMS[cls_best],
                    "center_k": float(np.clip(center_b + dx, 289.0, 353.0)),
                    "strength": st,
                    "width_k": float(thermal_base.WIDTH_K),
                }]
                pts = [z2]
                for cfg_s, _pw, _bath, y_cells in res_sweeps:
                    p_l = thermal_mod._predict_member(mem_l, cfg_s, instrument={"kind": "resolved_thermopile"})[:, 0].reshape(n_cells, -1)
                    for nb in range(max(0, c_best - 1), min(n_cells, c_best + 2)):
                        pts.append(ar1_kalman_whiten(y_cells[nb] - p_l[nb], sw, sd, rho))
                return np.concatenate(pts)
            res_l = least_squares(_local_r, np.zeros(2), bounds=(-3.6, 3.6), max_nfev=30, xtol=1e-4, ftol=1e-4)
            fitted_tr.append({
                "class": thermal_mod.MECHANISMS[cls_best],
                "center_k": float(np.clip(center_b + float(_probit_uniform(res_l.x[0], -1.0, 1.0)), 289.0, 353.0)),
                "strength": float(_probit_uniform(res_l.x[1], 0.05, 3.0)),
                "width_k": float(thermal_base.WIDTH_K),
            })

        selected.sort(key=lambda item: item[0])
        # Preserve class uncertainty across posterior particles when bath diversity is limited
        unique_baths = {round(b, 2) for _, _, b, _ in res_sweeps}
        # Exact Laplace Importance Sampling (reweights Gaussian Laplace proposals against the exact
        # AR(1) likelihood to correct vanishing first derivatives at Gaussian transition peaks).
        is_cache: dict[tuple[tuple[int, int], ...], tuple[list[dict[str, Any]], np.ndarray]] = {}

        def _is_pool(layout_key: tuple[tuple[int, int], ...]) -> tuple[list[dict[str, Any]], np.ndarray]:
            if layout_key in is_cache:
                return is_cache[layout_key]
            z_map, fisher = fit_rc_laplace(layout_key)
            d_z = len(z_map)
            prec = np.eye(d_z, dtype=float) + 0.5 * (fisher + fisher.T)
            n_prop = max(12, k_members * 2)
            props = np.vstack([z_map[None, :], _sample_laplace_probit(rng, z_map, fisher, n_prop - 1)])
            mems_p = [build_rc_member(layout_key, zp) for zp in props]
            log_w = np.empty(n_prop, dtype=float)
            for idx_p, (zp, mp) in enumerate(zip(props, mems_p, strict=True)):
                dz = zp - z_map
                log_q = -0.5 * float(dz @ prec @ dz)
                log_p = ll_model.log_likelihood(mp, records) - 0.5 * float(np.dot(zp, zp))
                log_w[idx_p] = log_p - log_q
            log_w -= float(np.max(log_w))
            w_is = np.exp(np.clip(log_w, -40.0, 0.0))
            w_is /= float(np.sum(w_is))
            is_cache[layout_key] = (mems_p, w_is)
            return mems_p, w_is

        members = []
        for i in range(k_members):
            if len(unique_baths) < 2 and i > 0:
                layout_i = tuple((c_i, int(rng.random() < (0.5 if abs(p1 - 0.5) < 0.45 else p1))) for c_i, _, p1 in selected)
            else:
                layout_i = tuple((c_i, int(rng.random() < p1)) for c_i, _, p1 in selected)
            mems_p, w_is = _is_pool(layout_i)
            pick = int(rng.choice(len(mems_p), p=w_is))
            members.append(mems_p[pick])
        if k_members <= thermal_base.MAX_MEMBERS:
            return thermal_mod.validate_predictor({"members": members, "weights": [1.0 / k_members] * k_members})
        return {"members": members, "weights": [1.0 / k_members] * k_members}

    members: list[dict[str, Any]] = []
    for _ in range(k_members):
        active_mask = rng.random(n_cells) < p_active
        chosen = list(np.flatnonzero(active_mask))
        if len(chosen) > max_trans:
            # Keep the highest Bayes-factor cells up to the rule-card cap (<= 5)
            chosen.sort(key=lambda idx: float(log_bf[idx]), reverse=True)
            chosen = sorted(chosen[:max_trans])
        elif not chosen and not has_resolved:
            k_pick = int(rng.integers(1, max_trans + 1))
            probs = np.maximum(p_active, 1e-4)
            probs /= probs.sum()
            chosen = sorted(int(x) for x in rng.choice(n_cells, size=k_pick, replace=False, p=probs))
        layout_t = tuple((int(c), int(rng.random() < p_cls1[c])) for c in chosen)
        z_map, fisher = fit_rc_laplace(layout_t)
        z_draw = _sample_laplace_probit(rng, z_map, fisher, 1)[0]
        members.append(build_rc_member(layout_t, z_draw))
    if k_members <= thermal_base.MAX_MEMBERS:
        return thermal_mod.validate_predictor({"members": members, "weights": [1.0 / k_members] * k_members})
    return {"members": members, "weights": [1.0 / k_members] * k_members}


def _fit_thermal_posterior(
    records: Sequence[ObservedRecord],
    rng: np.random.Generator,
    level_spec: Any | None,
    max_members: int,
    *,
    rule_card_only: bool = False,
) -> dict[str, Any]:
    if rule_card_only:
        return _fit_thermal_posterior_rule_card(records, rng, level_spec, max_members)
    k_members = max(1, min(int(max_members), thermal_base.MAX_MEMBERS))
    if not records:
        members = [_sample_thermal_prior_member(rng) for _ in range(k_members)]
        return thermal_mod.validate_predictor({"members": members, "weights": [1.0 / k_members] * k_members})

    ll_model = ThermalExactLikelihood(level_spec)
    log_lik_sector, _, decoupled, coupled_sweeps = _thermal_sector_grid_eval(ll_model, records)

    # Prior over the 8 (offset, class) combinations within an active sector is uniform 1/8
    log_active_sector = np.empty(thermal_mod.SECTORS, dtype=float)
    sector_cell_probs = np.empty((thermal_mod.SECTORS, len(_THERMAL_CELL_CLASSES)), dtype=float)
    for s in range(thermal_mod.SECTORS):
        row = log_lik_sector[s, 1:]
        m = float(np.max(row))
        exp_row = np.exp(row - m)
        sector_cell_probs[s] = exp_row / float(np.sum(exp_row))
        log_active_sector[s] = m + math.log(float(np.mean(exp_row)))

    # Score all 56 subsets of size 5
    subset_logp = np.empty(len(_THERMAL_SUBSETS), dtype=float)
    for idx, subset in enumerate(_THERMAL_SUBSETS):
        in_set = set(subset)
        lp = 0.0
        for s in range(thermal_mod.SECTORS):
            lp += log_active_sector[s] if s in in_set else log_lik_sector[s, 0]
        subset_logp[idx] = lp

    # Include un-instrumented sweep records if present
    if coupled_sweeps:
        base_member = thermal_mod.validate_predictor(thermal_mod.default_predictor())["members"][0]
        for idx, subset in enumerate(_THERMAL_SUBSETS):
            # Evaluate subset using modal (offset, class) per active sector at prior mean
            mem = dict(base_member)
            mem["gain"] = 1.0
            mem["transitions"] = []
            for s in subset:
                best_c = int(np.argmax(sector_cell_probs[s]))
                offset, cls_idx = _THERMAL_CELL_CLASSES[best_c]
                mem["transitions"].append({
                    "class": thermal_mod.MECHANISMS[cls_idx],
                    "center_k": float(ll_model.bias_grid[s * thermal_mod.SECTOR_SIZE + offset]),
                    "strength": 1.015,
                    "width_k": float(thermal_base.WIDTH_K),
                })
            subset_logp[idx] += ll_model.log_likelihood(mem, coupled_sweeps)

    subset_logp -= float(np.max(subset_logp))
    subset_probs = np.exp(subset_logp)
    subset_probs /= float(np.sum(subset_probs))

    # Sample k_members discrete hypotheses from the exact subset & cell posterior,
    # then run probit-MAP + Laplace covariance on continuous parameters (dx_0..4, str_0..4, gain)
    # Cache Laplace Gaussian per distinct discrete hypothesis to avoid redundant optimization.
    has_thermal_trace = any(
        thermal_mod.validate_experiment({k: v for k, v in rec.config.items() if k != "episode_seed"})["protocol"]
        in ("pulse", "sweep")
        for rec in records
    )
    has_locator = any(
        thermal_mod.validate_experiment({k: v for k, v in rec.config.items() if k != "episode_seed"})["protocol"]
        == "locator"
        for rec in records
    )

    laplace_cache: dict[tuple[tuple[int, int, int], ...], tuple[np.ndarray, np.ndarray]] = {}
    base_member = thermal_mod.validate_predictor(thermal_mod.default_predictor())["members"][0]

    def build_member_from_z(layout: tuple[tuple[int, int, int], ...], z: np.ndarray) -> dict[str, Any]:
        dxs = _probit_uniform(z[:5], -0.2, 0.2)
        strs = _probit_uniform(z[5:10], 0.73, 1.30)
        gain = float(_probit_uniform(z[10], 0.89, 1.11))
        mem = dict(base_member)
        mem["gain"] = gain
        mem["transitions"] = [
            {
                "class": thermal_mod.MECHANISMS[cls_idx],
                "center_k": float(ll_model.bias_grid[sec * thermal_mod.SECTOR_SIZE + offset] + float(dx)),
                "strength": float(st),
                "width_k": float(thermal_base.WIDTH_K),
            }
            for (sec, offset, cls_idx), dx, st in zip(layout, dxs, strs, strict=True)
        ]
        return mem

    def fit_laplace(layout: tuple[tuple[int, int, int], ...]) -> tuple[np.ndarray, np.ndarray]:
        if layout in laplace_cache:
            return laplace_cache[layout]
        # Which parameters can even have nonzero gradient?
        # Check coarse-only: zero continuous Fisher!
        if not has_thermal_trace and not has_locator:
            laplace_cache[layout] = (np.zeros(11), np.zeros((11, 11)))
            return laplace_cache[layout]

        def residual_vec(z: np.ndarray) -> np.ndarray:
            mem = build_member_from_z(layout, z)
            parts = [z]  # exact probit N(0, I) prior residual
            for rec in records:
                cfg = thermal_mod.validate_experiment({k: v for k, v in rec.config.items() if k != "episode_seed"})
                proto = cfg["protocol"]
                inst = rec.instrument
                if isinstance(inst, Sequence) and not isinstance(inst, (str, bytes)):
                    inst = inst[0] if inst else None
                if inst is not None:
                    inst = thermal_mod.validate_instrument(inst)
                if proto == "coarse":
                    continue
                pred = thermal_mod._predict_member(mem, cfg, instrument=inst)
                if proto == "locator" and inst is None:
                    parts.append((np.asarray(rec.channels["expansion"]) - pred[:, 1]) / ll_model.locator_noise)
                elif proto == "pulse":
                    sw = ll_model.thermopile_noise if inst is not None else ll_model.thermal_noise
                    sd = ll_model.thermopile_drift if inst is not None else ll_model.thermal_drift
                    parts.append(ar1_kalman_whiten(np.asarray(rec.channels["differential_k"]) - pred[:, 0], sw, sd, ll_model.drift_rho))
                elif proto == "sweep":
                    if inst is not None:
                        n_steps = len(cfg["power_w"])
                        y_segs = np.asarray(rec.channels["differential_k"]).reshape(thermal_mod.SECTORS * thermal_mod.SECTOR_SIZE, n_steps)
                        p_segs = pred[:, 0].reshape(thermal_mod.SECTORS * thermal_mod.SECTOR_SIZE, n_steps)
                        for ys, ps in zip(y_segs, p_segs, strict=True):
                            parts.append(ar1_kalman_whiten(ys - ps, ll_model.thermopile_noise, ll_model.thermopile_drift, ll_model.drift_rho))
                    else:
                        cs = math.sqrt(len(ll_model.bias_grid))
                        parts.append(ar1_kalman_whiten(
                            np.asarray(rec.channels["differential_k"]) - pred[:, 0],
                            ll_model.thermal_noise * cs, ll_model.thermal_drift * cs, ll_model.drift_rho,
                        ))
            return np.concatenate(parts)

        res = least_squares(
            residual_vec, np.zeros(11), bounds=(-3.8, 3.8), max_nfev=180, xtol=1e-5, ftol=1e-5
        )
        z_map = res.x.copy()
        j_data = res.jac[11:]  # exclude prior rows
        fisher = j_data.T @ j_data if len(j_data) else np.zeros((11, 11))
        laplace_cache[layout] = (z_map, fisher)
        return z_map, fisher

    members: list[dict[str, Any]] = []
    chosen_subsets = rng.choice(len(_THERMAL_SUBSETS), size=k_members, p=subset_probs)
    for sub_idx in chosen_subsets:
        subset = _THERMAL_SUBSETS[int(sub_idx)]
        layout = []
        for s in subset:
            c_idx = int(rng.choice(len(_THERMAL_CELL_CLASSES), p=sector_cell_probs[s]))
            offset, cls_idx = _THERMAL_CELL_CLASSES[c_idx]
            layout.append((s, offset, cls_idx))
        layout_t = tuple(layout)
        z_map, fisher = fit_laplace(layout_t)
        z_draw = _sample_laplace_probit(rng, z_map, fisher, 1)[0]
        members.append(build_member_from_z(layout_t, z_draw))

    return thermal_mod.validate_predictor({"members": members, "weights": [1.0 / k_members] * k_members})


# =============================================================================
# KINETICS POSTERIOR SOLVER
# =============================================================================

_KINETICS_TOPOLOGIES = tuple(
    kinetics_mod.Topology("xy"[b[0]], "xy"[b[1]], "bc"[b[2]], "xy"[b[3]], bool(b[4]), 1 + int(b[5]))
    for b in product((0, 1), repeat=6)
)
_KINETICS_RANGES = tuple(kinetics_mod.RATE_RANGES.values())
_KINETICS_POOL_NAMES = ("a", "b", "c", "x", "y", "h1", "h2")


def _sample_kinetics_prior_points(rng: np.random.Generator, count: int) -> list[dict[str, Any]]:
    """Sample balanced topologies & log-uniform rates from the Kinetics rule-card prior."""
    axes = []
    for choices in (("x", "y"), ("x", "y"), ("b", "c"), ("x", "y"), (False, True), (1, 2)):
        col = [choices[i % 2] for i in range(count)]
        rng.shuffle(col)
        axes.append(col)
    points = []
    for i in range(count):
        topo = kinetics_mod.Topology(*(ax[i] for ax in axes))
        rates = tuple(float(np.exp(rng.uniform(math.log(lo), math.log(hi)))) for lo, hi in _KINETICS_RANGES)
        points.append(kinetics_mod.reaction_predictor(topo, rates))
    return points


def _kinetics_batch_predict(
    configs: Sequence[dict[str, Any]],
    bits: np.ndarray,
    rates: np.ndarray,
    *,
    dt: float = 0.0625,
) -> list[np.ndarray]:
    """Vectorized batch RK4 integrator over (N_hypotheses, N_trials) for Kinetics screening."""
    n_hyp, n_trials = len(bits), len(configs)
    steps = round(max(cfg["duration"] for cfg in configs) / dt)
    state = np.zeros((n_hyp, n_trials, len(_KINETICS_POOL_NAMES)))
    additions = np.zeros((steps, n_trials, len(_KINETICS_POOL_NAMES)))
    feed = np.zeros_like(additions)
    for t_idx, cfg in enumerate(configs):
        start, stop = round(cfg["feed_start"] / dt), round(cfg["feed_stop"] / dt)
        for ch in ("a", "x", "y"):
            col = _KINETICS_POOL_NAMES.index(ch)
            state[:, t_idx, col] = cfg["dose"][ch]
            feed[start:stop, t_idx, col] = cfg["feed"][ch]
        for ev in cfg["additions"]:
            for ch, amt in ev["dose"].items():
                additions[round(ev["time"] / dt), t_idx, _KINETICS_POOL_NAMES.index(ch)] += amt

    primer, trigger, outlet, competition, recycle_exit, transfer = bits.T[:6, :, None]
    basal_b, basal_c, load_r, auto_r, rel_r, comp_r, gate_r, trans_r = rates.T[:8, :, None]
    comp_sign = 1 - 2 * competition

    def deriv(cur: np.ndarray, influx: np.ndarray) -> np.ndarray:
        a, b, c, x, y, h1, h2 = np.moveaxis(cur, -1, 0)
        db = basal_b * a
        dc = basal_c * a
        loading = load_r * a * np.where(primer, y, x)
        autocat = auto_r * a * h1
        source = np.where(transfer, h2, h1)
        release = rel_r * source * np.where(trigger, y, x)
        shift = comp_sign * comp_r * x * y
        exit_v = np.where(outlet, c, b)
        gf = gate_r * source * exit_v
        da_g = recycle_exit * gf
        db_g = -(1 - outlet) * gf + (1 - recycle_exit) * outlet * gf
        dc_g = -outlet * gf + (1 - recycle_exit) * (1 - outlet) * gf
        tr_flux = trans_r * transfer * h1
        return np.stack((
            -db - dc - loading - autocat + da_g,
            db + (1 - outlet) * release + db_g,
            dc + outlet * release + dc_g,
            shift,
            -shift,
            loading + autocat - tr_flux - (1 - transfer) * release,
            tr_flux - transfer * release,
        ), axis=-1) + influx

    traj = np.empty((steps + 1, *state.shape))
    traj[0] = state
    for tick in range(steps):
        state = state + additions[tick]
        inf = feed[tick]
        k1 = deriv(state, inf)
        k2 = deriv(state + 0.5 * dt * k1, inf)
        k3 = deriv(state + 0.5 * dt * k2, inf)
        k4 = deriv(state + dt * k3, inf)
        state = state + (dt / 6.0) * (k1 + 2 * k2 + 2 * k3 + k4)
        traj[tick + 1] = state

    outputs = []
    for t_idx, cfg in enumerate(configs):
        stride = round(cfg["sample_every"] / dt)
        frames = traj[: round(cfg["duration"] / dt) + 1 : stride, :, t_idx, :]
        cols = []
        for ch in cfg["channels"]:
            if ch == kinetics_mod.ASSAY_CHANNEL:
                cols.append(frames[..., -2:].sum(axis=-1).T)
            elif ch == "z":
                cols.append(np.zeros((n_hyp, len(frames))))
            else:
                cols.append(frames[..., _KINETICS_POOL_NAMES.index(ch)].T)
        outputs.append(np.stack(cols, axis=-1))
    return outputs


def _fit_kinetics_posterior(
    records: Sequence[ObservedRecord],
    rng: np.random.Generator,
    level_spec: Any | None,
    max_members: int,
) -> dict[str, Any]:
    k_max = max(1, min(int(max_members), kinetics_mod.previous.MAX_MEMBERS))
    if not records:
        members = [{"predictor": pt, "weight": 1.0 / k_max} for pt in _sample_kinetics_prior_points(rng, k_max)]
        payload = {"members": members}
        kinetics_mod.validate_predictor(payload)
        return payload

    ll_model = KineticsExactLikelihood(level_spec)
    checked_records = [
        (
            kinetics_mod.validate_experiment({
                **{k: v for k, v in rec.config.items() if k != "episode_seed"},
                "channels": [c for c in kinetics_mod.MEASUREMENT_CHANNELS if c in rec.channels],
            }),
            rec,
        )
        for rec in records
    ]
    configs = [c for c, _ in checked_records]

    # Stage 1: Multi-start prior-sampled screen across all 64 topologies
    bits_all = np.asarray(list(product((0, 1), repeat=6)), dtype=int)
    n_per_topo = 5
    bits_init = np.repeat(bits_all, n_per_topo, axis=0)
    z_init = rng.normal(0.0, 1.0, size=(len(bits_init), 8))
    rates_init = np.column_stack([
        _probit_loguniform(z_init[:, i], lo, hi) for i, (lo, hi) in enumerate(_KINETICS_RANGES)
    ])

    # Pre-whiten observations per record for fast batch screening
    batch_preds = _kinetics_batch_predict(configs, bits_init, rates_init, dt=0.0625)
    log_post = -0.5 * np.sum(z_init ** 2, axis=1)
    for pred_trial, (cfg, rec) in zip(batch_preds, checked_records, strict=True):
        rho = math.exp(-cfg["sample_every"] / ll_model.drift_time)
        for ch_idx, ch_name in enumerate(cfg["channels"]):
            y = rec.channels[ch_name]
            m_batch = pred_trial[:, :, ch_idx]
            if ch_name == kinetics_mod.ASSAY_CHANNEL:
                diff = m_batch - y[None, :]
                log_post -= 0.5 * np.sum(diff ** 2, axis=1) / (ll_model.assay_noise ** 2)
            elif ch_name == "z":
                continue
            else:
                for h_i in range(len(bits_init)):
                    m_vec = m_batch[h_i]
                    if not np.all(np.isfinite(m_vec)):
                        log_post[h_i] -= 1e9
                    else:
                        log_post[h_i] += ar1_kalman_gram_and_quad(
                            m_vec[:, None], y - m_vec, ll_model.noise, ll_model.drift_sd, rho
                        )[1] * (-0.5)  # fast quad score; exact Woodbury in Stage 2

    # Wait: the above AR(1) quad omitted the gain term; do fast exact Woodbury on top-2 per topology!
    # Pick best 1 per topology first using profile gain approximation, then exact Stage 2 on top 6 topologies.
    # Actually let's use profile-gain in Stage 1 so high-gain trials don't penalize good shapes:
    log_post = -0.5 * np.sum(z_init ** 2, axis=1)
    for pred_trial, (cfg, rec) in zip(batch_preds, checked_records, strict=True):
        rho = math.exp(-cfg["sample_every"] / ll_model.drift_time)
        sg2 = ll_model.gain_sd ** 2
        for ch_idx, ch_name in enumerate(cfg["channels"]):
            y = rec.channels[ch_name]
            m_batch = pred_trial[:, :, ch_idx]
            if ch_name == kinetics_mod.ASSAY_CHANNEL:
                diff = m_batch - y[None, :]
                log_post -= 0.5 * np.sum(diff ** 2, axis=1) / (ll_model.assay_noise ** 2)
            elif ch_name == "z":
                continue
            else:
                # Approximate fast Woodbury using diagonal variance (noise^2 + drift_sd^2) or exact Kalman for top
                # Using exact Kalman over 320*len(trials)*2 channels is ~200ms; let's check or use fast Cholesky!
                T = len(y)
                idx = np.arange(T)
                Sigma = ll_model.noise ** 2 * np.eye(T) + ll_model.drift_sd ** 2 * (rho ** np.abs(idx[:, None] - idx[None, :]))
                Sigma_inv = np.linalg.inv(Sigma)
                y_inv_y = float(y @ Sigma_inv @ y)
                Sinv_y = Sigma_inv @ y
                M_Sinv = m_batch @ Sigma_inv
                m_inv_m = np.sum(M_Sinv * m_batch, axis=1)
                y_inv_m = M_Sinv @ y
                # r = y - m -> r^T S^-1 r = y^T S^-1 y - 2 y^T S^-1 m + m^T S^-1 m
                r_inv_r = y_inv_y - 2.0 * y_inv_m + m_inv_m
                r_inv_m = y_inv_m - m_inv_m
                denom = 1.0 + sg2 * m_inv_m
                quad = r_inv_r - (sg2 * (r_inv_m ** 2)) / denom
                log_post -= 0.5 * (np.log(denom) + quad)

    best_per_topo: dict[int, int] = {}
    for flat_idx in np.argsort(-log_post, kind="stable"):
        t_idx = int(flat_idx // n_per_topo)
        if t_idx not in best_per_topo:
            best_per_topo[t_idx] = int(flat_idx)
            if len(best_per_topo) == len(_KINETICS_TOPOLOGIES):
                break

    top_t_indices = sorted(best_per_topo.keys(), key=lambda ti: -log_post[best_per_topo[ti]])[:k_max]

    # Precompute dense Cholesky whitening matrices W = L^-1 once per (cfg, ch) for fast Stage 2
    prewhitened: list[tuple[dict[str, Any], ObservedRecord, list[tuple[str, np.ndarray, np.ndarray | None]]]] = []
    for cfg, rec in checked_records:
        rho = math.exp(-cfg["sample_every"] / ll_model.drift_time)
        T = len(rec.times)
        idx = np.arange(T)
        Sigma = ll_model.noise ** 2 * np.eye(T) + ll_model.drift_sd ** 2 * (rho ** np.abs(idx[:, None] - idx[None, :]))
        W_ar1 = np.linalg.solve(np.linalg.cholesky(Sigma), np.eye(T))
        ch_info = []
        for ch_name in cfg["channels"]:
            y = rec.channels[ch_name]
            if ch_name == kinetics_mod.ASSAY_CHANNEL:
                ch_info.append((ch_name, y / ll_model.assay_noise, None))
            elif ch_name == "z":
                continue
            else:
                ch_info.append((ch_name, W_ar1 @ y, W_ar1))
        prewhitened.append((cfg, rec, ch_info))

    # Stage 2: Exact probit MAP + Laplace Fisher + Occam evidence per top topology
    hypotheses = []
    for t_idx in top_t_indices:
        topo = _KINETICS_TOPOLOGIES[t_idx]
        z0 = z_init[best_per_topo[t_idx]].copy()
        active_dim = 8 if topo.latent_count == 2 else 7
        z0_act = z0[:active_dim]

        def rates_from_z(z_act: np.ndarray) -> tuple[float, ...]:
            full = np.zeros(8, dtype=float)
            full[:active_dim] = z_act
            return tuple(float(_probit_loguniform(full[i], lo, hi)) for i, (lo, hi) in enumerate(_KINETICS_RANGES))

        # Fast GLS whitened residual using precomputed Cholesky W_ar1 and dt=0.0625 during optimization;
        # final LL & Fisher use exact 1/80 + Kalman.
        bits_row = np.array([[
            int(topo.primer == "y"),
            int(topo.trigger == "y"),
            int(topo.exit_pool == "c"),
            int(topo.favored == "y"),
            int(topo.recycle_exit),
            int(topo.latent_count == 2),
        ]], dtype=int)
        prec_g = 1.0 / (ll_model.gain_sd ** 2)
        sqrt_prec_g = math.sqrt(prec_g)

        def resid_gn(z_act: np.ndarray) -> np.ndarray:
            rates = np.asarray(rates_from_z(z_act), dtype=float)[None, :]
            preds = _kinetics_batch_predict(configs, bits_row, rates, dt=0.0625)
            parts = [z_act]
            for vals_batch, (cfg, rec, ch_info) in zip(preds, prewhitened, strict=True):
                vals = vals_batch[0]
                if not np.all(np.isfinite(vals)):
                    return np.full(sum(len(rec.times) * len(cfg["channels"]) for _, rec in checked_records) + active_dim, 1e3)
                ch_list = cfg["channels"]
                for ch_name, wy, W_mat in ch_info:
                    m = vals[:, ch_list.index(ch_name)]
                    if W_mat is None:
                        parts.append(wy - m / ll_model.assay_noise)
                    else:
                        wm = W_mat @ m
                        gain = float((np.dot(wm, wy) + prec_g) / (np.dot(wm, wm) + prec_g))
                        parts.append(wy - gain * wm)
                        parts.append(np.array([sqrt_prec_g * (gain - 1.0)]))
            return np.concatenate(parts)

        res = least_squares(resid_gn, np.clip(z0_act, -3.5, 3.5), bounds=(-3.8, 3.8), max_nfev=90, xtol=1e-4, ftol=1e-4)
        z_map_full = np.zeros(8, dtype=float)
        z_map_full[:active_dim] = res.x
        rates_map = rates_from_z(res.x)
        point_map = kinetics_mod.reaction_predictor(topo, rates_map)
        ll_map = ll_model.log_likelihood(point_map, [r for _, r in checked_records])

        # Exact Fisher matrix in active probit coords using Woodbury Kalman Gram
        fisher_act = np.zeros((active_dim, active_dim), dtype=float)
        eps = 1e-3
        for cfg, rec in checked_records:
            rho = math.exp(-cfg["sample_every"] / ll_model.drift_time)
            ch_tuple = tuple(cfg["channels"])
            _, base_vals = kinetics_mod._point_readout(point_map, cfg, ch_tuple)
            J_ch = np.zeros((len(rec.times), len(ch_tuple), active_dim), dtype=float)
            for j in range(active_dim):
                zp = res.x.copy()
                zp[j] += eps
                pt_p = kinetics_mod.reaction_predictor(topo, rates_from_z(zp))
                _, vp = kinetics_mod._point_readout(pt_p, cfg, ch_tuple)
                if np.all(np.isfinite(vp)):
                    J_ch[:, :, j] = (vp - base_vals) / eps
            for c_i, ch_name in enumerate(ch_tuple):
                if ch_name == "z":
                    continue
                J = J_ch[:, c_i, :]
                if ch_name == kinetics_mod.ASSAY_CHANNEL:
                    fisher_act += (J.T @ J) / (ll_model.assay_noise ** 2)
                else:
                    m = base_vals[:, c_i]
                    JM = np.column_stack((J, m))
                    G_all, _ = ar1_kalman_gram_and_quad(JM, None, ll_model.noise, ll_model.drift_sd, rho)
                    G_jj = G_all[:active_dim, :active_dim]
                    g_jm = G_all[:active_dim, active_dim]
                    m_inv_m = float(G_all[active_dim, active_dim])
                    sg2 = ll_model.gain_sd ** 2
                    fisher_act += G_jj - (sg2 / (1.0 + sg2 * m_inv_m)) * np.outer(g_jm, g_jm)

        fisher_full = np.zeros((8, 8), dtype=float)
        fisher_full[:active_dim, :active_dim] = fisher_act
        log_ev = _laplace_log_evidence(ll_map, res.x, fisher_act, log_prior_hyp=-math.log(64.0))
        hypotheses.append((log_ev, topo, z_map_full, fisher_full))

    hypotheses.sort(key=lambda item: -item[0])
    max_ev = hypotheses[0][0]
    raw_w = [math.exp(max(-50.0, ev - max_ev)) for ev, *_ in hypotheses]
    w_norm = _legal_weights(raw_w, k_max)

    members = []
    if len(w_norm) == 1:
        _, topo, z_map, fisher = hypotheses[0]
        z_draws = _sample_laplace_probit(rng, z_map, fisher, k_max)
        for z_d in z_draws:
            rates = tuple(float(_probit_loguniform(z_d[i], lo, hi)) for i, (lo, hi) in enumerate(_KINETICS_RANGES))
            members.append({"predictor": kinetics_mod.reaction_predictor(topo, rates), "weight": 1.0 / k_max})
    else:
        for (_, topo, z_map, fisher), w in zip(hypotheses[: len(w_norm)], w_norm, strict=True):
            z_d = _sample_laplace_probit(rng, z_map, fisher, 1)[0]
            rates = tuple(float(_probit_loguniform(z_d[i], lo, hi)) for i, (lo, hi) in enumerate(_KINETICS_RANGES))
            members.append({"predictor": kinetics_mod.reaction_predictor(topo, rates), "weight": float(w)})

    payload = {"members": members}
    kinetics_mod.validate_predictor(payload)
    return payload


# =============================================================================
# GENE REGULATION POSTERIOR SOLVER
# =============================================================================

_GENE_SIGN_HYPS = tuple(product((-1, 1), (-1, 1)))


def _sample_gene_prior_member(rng: np.random.Generator) -> dict[str, Any]:
    """Sample from the public rule-card / predictor_schema prior (zero secret generator bounds)."""
    def logu(lo: float, hi: float) -> float:
        return float(np.exp(rng.uniform(math.log(lo), math.log(hi))))

    nodes = [
        {
            "id": name,
            "production": logu(0.03, 2.0),
            "degradation": logu(0.25, 4.0),
            "drive_gain": logu(0.04, 3.0),
            "switch_gain": 0.0,
            "joint_gain": 0.0,
        }
        for name in gene_mod.OBSERVED
    ]
    split = math.sqrt(0.25 * 4.0)
    hidden_bounds = ((0.25, split), (split, 4.0))
    hidden_order = [0, 1]
    if rng.random() < 0.5:
        hidden_order.reverse()
    for name, idx in zip(gene_mod.HIDDEN, hidden_order, strict=True):
        lo_d, hi_d = hidden_bounds[idx]
        nodes.append({
            "id": name,
            "production": 0.0,
            "degradation": logu(lo_d, hi_d),
            "drive_gain": 0.0,
            "switch_gain": logu(0.04, 3.0),
            "joint_gain": float(rng.choice((-1, 1))) * logu(0.04, 3.0),
        })
    signs = rng.choice((-1, 1), size=2)
    names = (*gene_mod.OBSERVED, *gene_mod.HIDDEN)
    edges = [
        {
            "source": names[src],
            "target": names[tgt],
            "sign": int(signs[tgt]) * (1 if src == 2 else -1),
            "gain": logu(0.05, 3.0),
            "k": logu(0.03, 3.0),
            "n": float(rng.uniform(1.0, 6.0)),
        }
        for src in (2, 3)
        for tgt in (0, 1)
    ]
    return {"nodes": nodes, "edges": edges}


def _gene_member_from_probit(
    z: np.ndarray,
    signs: tuple[int, int],
    joint_sign: int,
    swap_hidden: bool,
) -> dict[str, Any]:
    # Public rule-card / predictor_schema probit parameterization (zero secret intervals)
    # z[0:6]: visible (a: prod, deg, dg; b: prod, deg, dg)
    # z[6:12]: hidden (decay_f, switch_f, joint_mag_f, decay_s, switch_s, joint_mag_s)
    # z[12:24]: 4 edges (h->a, q->a, h->b, q->b) x (gain, k, n)
    nodes = []
    for i, name in enumerate(gene_mod.OBSERVED):
        off = 3 * i
        nodes.append({
            "id": name,
            "production": float(_probit_loguniform(z[off], 0.03, 2.0)),
            "degradation": float(_probit_loguniform(z[off + 1], 0.25, 4.0)),
            "drive_gain": float(_probit_loguniform(z[off + 2], 0.04, 3.0)),
            "switch_gain": 0.0,
            "joint_gain": 0.0,
        })
    df = float(_probit_loguniform(z[6], 1.0, 4.0))
    gf = float(_probit_loguniform(z[7], 0.04, 3.0))
    jf = joint_sign * float(_probit_loguniform(z[8], 0.04, 3.0))
    ds = float(_probit_loguniform(z[9], 0.25, 1.0))
    gs = float(_probit_loguniform(z[10], 0.04, 3.0))
    js = -joint_sign * float(_probit_loguniform(z[11], 0.04, 3.0))
    hidden_specs = [(df, gf, jf), (ds, gs, js)]
    if swap_hidden:
        hidden_specs.reverse()
    for name, (dec, sg, jg) in zip(gene_mod.HIDDEN, hidden_specs, strict=True):
        nodes.append({"id": name, "production": 0.0, "degradation": dec, "drive_gain": 0.0, "switch_gain": sg, "joint_gain": jg})

    edges = []
    e_idx = 12
    for src_pos, src_name in enumerate(gene_mod.HIDDEN):
        for tgt_idx, tgt_name in enumerate(gene_mod.OBSERVED):
            edge_sign = int(signs[tgt_idx]) * (1 if src_pos == 0 else -1)
            edges.append({
                "source": src_name,
                "target": tgt_name,
                "sign": edge_sign,
                "gain": float(_probit_loguniform(z[e_idx], 0.05, 3.0)),
                "k": float(_probit_loguniform(z[e_idx + 1], 0.03, 3.0)),
                "n": float(_probit_uniform(z[e_idx + 2], 1.0, 6.0)),
            })
            e_idx += 3
    return {"nodes": nodes, "edges": edges}


def _gene_fast_hidden_stages(
    configs: Sequence[dict[str, Any]],
    decay: float,
    switch_gain: float,
    joint_gain: float,
    *,
    hidden_name: str | None = None,
    internal_step: float = gene_mod.INTERNAL_STEP,
) -> tuple[np.ndarray, list[np.ndarray], np.ndarray]:
    """Fast vectorized RK4 integration of a hidden node, returning (traj, per_cfg, rk4_stages)."""
    max_seg = max(len(c["drive"]) for c in configs)
    steps_per_seg = round(1.0 / internal_step)
    n_cfg = len(configs)
    drives = np.zeros((n_cfg, max_seg), dtype=float)
    switches = np.zeros((n_cfg, max_seg), dtype=float)
    for idx, c in enumerate(configs):
        L = len(c["drive"])
        drives[idx, :L] = c["drive"]
        switches[idx, :L] = c["switch"]
    mult = np.array(
        [float(c.get("knockdown", {}).get(hidden_name, 1.0)) if hidden_name else 1.0 for c in configs],
        dtype=float,
    )

    total_ticks = max_seg * steps_per_seg
    traj = np.zeros((n_cfg, total_ticks + 1), dtype=float)
    stages = np.zeros((n_cfg, total_ticks, 4), dtype=float)
    state = np.zeros(n_cfg, dtype=float)
    h = internal_step
    for seg in range(max_seg):
        base = np.maximum(0.0, switches[:, seg] * switch_gain + (drives[:, seg] * switches[:, seg]) * joint_gain) * mult
        for tick in range(seg * steps_per_seg, (seg + 1) * steps_per_seg):
            s1 = state
            k1 = base - decay * s1
            s2 = s1 + 0.5 * h * k1
            k2 = base - decay * s2
            s3 = s1 + 0.5 * h * k2
            k3 = base - decay * s3
            s4 = s1 + h * k3
            k4 = base - decay * s4
            stages[:, tick, 0] = s1
            stages[:, tick, 1] = s2
            stages[:, tick, 2] = s3
            stages[:, tick, 3] = s4
            state = s1 + (h / 6.0) * (k1 + 2.0 * (k2 + k3) + k4)
            traj[:, tick + 1] = state
    per_cfg = []
    for idx, c in enumerate(configs):
        stride = round(c["sample_every"] / internal_step)
        end_tick = len(c["drive"]) * steps_per_seg + 1
        per_cfg.append(traj[idx, :end_tick:stride])
    return traj, per_cfg, stages


def _gene_fast_hidden(
    configs: Sequence[dict[str, Any]],
    decay: float,
    switch_gain: float,
    joint_gain: float,
    *,
    hidden_name: str | None = None,
    internal_step: float = gene_mod.INTERNAL_STEP,
) -> tuple[np.ndarray, list[np.ndarray]]:
    """Fast vectorized RK4 integration of a single decoupled hidden node across all configs."""
    traj, per_cfg, _ = _gene_fast_hidden_stages(
        configs,
        decay,
        switch_gain,
        joint_gain,
        hidden_name=hidden_name,
        internal_step=internal_step,
    )
    return traj, per_cfg


def _gene_fast_observed(
    configs: Sequence[dict[str, Any]],
    hidden_traj: np.ndarray,
    prod: float,
    deg: float,
    dg: float,
    edges_to_target: Sequence[tuple[int, int, float, float, float]],
    *,
    target_name: str | None = None,
    hidden_stages: np.ndarray | None = None,
    internal_step: float = gene_mod.INTERNAL_STEP,
) -> list[np.ndarray]:
    """Fast vectorized RK4 integration of one observed node (a or b) given hidden trajectories and knockdown."""
    max_seg = max(len(c["drive"]) for c in configs)
    steps_per_seg = round(1.0 / internal_step)
    n_cfg = len(configs)
    drives = np.zeros((n_cfg, max_seg), dtype=float)
    for idx, c in enumerate(configs):
        L = len(c["drive"])
        drives[idx, :L] = c["drive"]
    mult = np.array(
        [float(c.get("knockdown", {}).get(target_name, 1.0)) if target_name else 1.0 for c in configs],
        dtype=float,
    )

    total_ticks = max_seg * steps_per_seg
    state = np.full(n_cfg, prod / deg, dtype=float)
    y0 = state.copy()
    traj = np.zeros((n_cfg, total_ticks + 1), dtype=float)
    h = internal_step

    if hidden_stages is not None:
        forcing_s = np.zeros((n_cfg, total_ticks, 4), dtype=float)
        for h_slot, sign, gain, k_val, n_exp in edges_to_target:
            src = np.maximum(hidden_stages[:, :, :, h_slot], 0.0)
            pow_src = src ** n_exp
            forcing_s += (sign * gain) * (pow_src / (k_val ** n_exp + pow_src))
        for seg in range(max_seg):
            base_d = prod + drives[:, seg] * dg
            for tick in range(seg * steps_per_seg, (seg + 1) * steps_per_seg):
                f1 = forcing_s[:, tick, 0]
                f2 = forcing_s[:, tick, 1]
                f3 = forcing_s[:, tick, 2]
                f4 = forcing_s[:, tick, 3]
                k1 = np.maximum(base_d + f1, 0.0) * mult - deg * state
                k2 = np.maximum(base_d + f2, 0.0) * mult - deg * (state + 0.5 * h * k1)
                k3 = np.maximum(base_d + f3, 0.0) * mult - deg * (state + 0.5 * h * k2)
                k4 = np.maximum(base_d + f4, 0.0) * mult - deg * (state + h * k3)
                state = state + (h / 6.0) * (k1 + 2.0 * (k2 + k3) + k4)
                traj[:, tick + 1] = state - y0
    else:
        forcing = np.zeros((n_cfg, total_ticks + 1), dtype=float)
        for h_slot, sign, gain, k_val, n_exp in edges_to_target:
            src = np.maximum(hidden_traj[:, :, h_slot], 0.0)
            pow_src = src ** n_exp
            forcing += (sign * gain) * (pow_src / (k_val ** n_exp + pow_src))
        for seg in range(max_seg):
            base_d = prod + drives[:, seg] * dg
            for tick in range(seg * steps_per_seg, (seg + 1) * steps_per_seg):
                f0 = forcing[:, tick]
                f1 = forcing[:, tick + 1]
                fm = 0.5 * (f0 + f1)
                k1 = np.maximum(base_d + f0, 0.0) * mult - deg * state
                k2 = np.maximum(base_d + fm, 0.0) * mult - deg * (state + 0.5 * h * k1)
                k3 = np.maximum(base_d + fm, 0.0) * mult - deg * (state + 0.5 * h * k2)
                k4 = np.maximum(base_d + f1, 0.0) * mult - deg * (state + h * k3)
                state = state + (h / 6.0) * (k1 + 2.0 * (k2 + k3) + k4)
                traj[:, tick + 1] = state - y0

    out = []
    for idx, c in enumerate(configs):
        stride = round(c["sample_every"] / internal_step)
        end_tick = len(c["drive"]) * steps_per_seg + 1
        out.append(traj[idx, :end_tick:stride])
    return out


def _fit_gene_posterior(
    records: Sequence[ObservedRecord],
    rng: np.random.Generator,
    level_spec: Any | None,
    max_members: int,
) -> dict[str, Any]:
    k_max = max(1, min(int(max_members), gene_mod.shared.MAX_MEMBERS))
    if not records:
        members = [_sample_gene_prior_member(rng) for _ in range(k_max)]
        return gene_mod.validate_predictor({"members": members, "weights": [1.0 / k_max] * k_max})

    ll_model = GeneExactLikelihood(level_spec)
    checked = [
        (
            gene_mod.validate_experiment({k: v for k, v in rec.config.items() if k != "episode_seed"}),
            rec,
            rec.instrument is not None or any(c in rec.channels for c in (*gene_mod.PROXIES, *gene_mod.DRIFT_REFERENCES)),
        )
        for rec in records
    ]
    all_configs = [cfg for cfg, _, _ in checked]
    proxy_indices = [i for i, (_, _, has_p) in enumerate(checked) if has_p]
    proxy_configs = [checked[i][0] for i in proxy_indices]
    has_switch = any(any(abs(v) > 1e-9 for v in cfg["switch"]) for cfg in all_configs)

    # Precompute Cholesky whitening for each observed record & channel (a, b)
    # Using exact 2-obs conditional covariance or 1D AR(1) Cholesky so least_squares is pure C/BLAS!
    whitened_obs: dict[str, list[tuple[np.ndarray, np.ndarray]]] = {"a": [], "b": []}
    for cfg, rec, has_p in checked:
        rho = math.exp(-ll_model.drift_decay * cfg["sample_every"])
        T = len(rec.times)
        idx = np.arange(T)
        K_mat = (ll_model.drift_scale ** 2) * (rho ** np.abs(idx[:, None] - idx[None, :]))
        S_obs = K_mat + (ll_model.noise_scale ** 2) * np.eye(T)
        if has_p:
            S_ref = K_mat + (ll_model.proxy_noise_scale ** 2) * np.eye(T)
            S_inv_ref = np.linalg.inv(S_ref)
            S_cond = S_obs - K_mat @ S_inv_ref @ K_mat
            W = np.linalg.solve(np.linalg.cholesky(S_cond), np.eye(T))
            for ch_name, ref_name in zip(gene_mod.OBSERVED, gene_mod.DRIFT_REFERENCES, strict=True):
                if ch_name in rec.channels and ref_name in rec.channels:
                    y_eff = rec.channels[ch_name] - K_mat @ (S_inv_ref @ rec.channels[ref_name])
                    whitened_obs[ch_name].append((W @ y_eff, W))
                elif ch_name in rec.channels:
                    W1 = np.linalg.solve(np.linalg.cholesky(S_obs), np.eye(T))
                    whitened_obs[ch_name].append((W1 @ rec.channels[ch_name], W1))
        else:
            W1 = np.linalg.solve(np.linalg.cholesky(S_obs), np.eye(T))
            for ch_name in gene_mod.OBSERVED:
                if ch_name in rec.channels:
                    whitened_obs[ch_name].append((W1 @ rec.channels[ch_name], W1))

    # Step 1: Fit hidden block (z[6:12], joint_sign, swap_hidden) if proxy records exist
    hidden_cands: list[tuple[float, np.ndarray, int, bool, np.ndarray]] = []
    if proxy_indices:
        for joint_sign in (-1, 1):
            for swap_hidden in (False, True):
                def resid_hidden(zh: np.ndarray, _js=joint_sign, _sw=swap_hidden) -> np.ndarray:
                    df = float(_probit_loguniform(zh[0], 1.0, 4.0))
                    gf = float(_probit_loguniform(zh[1], 0.04, 3.0))
                    jf = _js * float(_probit_loguniform(zh[2], 0.04, 3.0))
                    ds = float(_probit_loguniform(zh[3], 0.25, 1.0))
                    gs = float(_probit_loguniform(zh[4], 0.04, 3.0))
                    js = -_js * float(_probit_loguniform(zh[5], 0.04, 3.0))
                    _, f_preds = _gene_fast_hidden(
                        proxy_configs, df, gf, jf, hidden_name="q" if _sw else "h"
                    )
                    _, s_preds = _gene_fast_hidden(
                        proxy_configs, ds, gs, js, hidden_name="h" if _sw else "q"
                    )
                    p1, p2 = (s_preds, f_preds) if _sw else (f_preds, s_preds)
                    parts = [zh]
                    for i_loc, i_rec in enumerate(proxy_indices):
                        rec = checked[i_rec][1]
                        if "proxy_1" in rec.channels:
                            parts.append((rec.channels["proxy_1"] - p1[i_loc]) / ll_model.proxy_noise_scale)
                        if "proxy_2" in rec.channels:
                            parts.append((rec.channels["proxy_2"] - p2[i_loc]) / ll_model.proxy_noise_scale)
                    return np.concatenate(parts)

                res = least_squares(resid_hidden, np.zeros(6), bounds=(-3.8, 3.8), max_nfev=180, xtol=1e-5, ftol=1e-5)
                loss = float(np.sum(res.fun ** 2))
                j_data = res.jac[6:]
                fh = j_data.T @ j_data if len(j_data) else np.zeros((6, 6))
                hidden_cands.append((loss, res.x.copy(), joint_sign, swap_hidden, fh))
        hidden_cands.sort(key=lambda x: x[0])
        hidden_cands = hidden_cands[:1] if (len(hidden_cands) > 1 and hidden_cands[1][0] - hidden_cands[0][0] > 10.0) else hidden_cands[:2]
    else:
        if not has_switch:
            hidden_cands = [(0.0, np.zeros(6), 1, False, np.zeros((6, 6)))]
        else:
            hidden_cands = [
                (0.0, rng.normal(0.0, 0.7, 6), int(js), False, np.zeros((6, 6)))
                for js in (-1, 1)
                for _ in range(2)
            ]

    # Step 2: Fit channel a and channel b INDEPENDENTLY given hidden trajectory, with linear-ridge warm start!
    from scipy.special import ndtri
    def _inv_logu(val: float, lo: float, hi: float) -> float:
        u = float(np.clip((math.log(max(lo * 1.001, min(hi * 0.999, val))) - math.log(lo)) / (math.log(hi) - math.log(lo)), 0.002, 0.998))
        return float(ndtri(u))

    hypotheses = []
    for _, zh_map, joint_sign, swap_hidden, f_hidden in hidden_cands:
        df = float(_probit_loguniform(zh_map[0], 1.0, 4.0))
        gf = float(_probit_loguniform(zh_map[1], 0.04, 3.0))
        jf = joint_sign * float(_probit_loguniform(zh_map[2], 0.04, 3.0))
        ds = float(_probit_loguniform(zh_map[3], 0.25, 1.0))
        gs = float(_probit_loguniform(zh_map[4], 0.04, 3.0))
        js = -joint_sign * float(_probit_loguniform(zh_map[5], 0.04, 3.0))
        f_traj, _, f_stages = _gene_fast_hidden_stages(
            all_configs, df, gf, jf, hidden_name="q" if swap_hidden else "h"
        )
        s_traj, _, s_stages = _gene_fast_hidden_stages(
            all_configs, ds, gs, js, hidden_name="h" if swap_hidden else "q"
        )
        hidden_traj = np.stack((s_traj, f_traj) if swap_hidden else (f_traj, s_traj), axis=-1)
        hidden_stages = np.stack((s_stages, f_stages) if swap_hidden else (f_stages, s_stages), axis=-1)

        # Build fast linear-ridge basis for warm-starting (prod, deg, dg, k_h, k_q, gain_h, gain_q)
        per_channel_fits: dict[str, dict[int, tuple[float, np.ndarray, np.ndarray]]] = {"a": {}, "b": {}}
        h_scale = max(0.05, float(np.percentile(np.maximum(hidden_traj[:, :, 0], 0.0), 90)))
        q_scale = max(0.05, float(np.percentile(np.maximum(hidden_traj[:, :, 1], 0.0), 90)))
        k_h_grid = (0.25 * h_scale, 0.55 * h_scale, 0.95 * h_scale) if has_switch else (0.35,)
        k_q_grid = (0.25 * q_scale, 0.55 * q_scale, 0.95 * q_scale) if has_switch else (0.35,)

        for ch_name in gene_mod.OBSERVED:
            w_list = whitened_obs[ch_name]
            y_stack = np.concatenate([wy for wy, _ in w_list])
            n_ch_params = 9 if has_switch else 3
            has_kd_ch = any(abs(float(c.get("knockdown", {}).get(ch_name, 1.0)) - 1.0) > 1e-9 for c in all_configs)

            # Linear warm start over (deg, k_h, k_q)
            best_warm = {1: (math.inf, np.zeros(n_ch_params)), -1: (math.inf, np.zeros(n_ch_params))}
            for deg_try in (0.6, 1.0, 1.6):
                prod_resp = _gene_fast_observed(
                    all_configs, hidden_traj, 1.0, deg_try, 0.0, [],
                    target_name=ch_name, hidden_stages=hidden_stages,
                )
                drv_resp_sum = _gene_fast_observed(
                    all_configs, hidden_traj, 1.0, deg_try, 1.0, [],
                    target_name=ch_name, hidden_stages=hidden_stages,
                )
                drv_resp = [d - p for d, p in zip(drv_resp_sum, prod_resp, strict=True)]
                phi_prod = np.concatenate([W_mat @ mu for mu, (_, W_mat) in zip(prod_resp, w_list, strict=True)])
                phi_drv = np.concatenate([W_mat @ mu for mu, (_, W_mat) in zip(drv_resp, w_list, strict=True)])
                if not has_switch:
                    if has_kd_ch:
                        X0 = np.column_stack((phi_prod, phi_drv))
                        b0 = np.linalg.solve(X0.T @ X0 + 0.02 * np.eye(2), X0.T @ y_stack)
                        prod_w = float(np.clip(b0[0], 0.03, 2.0))
                        dg_w = float(np.clip(b0[1], 0.04, 3.0))
                        err = float(np.sum((y_stack - X0 @ np.array([prod_w, dg_w])) ** 2))
                    else:
                        prod_w = 1.0
                        dg_w = max(0.04, float(np.dot(phi_drv, y_stack) / max(float(np.dot(phi_drv, phi_drv)) + 1e-3, 1e-8)))
                        err = float(np.sum((y_stack - dg_w * phi_drv) ** 2))
                    if err < best_warm[1][0]:
                        z_w = np.array([_inv_logu(prod_w, 0.03, 2.0), _inv_logu(deg_try, 0.25, 4.0), _inv_logu(dg_w, 0.04, 3.0)])
                        best_warm[1] = (err, z_w)
                    continue
                for kh in k_h_grid:
                    h_resp_sum = _gene_fast_observed(
                        all_configs, hidden_traj, 1.0, deg_try, 0.0, [(0, 1, 1.0, kh, 2.5)],
                        target_name=ch_name, hidden_stages=hidden_stages,
                    )
                    h_resp = [hr - pr for hr, pr in zip(h_resp_sum, prod_resp, strict=True)]
                    phi_h = np.concatenate([W_mat @ mu for mu, (_, W_mat) in zip(h_resp, w_list, strict=True)])
                    for kq in k_q_grid:
                        q_resp_sum = _gene_fast_observed(
                            all_configs, hidden_traj, 1.0, deg_try, 0.0, [(1, 1, 1.0, kq, 2.5)],
                            target_name=ch_name, hidden_stages=hidden_stages,
                        )
                        q_resp = [qr - pr for qr, pr in zip(q_resp_sum, prod_resp, strict=True)]
                        phi_q = np.concatenate([W_mat @ mu for mu, (_, W_mat) in zip(q_resp, w_list, strict=True)])
                        if has_kd_ch:
                            X_lin = np.column_stack((phi_drv, phi_h, phi_q, phi_prod))
                            beta = np.linalg.solve(X_lin.T @ X_lin + 0.02 * np.eye(4), X_lin.T @ y_stack)
                            prod_w = float(np.clip(beta[3], 0.03, 2.0))
                        else:
                            X_lin = np.column_stack((phi_drv, phi_h, phi_q))
                            beta = np.linalg.solve(X_lin.T @ X_lin + 0.02 * np.eye(3), X_lin.T @ y_stack)
                            prod_w = 1.0
                        beta[0] = max(0.04, float(beta[0]))
                        err = float(np.sum((y_stack - X_lin @ beta) ** 2))
                        # Note: edge h has sign s_ch, edge q has sign -s_ch
                        for s_ch in (-1, 1):
                            if beta[1] * s_ch > 0 and beta[2] * (-s_ch) > 0:
                                pen = 0.0
                            else:
                                pen = 1e6
                            if err + pen < best_warm[s_ch][0]:
                                z_w = np.array([
                                    _inv_logu(prod_w, 0.03, 2.0),
                                    _inv_logu(deg_try, 0.25, 4.0),
                                    _inv_logu(beta[0], 0.04, 3.0),
                                    _inv_logu(max(0.05, abs(float(beta[1]))), 0.05, 3.0),
                                    _inv_logu(kh, 0.03, 3.0),
                                    -0.4,
                                    _inv_logu(max(0.05, abs(float(beta[2]))), 0.05, 3.0),
                                    _inv_logu(kq, 0.03, 3.0),
                                    -0.4,
                                ])
                                best_warm[s_ch] = (err + pen, z_w)

            for s_ch in ((-1, 1) if has_switch else (1,)):
                z0_ch = best_warm[s_ch][1]
                if not np.any(z0_ch):
                    z0_ch = np.zeros(n_ch_params, dtype=float)
                    z0_ch[0] = _inv_logu(1.0, 0.03, 2.0)

                def resid_ch(z_c: np.ndarray, _s=s_ch, _ch=ch_name) -> np.ndarray:
                    prod = float(_probit_loguniform(z_c[0], 0.03, 2.0))
                    deg = float(_probit_loguniform(z_c[1], 0.25, 4.0))
                    dg = float(_probit_loguniform(z_c[2], 0.04, 3.0))
                    if has_switch:
                        edges_t = [
                            (0, _s, float(_probit_loguniform(z_c[3], 0.05, 3.0)), float(_probit_loguniform(z_c[4], 0.03, 3.0)), float(_probit_uniform(z_c[5], 1.0, 6.0))),
                            (1, -_s, float(_probit_loguniform(z_c[6], 0.05, 3.0)), float(_probit_loguniform(z_c[7], 0.03, 3.0)), float(_probit_uniform(z_c[8], 1.0, 6.0))),
                        ]
                    else:
                        edges_t = []
                    preds = _gene_fast_observed(
                        all_configs, hidden_traj, prod, deg, dg, edges_t,
                        target_name=_ch, hidden_stages=hidden_stages,
                    )
                    parts = [z_c]
                    for mu, (wy, W_mat) in zip(preds, w_list, strict=True):
                        parts.append(wy - W_mat @ mu)
                    return np.concatenate(parts)

                res = least_squares(resid_ch, np.clip(z0_ch, -3.5, 3.5), bounds=(-3.8, 3.8), max_nfev=150, xtol=1e-4, ftol=1e-4)
                j_sub = res.jac[n_ch_params:]
                f_sub = j_sub.T @ j_sub if len(j_sub) else np.zeros((n_ch_params, n_ch_params))
                per_channel_fits[ch_name][s_ch] = (float(np.sum(res.fun ** 2)), res.x.copy(), f_sub)

        for sa in ((-1, 1) if has_switch else (1,)):
            for sb in ((-1, 1) if has_switch else (1,)):
                _, za, fa = per_channel_fits["a"][sa]
                _, zb, fb = per_channel_fits["b"][sb]
                z_map = np.zeros(24, dtype=float)
                z_map[0:3] = za[:3]
                z_map[3:6] = zb[:3]
                z_map[6:12] = zh_map
                fisher = np.zeros((24, 24), dtype=float)
                fisher[6:12, 6:12] = f_hidden
                fisher[0:3, 0:3] = fa[:3, :3]
                fisher[3:6, 3:6] = fb[:3, :3]
                if has_switch:
                    # Edge mapping in _gene_member_from_probit:
                    # z[12:15]=h->a, z[15:18]=h->b, z[18:21]=q->a, z[21:24]=q->b
                    z_map[12:15] = za[3:6]
                    z_map[18:21] = za[6:9]
                    z_map[15:18] = zb[3:6]
                    z_map[21:24] = zb[6:9]
                    idx_a = [0, 1, 2, 12, 13, 14, 18, 19, 20]
                    idx_b = [3, 4, 5, 15, 16, 17, 21, 22, 23]
                    fisher[np.ix_(idx_a, idx_a)] = fa
                    fisher[np.ix_(idx_b, idx_b)] = fb

                signs = (sa, sb)
                mem_map = _gene_member_from_probit(z_map, signs, joint_sign, swap_hidden)
                ll_map = ll_model.log_likelihood(mem_map, [r for _, r, _ in checked])
                log_ev = _laplace_log_evidence(ll_map, z_map, fisher, log_prior_hyp=-math.log(len(_GENE_SIGN_HYPS)))
                hypotheses.append((log_ev, signs, joint_sign, swap_hidden, z_map, fisher))

    hypotheses.sort(key=lambda item: -item[0])
    max_ev = hypotheses[0][0]
    raw_w = [math.exp(max(-50.0, ev - max_ev)) for ev, *_ in hypotheses]
    w_norm = _legal_weights(raw_w, k_max)

    members = []
    if len(w_norm) == 1:
        _, signs, joint_sign, swap_hidden, z_map, fisher = hypotheses[0]
        z_draws = _sample_laplace_probit(rng, z_map, fisher, k_max)
        for z_d in z_draws:
            members.append(_gene_member_from_probit(z_d, signs, joint_sign, swap_hidden))
        weights = [1.0 / k_max] * k_max
    else:
        for (_, signs, joint_sign, swap_hidden, z_map, fisher), _w in zip(hypotheses[: len(w_norm)], w_norm, strict=True):
            z_d = _sample_laplace_probit(rng, z_map, fisher, 1)[0]
            members.append(_gene_member_from_probit(z_d, signs, joint_sign, swap_hidden))
        weights = w_norm

    return gene_mod.validate_predictor({"members": members, "weights": weights})


# =============================================================================
# MECHANICS POSTERIOR SOLVER
# =============================================================================

def _sample_mechanics_prior_payload(rng: np.random.Generator) -> dict[str, Any]:
    """Sample a legal RestrictedPredictor from the true SimulationUniverse prior (zero truth)."""
    size = int(rng.integers(3, 5))
    base = np.linspace(0.45, 2.05, size)
    rates = np.sort(base + rng.uniform(-0.08, 0.08, size))
    omega = 2.0 * math.pi * rates
    damping = rng.uniform(0.025, 0.075, size)
    raw_edges = rng.uniform(0.015, 0.095, (size, size)) * (rng.random((size, size)) < 0.62)
    raw_edges = np.triu(raw_edges, 1)
    edges = raw_edges + raw_edges.T
    lap = np.diag(edges.sum(axis=1)) - edges
    stiffness = np.diag(omega ** 2) + (2.0 * math.pi) ** 2 * lap
    drag = 2.0 * damping * omega
    nl_name = ("cubic", "signed_quadratic", "tanh_residual")[int(rng.integers(0, 3))]
    nl_str = float(rng.uniform(0.012, 0.032))

    act_mix = rng.normal(size=(4, size))
    act_mix /= np.linalg.norm(act_mix, axis=1, keepdims=True)
    nuisance = int(rng.integers(0, 5))
    main_idx = [i for i in range(5) if i != nuisance]
    rank = int(rng.integers(2, min(4, size + 1)))
    trans = rng.normal(size=(rank, size))
    trans /= np.linalg.norm(trans, axis=1, keepdims=True)
    loading = rng.normal(size=(4, rank))
    smix = loading @ trans
    smix = rng.uniform(2.4, 3.6, (4, 1)) * smix / np.linalg.norm(smix, axis=1, keepdims=True)
    sbias = rng.uniform(-0.12, 0.12, 4)

    obs = np.zeros((5, size), dtype=float)
    bias = np.zeros(5, dtype=float)
    obs[main_idx] = 0.85 * smix
    bias[main_idx] = 0.85 * sbias

    l_size = int(rng.integers(2, 4))
    l_rates = np.sort(np.linspace(13.0, 20.5, l_size) + rng.uniform(-1.1, 1.1, l_size))
    l_omega = 2.0 * math.pi * l_rates
    l_damp = rng.uniform(0.005, 0.010, l_size)
    l_init = rng.uniform(0.006, 0.014, l_size)
    l_act = 0.011 * rng.uniform(0.7, 1.0, (4, l_size)) * rng.choice((-1.0, 1.0), (4, l_size))
    n_pairs = len(LatentBand.intensity_pairs(l_size))
    l_fb = 0.08 * rng.uniform(1.0, 2.6, (size, n_pairs)) * rng.choice((-1.0, 1.0), (size, n_pairs))
    l_ref = float(np.mean(l_rates))

    return {
        "template": "dynamical_system",
        "state_dimension": size,
        "coupling_matrix": stiffness.tolist(),
        "damping_matrix": np.diag(drag).tolist(),
        "nonlinearity": nl_name,
        "nonlinear_strength": [nl_str] * size,
        "actuator_map": act_mix.tolist(),
        "observation_map": obs.tolist(),
        "observation_bias": bias.tolist(),
        "integration_step": 0.005,
        "latent": {
            "mode_count": l_size,
            "coupling_matrix": np.diag(l_omega ** 2).tolist(),
            "damping_matrix": np.diag(2.0 * l_damp * l_omega).tolist(),
            "initial_amplitude": l_init.tolist(),
            "drive_map": np.zeros((l_size, size)).tolist(),
            "actuator_map": (l_omega[:, None].T * (l_omega[:, None].T) * 0.0 + (l_omega ** 2) * l_act).tolist(),
            "reference_frequency": l_ref,
            "feedback_map": l_fb.tolist(),
        },
    }


def _detect_mechanics_nuisance(records: Sequence[ObservedRecord]) -> int:
    """Detect the AR(1) nuisance channel via quiet variance or 2nd-difference innovation energy."""
    quiet_vars = np.zeros(5, dtype=float)
    has_quiet = False
    d2_vars = np.zeros(5, dtype=float)
    for rec in records:
        y = np.column_stack([rec.channels[f"c{i}"] for i in range(5)])
        amp = float(rec.config.get("drive_amplitude", 0.25))
        imp = float(rec.config.get("impulse", 0.0))
        init_sc = float(rec.config.get("initial_scale", 0.0))
        if abs(amp) < 1e-4 and abs(imp) < 1e-4 and abs(init_sc) < 1e-4:
            quiet_vars += np.var(y, axis=0)
            has_quiet = True
        if len(y) >= 3:
            d2 = np.diff(y, n=2, axis=0)
            d2_vars += np.var(d2, axis=0)
    if has_quiet:
        return int(np.argmax(quiet_vars))
    return int(np.argmax(d2_vars))


def _integrate_latent_state_backwards(
    *,
    position: np.ndarray,
    velocity: np.ndarray,
    steps: int,
    spacing: float,
    coupling: np.ndarray,
    damping: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Integrate unforced L1 ODE backwards from `steps * spacing` to `t = 0`."""
    modes = position.shape[0]
    state = np.concatenate((position, velocity)).astype(float, copy=True)
    lin = np.block([[np.zeros((modes, modes)), np.eye(modes)], [-coupling, -damping]])
    for _ in range(steps):
        k1 = lin @ state
        k2 = lin @ (state - 0.5 * spacing * k1)
        k3 = lin @ (state - 0.5 * spacing * k2)
        k4 = lin @ (state - spacing * k3)
        state = state - (spacing / 6.0) * (k1 + 2.0 * (k2 + k3) + k4)
    return state[:modes], state[modes:]


def _fit_mechanics_hidden_from_ports(
    records: Sequence[ObservedRecord],
    rng: np.random.Generator,
) -> dict[str, Any] | None:
    """Identify hidden band (frequencies, dampings, initial, actuator_mix, port_mix) from port traces."""
    port_items: list[tuple[ObservedRecord, dict[str, Any]]] = []
    for rec in records:
        if not rec.instrument_readouts:
            continue
        items = (
            list(rec.instrument_readouts.values())
            if isinstance(rec.instrument_readouts, Mapping)
            else list(rec.instrument_readouts)
        )
        if items:
            port_items.append((rec, items))

    if not port_items:
        return None

    # Gather hidden-band traces from wideband taps or direct resonator readouts
    # First check if wideband taps exist (center >= 25.0)
    wideband_records: list[mech_baseline._PortRecord] = []
    for rec, items in port_items:
        times = rec.times
        # Check spacing matches INTERNAL_STEP or interpolate onto INTERNAL_STEP
        dt = float(np.median(np.diff(times))) if len(times) > 1 else MECH_INTERNAL_STEP
        port_cols: dict[int, np.ndarray] = {}
        for item in items:
            spec = item.get("instrument", item)
            center, quality, port, gain = MechanicsExactLikelihood._parse_resonator_spec(spec)
            if "channels" in item:
                arr = np.column_stack([item["channels"]["p0"], item["channels"]["p1"], item["channels"]["p2"]])
            else:
                arr = np.asarray(item["rows"], dtype=float)
            if center >= 25.0 and abs(dt - MECH_INTERNAL_STEP) < 1e-6:
                port_cols[port] = mech_baseline._recover_port_field(times, arr, center=center, quality=quality, gain=gain).ravel()
        if len(port_cols) == 4:
            sensors = np.column_stack([rec.channels[f"c{i}"] for i in range(5)])
            field = np.column_stack([port_cols[p] for p in range(4)])
            wideband_records.append(mech_baseline._PortRecord(
                times=times,
                field=field,
                sensors=sensors,
                amplitude=float(rec.config.get("drive_amplitude", 0.25)),
                rate=float(rec.config.get("drive_rate", 0.8)),
                actuator=int(rec.config.get("actuator", 0)),
                impulse=float(rec.config.get("impulse", 0.0)),
            ))

    if wideband_records and len(wideband_records) >= 2:
        # Use spectral peak detection on high-passed port fields + exact port-field least squares
        spacing = MECH_INTERNAL_STEP
        hidden_parts = [item.field - mech_baseline._low_pass(item.field, spacing) for item in wideband_records]
        interior_stack = np.vstack([part[mech_baseline._interior(item.times.size)] for part, item in zip(hidden_parts, wideband_records, strict=True)])
        if float(np.max(np.abs(interior_stack))) > 1e-8:
            basis = mech_baseline._principal_basis(interior_stack, relative_floor=0.02)[:, : LatentBand.MAX_MODES]
            modes = max(1, min(LatentBand.MAX_MODES, basis.shape[1]))
            basis = basis[:, :modes]
            latent_design, latent_target = [], []
            for part, item in zip(hidden_parts, wideband_records, strict=True):
                win = mech_baseline._interior(item.times.size)
                lat = part @ basis
                lvel, lacc = mech_baseline._derivatives(lat, spacing)
                drv = mech_baseline._drive_columns(item.times, amplitude=item.amplitude, rate=item.rate, actuator=item.actuator)
                above = item.rate > mech_baseline._BAND_EDGE
                latent_design.append(np.column_stack((-lat[win], -lvel[win], (drv if above else np.zeros_like(drv))[win])))
                latent_target.append(lacc[win])
            X_lat = np.vstack(latent_design)
            Y_lat = np.vstack(latent_target)
            # Ridge toward prior so unobserved actuators stay bounded/prior-like
            ridge = 1e-8 * np.eye(X_lat.shape[1])
            coef = np.linalg.solve(X_lat.T @ X_lat + ridge, X_lat.T @ Y_lat)
            l_coupling = coef[:modes].T
            l_damping = coef[modes : 2 * modes].T
            l_actuator = coef[2 * modes :].copy()
            # Recover initial state from quiet (or low-impulse) record and actuator rows from impulse trials
            eigs = np.sqrt(np.maximum(0.0, np.real(np.linalg.eigvals(l_coupling)))) / (2.0 * math.pi)
            ref_freq = float(np.clip(np.mean(eigs) if len(eigs) else 16.75, 10.0, 25.0))
            quiet_idx = next(
                (i for i, item in enumerate(wideband_records) if abs(item.amplitude) < 1e-4 and abs(item.impulse) < 1e-4),
                0,
            )
            quiet_lat = hidden_parts[quiet_idx] @ basis
            q_rate, _ = mech_baseline._derivatives(quiet_lat, spacing)
            start = mech_baseline._interior(wideband_records[quiet_idx].times.size).start
            l_init, _ = _integrate_latent_state_backwards(
                position=quiet_lat[start], velocity=q_rate[start], steps=start, spacing=spacing,
                coupling=l_coupling, damping=l_damping,
            )
            high_sin_act = {
                item.actuator for item in wideband_records
                if item.rate > mech_baseline._BAND_EDGE and abs(item.amplitude) > 1e-3
            }
            impulse_act_rows: dict[int, list[np.ndarray]] = {}
            for hp, item in zip(hidden_parts, wideband_records, strict=True):
                if abs(item.impulse) > 1e-3:
                    lat_i = hp @ basis
                    rate_i, _ = mech_baseline._derivatives(lat_i, spacing)
                    st_i = mech_baseline._interior(item.times.size).start
                    _, v0 = _integrate_latent_state_backwards(
                        position=lat_i[st_i], velocity=rate_i[st_i], steps=st_i, spacing=spacing,
                        coupling=l_coupling, damping=l_damping,
                    )
                    impulse_act_rows.setdefault(item.actuator, []).append(v0 / item.impulse)
            excited_act = high_sin_act | set(impulse_act_rows.keys())
            for a in range(4):
                if a not in high_sin_act and a in impulse_act_rows:
                    l_actuator[a] = np.mean(impulse_act_rows[a], axis=0)
                elif a not in excited_act:
                    l_actuator[a] = (2.0 * math.pi * ref_freq) ** 2 * 0.011 * rng.uniform(0.7, 1.0, modes) * rng.choice((-1.0, 1.0), modes)
            return {
                "mode_count": modes,
                "coupling_matrix": l_coupling,
                "damping_matrix": l_damping,
                "initial_amplitude": l_init,
                "actuator_map": l_actuator,
                "reference_frequency": ref_freq,
                "hidden_basis": basis,
                "wideband_records": wideband_records,
                "hidden_parts": hidden_parts,
            }
    return None


def _fit_mechanics_posterior(
    records: Sequence[ObservedRecord],
    rng: np.random.Generator,
    level_spec: Any | None,
    max_members: int,
) -> dict[str, Any]:
    k_max = max(1, min(int(max_members), 8))
    if not records:
        members = [{"predictor": _sample_mechanics_prior_payload(rng), "weight": 1.0 / k_max} for _ in range(k_max)]
        return {"members": members}

    nuisance = _detect_mechanics_nuisance(records)
    main = [i for i in range(5) if i != nuisance]

    # Check if we have full wideband operational records (like C2/C3 full acquisition)
    hidden_fit = _fit_mechanics_hidden_from_ports(records, rng)
    spacing = MECH_INTERNAL_STEP

    if hidden_fit is not None and len(hidden_fit["wideband_records"]) >= 5:
        # Joint two-layer identification (L1 from ports + L0 & L1->L0 feedback from ports/sensors)
        wb_records = hidden_fit["wideband_records"]
        basis = hidden_fit["hidden_basis"]
        modes = hidden_fit["mode_count"]
        l_coupling = hidden_fit["coupling_matrix"]
        l_damping = hidden_fit["damping_matrix"]
        l_actuator = hidden_fit["actuator_map"]
        l_init = hidden_fit["initial_amplitude"]
        ref_freq = hidden_fit["reference_frequency"]

        predicted = [
            mech_baseline._integrate_latent_forward(
                initial=l_init, times=item.times, coupling=l_coupling, damping=l_damping,
                excitation=l_actuator[item.actuator], amplitude=item.amplitude,
                rate=item.rate, impulse=item.impulse,
            )
            for item in wb_records
        ]
        corrected = [
            mech_baseline._low_pass(item.field - pos @ basis.T, spacing)
            for item, (pos, _) in zip(wb_records, predicted, strict=True)
        ]
        full_basis = mech_baseline._principal_basis(
            np.vstack([low[mech_baseline._interior(item.times.size)] for low, item in zip(corrected, wb_records, strict=True)]),
            relative_floor=1e-4,
        )[:, :4]

        def build_slow(obs_basis: np.ndarray):
            des, tgt = [], []
            for low, item, (pos, vel_lat) in zip(corrected, wb_records, predicted, strict=True):
                win = mech_baseline._interior(item.times.size)
                state = low @ obs_basis
                vel, acc = mech_baseline._derivatives(state, spacing)
                intensity = mech_baseline._low_pass(mech_baseline._intensity_channels(pos, vel_lat, ref_freq), spacing)
                drv = mech_baseline._drive_columns(item.times, amplitude=item.amplitude, rate=item.rate, actuator=item.actuator)
                below = item.rate < mech_baseline._BAND_EDGE - mech_baseline._BAND_TRANSITION
                drv_low = drv if below else np.zeros_like(drv)
                des.append(np.column_stack((-state[win], -vel[win], drv_low[win], -intensity[win])))
                tgt.append(acc[win])
            return des, tgt

        best_dim = min(4, full_basis.shape[1])
        best_err = math.inf
        for cand in range(1, full_basis.shape[1] + 1):
            des, tgt = build_slow(full_basis[:, :cand])
            X_tr, Y_tr = np.vstack(des[0::2]), np.vstack(tgt[0::2])
            X_va, Y_va = np.vstack(des[1::2]), np.vstack(tgt[1::2])
            if len(X_tr) == 0 or len(X_va) == 0:
                continue
            fit_w, *_ = np.linalg.lstsq(X_tr, Y_tr, rcond=1e-8)
            resid = Y_va - X_va @ fit_w
            err = float(np.sum(resid ** 2)) / max(float(np.sum(Y_va ** 2)), 1e-30)
            if err < best_err - 1e-6:
                best_err = err
                best_dim = cand

        obs_basis = full_basis[:, :best_dim]
        dim = best_dim
        des_all, tgt_all = build_slow(obs_basis)
        X_obs = np.vstack(des_all)
        Y_obs = np.vstack(tgt_all)
        obs_coef, *_ = np.linalg.lstsq(X_obs, Y_obs, rcond=1e-8)

        # Sensor readout map
        s_des, s_tgt = [], []
        for low, item in zip(corrected, wb_records, strict=True):
            win = mech_baseline._interior(item.times.size)
            st = low @ obs_basis
            usable = np.all(np.abs(item.sensors[win][:, main]) < 0.9, axis=1)
            if np.any(usable):
                s_des.append(np.column_stack((st[win][usable], np.ones(int(np.sum(usable))))))
                s_tgt.append(np.arctanh(item.sensors[win][usable][:, main]) / 0.85)
        sens_coef, *_ = np.linalg.lstsq(np.vstack(s_des), np.vstack(s_tgt), rcond=1e-8)

        coupling = obs_coef[:dim].T
        damping = obs_coef[dim : 2 * dim].T
        act_map = obs_coef[2 * dim : 2 * dim + 4].copy()
        fb_map = obs_coef[2 * dim + 4 :].T.copy()
        observation = np.zeros((5, dim), dtype=float)
        observation_bias = np.zeros(5, dtype=float)
        observation[main] = 0.85 * sens_coef[:dim].T
        observation_bias[main] = 0.85 * sens_coef[dim]

        # Revert unobserved actuators strictly to prior!
        excited_slow_act = {
            item.actuator for item in wb_records
            if (item.rate < mech_baseline._BAND_EDGE and abs(item.amplitude) > 1e-3) or abs(item.impulse) > 1e-3
        }
        has_high_excitation = any(
            (item.rate > mech_baseline._BAND_EDGE and abs(item.amplitude) > 1e-3) or abs(item.impulse) > 1e-3
            for item in wb_records
        )

        members = []
        n_pairs = len(LatentBand.intensity_pairs(modes))
        for m_i in range(k_max):
            am = act_map.copy()
            for a in range(4):
                if a not in excited_slow_act:
                    raw_a = rng.normal(size=dim)
                    am[a] = raw_a / max(float(np.linalg.norm(raw_a)), 1e-8)
            la = l_actuator.copy()
            fb = fb_map.copy()
            if not has_high_excitation:
                fb = 0.08 * rng.uniform(1.0, 2.6, (dim, n_pairs)) * rng.choice((-1.0, 1.0), (dim, n_pairs))
            # Add small Laplace jitter on fitted entries proportional to 1/sqrt(N)
            scale_jitter = 0.015 if m_i > 0 else 0.0
            payload = {
                "template": "dynamical_system",
                "state_dimension": dim,
                "coupling_matrix": (coupling * (1.0 + rng.normal(0.0, scale_jitter, coupling.shape))).tolist(),
                "damping_matrix": damping.tolist(),
                "nonlinearity": "cubic",
                "nonlinear_strength": [0.0] * dim,
                "actuator_map": am.tolist(),
                "observation_map": observation.tolist(),
                "observation_bias": observation_bias.tolist(),
                "integration_step": spacing,
                "latent": {
                    "mode_count": modes,
                    "coupling_matrix": l_coupling.tolist(),
                    "damping_matrix": l_damping.tolist(),
                    "initial_amplitude": l_init.tolist(),
                    "drive_map": np.zeros((modes, dim)).tolist(),
                    "actuator_map": la.tolist(),
                    "reference_frequency": ref_freq,
                    "feedback_map": fb.tolist(),
                },
            }
            # Verify via EnsemblePredictor parser
            RestrictedPredictor.from_payload(payload)
            members.append({"predictor": payload, "weight": 1.0 / k_max})
        return {"members": members}

    # Partial / small-data Mechanics regime: fit only observed slow parameters via exact sensor likelihood + prior
    # Check which actuators and drive bands were observed
    driven_records = [
        rec for rec in records
        if abs(float(rec.config.get("drive_amplitude", 0.0))) > 1e-4 or abs(float(rec.config.get("impulse", 0.0))) > 1e-4
    ]
    # Estimate sensor bias from quiet/mean observations
    all_main = np.vstack([
        np.column_stack([rec.channels[f"c{i}"] for i in main]) for rec in records
    ])
    mean_main = np.clip(np.mean(all_main, axis=0), -0.95, 0.95)
    bias_main_est = np.arctanh(mean_main)  # in tanh(0.85 * ... + bias) coords, bias = atanh(mean)

    if not driven_records:
        # Only quiet trials: only sensor bias is informed, dynamics & latent stay at prior!
        members = []
        for _ in range(k_max):
            p = _sample_mechanics_prior_payload(rng)
            b = np.zeros(5, dtype=float)
            b[main] = bias_main_est + rng.normal(0.0, 0.014 / math.sqrt(max(1, len(all_main))), len(main))
            p["observation_bias"] = b.tolist()
            members.append({"predictor": p, "weight": 1.0 / k_max})
        return {"members": members}

    # Partial driven records: fit slow-layer frequencies/dampings/observed actuators + observation_map
    # in probit space against exact sensor likelihood, leaving unobserved actuators & hidden layer at prior!
    observed_actuators = sorted({int(rec.config.get("actuator", 0)) for rec in driven_records})
    ll_model = MechanicsExactLikelihood(level_spec)
    # Parameterize a 3-mode slow block with probit priors over rates (3), dampings (3), obs_act (len(obs_act)*3), obs_map (4*3)
    # Use a compact fast optimization (max_nfev=25) over slow-layer parameters on visible records
    size = 3
    # Fit sensor_mix subspace via PCA of unsaturated centered visible data
    unsat = np.arctanh(np.clip(all_main, -0.92, 0.92)) - bias_main_est[None, :]
    _, _, vt = np.linalg.svd(unsat, full_matrices=False)
    rank_est = min(size, vt.shape[0])
    obs_basis = np.zeros((4, size), dtype=float)
    obs_basis[:, :rank_est] = vt[:rank_est].T * 2.5

    n_oa = len(observed_actuators)
    # z: [rates(3), dampings(3), act_obs(n_oa * 3)]
    d_opt = 6 + 3 * n_oa

    def make_partial_payload(z_vec: np.ndarray, extra_rng: np.random.Generator | None = None) -> dict[str, Any]:
        rates = np.sort(_probit_uniform(z_vec[:3], 0.37, 2.13))
        omega = 2.0 * math.pi * rates
        damp = _probit_uniform(z_vec[3:6], 0.025, 0.075)
        stiff = np.diag(omega ** 2)
        drag = 2.0 * damp * omega
        act_m = np.zeros((4, size), dtype=float)
        for idx_a, a in enumerate(observed_actuators):
            row = z_vec[6 + 3 * idx_a : 6 + 3 * (idx_a + 1)]
            norm = max(float(np.linalg.norm(row)), 1e-6)
            act_m[a] = row / norm
        for a in range(4):
            if a not in observed_actuators:
                r = (extra_rng or rng).normal(size=size)
                act_m[a] = r / max(float(np.linalg.norm(r)), 1e-8)

        obs_full = np.zeros((5, size), dtype=float)
        bias_full = np.zeros(5, dtype=float)
        obs_full[main] = obs_basis
        bias_full[main] = bias_main_est
        p = _sample_mechanics_prior_payload(extra_rng or rng)
        l_modes = p["latent"]["mode_count"]
        l_pairs = len(LatentBand.intensity_pairs(l_modes))
        p["latent"]["drive_map"] = np.zeros((l_modes, size)).tolist()
        p["latent"]["feedback_map"] = (0.08 * (extra_rng or rng).uniform(1.0, 2.6, (size, l_pairs)) * (extra_rng or rng).choice((-1.0, 1.0), (size, l_pairs))).tolist()
        # Keep hidden layer from prior if no port instruments, or blend if ports exist
        p.update({
            "state_dimension": size,
            "coupling_matrix": stiff.tolist(),
            "damping_matrix": np.diag(drag).tolist(),
            "nonlinearity": "cubic",
            "nonlinear_strength": [0.02] * size,
            "actuator_map": act_m.tolist(),
            "observation_map": obs_full.tolist(),
            "observation_bias": bias_full.tolist(),
            "integration_step": 0.005,
        })
        return p

    def _partial_arrays(z_vec: np.ndarray) -> dict[str, Any]:
        rates = np.sort(_probit_uniform(z_vec[:3], 0.37, 2.13))
        omega = 2.0 * math.pi * rates
        damp = _probit_uniform(z_vec[3:6], 0.025, 0.075)
        stiff = np.diag(omega ** 2)
        drag = 2.0 * damp * omega
        act_m = np.zeros((4, size), dtype=float)
        for idx_a, a in enumerate(observed_actuators):
            row = z_vec[6 + 3 * idx_a : 6 + 3 * (idx_a + 1)]
            norm = max(float(np.linalg.norm(row)), 1e-6)
            act_m[a] = row / norm
        return {
            "size": size,
            "stiffness": stiff,
            "drag": np.diag(drag),
            "nonlinearity": "cubic",
            "nonlinear_strength": np.full(size, 0.02),
            "actuator_mix": act_m,
            "observation_map": np.vstack([obs_basis]),
            "main_indices": tuple(main),
            "sensor_bias": bias_main_est,
            "latent_size": 0,
            "latent_coupling": np.zeros((0, 0)),
            "latent_damping": np.zeros((0, 0)),
            "latent_initial": np.zeros(0),
            "latent_drive": np.zeros((0, size)),
            "latent_actuator_mix": np.zeros((4, 0)),
            "latent_reference": 1.0,
            "latent_feedback": np.zeros((size, 0)),
        }

    def resid_mech_partial(z_vec: np.ndarray) -> np.ndarray:
        arr = _partial_arrays(z_vec)
        p_dict = {
            "kind": "predictor",
            "size": arr["size"],
            "stiffness": arr["stiffness"],
            "damping_matrix": arr["drag"],
            "nonlinearity": 0,
            "nonlinear_strength": arr["nonlinear_strength"],
            "actuator_mix": arr["actuator_mix"],
            "observation_main": obs_basis,
            "bias_main": bias_main_est,
            "main_indices": tuple(main),
            "latent_size": 0,
            "latent_coupling": arr["latent_coupling"],
            "latent_damping": arr["latent_damping"],
            "latent_initial": arr["latent_initial"],
            "latent_drive": arr["latent_drive"],
            "latent_actuator": arr["latent_actuator_mix"],
            "latent_reference": arr["latent_reference"],
            "latent_feedback": arr["latent_feedback"],
        }
        parts = [z_vec]
        for rec in driven_records[:4]:
            dur_fit = min(float(rec.config.get("duration", 6.0)), 1.0)
            _, _, main_pred, _ = _simulate_mechanics_batch(
                p_dict, {**rec.config, "duration": dur_fit, "step": 0.02, "sample_every": 2}
            )
            obs_m = np.column_stack([rec.channels[f"c{i}"] for i in main])
            dt_rec = float(np.median(np.diff(rec.times))) if len(rec.times) > 1 else MECH_INTERNAL_STEP
            stride = max(1, round(0.04 / dt_rec))
            obs_sub = obs_m[::stride]
            n_cmp = min(len(main_pred), len(obs_sub))
            if n_cmp > 0:
                parts.append(((obs_sub[:n_cmp] - main_pred[:n_cmp, 0, :]) / 0.02).ravel())
        return np.concatenate(parts)

    res = least_squares(resid_mech_partial, rng.normal(0.0, 0.3, d_opt), bounds=(-3.5, 3.5), max_nfev=8, xtol=1e-3, ftol=1e-3)
    j_data = res.jac[d_opt:]
    fisher = j_data.T @ j_data if len(j_data) else np.zeros((d_opt, d_opt))
    z_draws = _sample_laplace_probit(rng, res.x, fisher, k_max)
    members = []
    for z_d in z_draws:
        payload = make_partial_payload(z_d, rng)
        RestrictedPredictor.from_payload(payload)
        members.append({"predictor": payload, "weight": 1.0 / k_max})
    return {"members": members}


# =============================================================================
# PUBLIC API
# =============================================================================

def _is_thermal_ladder(level_spec: Any | None) -> bool:
    if level_spec is None:
        return False
    mod_name = level_spec.get("gym_module") if isinstance(level_spec, Mapping) else getattr(level_spec, "gym_module", None)
    return mod_name == "organon.gyms.thermal_ladder"


def _load_thermal_ladder_module(level_spec: Any) -> Any:
    if hasattr(level_spec, "load_module"):
        return level_spec.load_module()
    from organon.gyms.thermal_ladder import make_thermal_ladder_module

    return make_thermal_ladder_module(str(level_spec["level_id"]))


def fit_posterior_predictor(
    gym_name: str,
    catalog_spec: Mapping[str, Any],
    purchased_records: Sequence[ObservedRecord],
    *,
    rng: np.random.Generator | int,
    level_spec: LevelSpec | None = None,
    max_members: int = 8,
    rule_card_only: bool = False,
) -> dict[str, Any]:
    """Fit a truth-free posterior predictive ensemble under exact likelihood and generative prior.

    Receives ZERO world object and ZERO probe targets. Unobserved sectors and
    zero-Fisher directions revert strictly to the true generative prior (or strict
    rule-card-only prior when ``rule_card_only=True``).
    """
    del catalog_spec  # Available for schema/bounds verification; priors are exact per gym.
    canonical_gym = _normalize_gym_name(gym_name)
    gen = _as_rng(rng)
    records = list(purchased_records)

    if canonical_gym == "thermal":
        if _is_thermal_ladder(level_spec):
            from .thermal_ladder_solver import fit_thermal_ladder_posterior

            return fit_thermal_ladder_posterior(
                _load_thermal_ladder_module(level_spec),
                records,
                rng=gen,
                max_members=max_members,
            )
        return _fit_thermal_posterior(records, gen, level_spec, max_members, rule_card_only=rule_card_only)
    if canonical_gym == "kinetics":
        return _fit_kinetics_posterior(records, gen, level_spec, max_members)
    if canonical_gym == "gene_regulation":
        return _fit_gene_posterior(records, gen, level_spec, max_members)
    if canonical_gym == "mechanics":
        return _fit_mechanics_posterior(records, gen, level_spec, max_members)
    raise ValueError(f"unsupported gym: {gym_name!r}")


def _score_predictor_on_gym(
    gym_id: str,
    world: Any,
    probes: Any,
    predictor: dict[str, Any],
    *,
    level_spec: Any | None = None,
) -> tuple[float, float, dict[str, Any]]:
    canonical = _normalize_gym_name(gym_id)
    if canonical == "mechanics":
        ref = MECHANICS.reference(probes)
        ens = EnsemblePredictor.from_payload(predictor)
        metrics = MECHANICS.predict_score(ens, probes, ref)
    else:
        if canonical == "thermal" and _is_thermal_ladder(level_spec):
            module = _load_thermal_ladder_module(level_spec)
        else:
            module = {
                "thermal": thermal_mod,
                "kinetics": kinetics_mod,
                "gene_regulation": gene_mod,
            }[canonical]
        adapter = NumericalGym(canonical, module)
        ref = adapter.reference(probes)
        metrics = adapter.predict_score(json.dumps(predictor), probes, ref)
    return float(metrics["skill_primary"]), float(metrics["skill_raw"]), dict(metrics)


def posterior_attainment(
    gym_id: str,
    world: Any,
    probes: Any,
    purchased_records: Sequence[ObservedRecord],
    *,
    rng: np.random.Generator | int,
    level_spec: LevelSpec | None = None,
    max_members: int = 8,
    rule_card_only: bool = False,
) -> AttainmentResult:
    """Compute truth-free Bayes-optimal posterior attainment A(D) on a world's probe suite.

    Strictly separates inference (fit_posterior_predictor receives NO world and NO probes)
    from sealed scoring on (world, probes).
    """
    canonical = _normalize_gym_name(gym_id)
    if canonical == "mechanics":
        catalog_spec: dict[str, Any] = {}
    elif canonical == "thermal" and _is_thermal_ladder(level_spec):
        catalog_spec = _load_thermal_ladder_module(level_spec).catalog()
    else:
        catalog_spec = {
            "thermal": thermal_mod,
            "kinetics": kinetics_mod,
            "gene_regulation": gene_mod,
        }[canonical].catalog()
    predictor = fit_posterior_predictor(
        canonical,
        catalog_spec,
        purchased_records,
        rng=rng,
        level_spec=level_spec,
        max_members=max_members,
        rule_card_only=rule_card_only,
    )
    skill_primary, skill_raw, metrics = _score_predictor_on_gym(
        canonical, world, probes, predictor, level_spec=level_spec
    )
    n_members = len(predictor.get("members", [predictor]))
    return AttainmentResult(
        gym=canonical,
        skill_primary=skill_primary,
        skill_raw=skill_raw,
        predictor=predictor,
        n_records=len(purchased_records),
        n_members=n_members,
        metrics=metrics,
    )
