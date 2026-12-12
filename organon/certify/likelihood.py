"""Exact AR(1) and correlated-noise likelihood engine for all ORGANON gyms."""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
import math
from typing import TYPE_CHECKING, Any

import numpy as np

from organon.gyms import gene_regulation_v2 as gene_mod
from organon.gyms import kinetics_v3 as kinetics_mod
from organon.gyms import thermal as thermal_base
from organon.gyms import thermal_v2 as thermal_mod
from organon.labos.checkpoint import RestrictedPredictor
from organon.sim.engine import INTERNAL_STEP as MECH_INTERNAL_STEP
from organon.sim.engine import _resonator_kernel

if TYPE_CHECKING:
    from organon.levels.spec import LevelSpec


def _spec_attr(level_spec: Any | None, name: str, default: Any = None) -> Any:
    if level_spec is None:
        return default
    if isinstance(level_spec, Mapping):
        return level_spec.get(name, default)
    return getattr(level_spec, name, default)


def _world_param(level_spec: Any | None, key: str, default: Any) -> Any:
    params = _spec_attr(level_spec, "world_params", None)
    if isinstance(params, Mapping):
        if key in params:
            return params[key]
        low = key.lower()
        up = key.upper()
        if low in params:
            return params[low]
        if up in params:
            return params[up]
        for k, v in params.items():
            if str(k).lower() == low:
                return v
    return default


@dataclass(frozen=True)
class ObservedRecord:
    """Normalized experimental observation record for exact likelihood evaluation."""

    config: Mapping[str, Any]
    times: np.ndarray
    channels: Mapping[str, np.ndarray]
    instrument: Mapping[str, Any] | Sequence[Mapping[str, Any]] | None = None
    instrument_readouts: Sequence[Mapping[str, Any]] | Mapping[str, Mapping[str, Any]] | None = None
    metadata: Mapping[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        object.__setattr__(self, "times", np.asarray(self.times, dtype=float))
        normalized = {str(k): np.asarray(v, dtype=float) for k, v in self.channels.items()}
        object.__setattr__(self, "channels", normalized)

    @classmethod
    def from_readout(
        cls,
        config: Mapping[str, Any],
        readout: Mapping[str, Any],
        *,
        instrument: Mapping[str, Any] | Sequence[Mapping[str, Any]] | None = None,
        instrument_readouts: Sequence[Mapping[str, Any]] | Mapping[str, Mapping[str, Any]] | None = None,
        metadata: Mapping[str, Any] | None = None,
    ) -> "ObservedRecord":
        if "rows" in readout and "columns" in readout:
            cols = list(readout["columns"])
            arr = np.asarray(readout["rows"], dtype=float)
            t_idx = cols.index("time")
            times = arr[:, t_idx]
            channels = {c: arr[:, i] for i, c in enumerate(cols) if c != "time"}
        elif "time" in readout and "channels" in readout:
            times = np.asarray(readout["time"], dtype=float)
            channels = {str(k): np.asarray(v, dtype=float) for k, v in readout["channels"].items()}
        else:
            raise ValueError("readout must contain (columns, rows) or (time, channels)")
        return cls(
            config=dict(config),
            times=times,
            channels=channels,
            instrument=instrument,
            instrument_readouts=instrument_readouts,
            metadata=dict(metadata or {}),
        )


def trace_log_likelihood_white(residuals: np.ndarray, sigma: float) -> float:
    """Exact i.i.d. Gaussian white-noise log-likelihood."""
    r = np.asarray(residuals, dtype=float).ravel()
    n = r.size
    if n == 0:
        return 0.0
    if sigma <= 0.0 or not math.isfinite(sigma):
        raise ValueError(f"sigma must be positive and finite, got {sigma}")
    var = sigma * sigma
    return float(-0.5 * (n * math.log(2.0 * math.pi * var) + float(np.dot(r, r)) / var))


def trace_log_likelihood_ar1(
    residuals: np.ndarray,
    sigma_w: float,
    sigma_d: float,
    rho: float,
) -> float:
    """Exact O(T) Kalman-filter log-likelihood for Sigma = sigma_w^2 I_T + sigma_d^2 K_rho.

    Where K_rho[s, t] = rho^|s - t|. Matches dense np.linalg.cholesky to < 1e-10 relative error.
    """
    r = np.asarray(residuals, dtype=float).ravel()
    T = r.size
    if T == 0:
        return 0.0
    if sigma_w < 0.0 or sigma_d < 0.0 or not (-1.0 < rho < 1.0):
        raise ValueError(f"invalid AR(1) parameters: sigma_w={sigma_w}, sigma_d={sigma_d}, rho={rho}")
    sw2 = float(sigma_w) * float(sigma_w)
    sd2 = float(sigma_d) * float(sigma_d)
    if sd2 <= 0.0:
        if sw2 <= 0.0:
            raise ValueError("at least one of sigma_w or sigma_d must be positive")
        return float(-0.5 * (T * math.log(2.0 * math.pi * sw2) + float(np.dot(r, r)) / sw2))
    if sw2 <= 0.0:
        one_minus_rho2 = max(1.0 - rho * rho, 1e-15)
        innov_var = sd2 * one_minus_rho2
        ll = -0.5 * (math.log(2.0 * math.pi * sd2) + (float(r[0]) * float(r[0])) / sd2)
        if T > 1:
            diff = r[1:] - rho * r[:-1]
            ll -= 0.5 * ((T - 1) * math.log(2.0 * math.pi * innov_var) + float(np.dot(diff, diff)) / innov_var)
        return float(ll)

    q = sd2 * (1.0 - rho * rho)
    m = 0.0
    P = sd2
    ll = -0.5 * T * math.log(2.0 * math.pi)
    for t in range(T):
        S = P + sw2
        v = float(r[t]) - m
        ll -= 0.5 * (math.log(S) + (v * v) / S)
        K = P / S
        m = rho * (m + K * v)
        P = rho * rho * ((1.0 - K) * P) + q
    return float(ll)


def _ar1_kalman_two_solves(
    r: np.ndarray,
    m_vec: np.ndarray,
    sigma_w: float,
    sigma_d: float,
    rho: float,
) -> tuple[float, float, float, float]:
    """Compute (log|Sigma|, r^T Sigma^-1 r, m^T Sigma^-1 m, r^T Sigma^-1 m) in O(T)."""
    T = r.size
    sw2 = float(sigma_w) * float(sigma_w)
    sd2 = float(sigma_d) * float(sigma_d)
    if sd2 <= 0.0:
        logdet = T * math.log(sw2)
        inv_sw2 = 1.0 / sw2
        return (
            logdet,
            float(np.dot(r, r)) * inv_sw2,
            float(np.dot(m_vec, m_vec)) * inv_sw2,
            float(np.dot(r, m_vec)) * inv_sw2,
        )
    if sw2 <= 0.0:
        one_minus_rho2 = max(1.0 - rho * rho, 1e-15)
        innov_var = sd2 * one_minus_rho2
        logdet = math.log(sd2) + max(0, T - 1) * math.log(innov_var)
        r_inv_r = float(r[0] * r[0]) / sd2
        m_inv_m = float(m_vec[0] * m_vec[0]) / sd2
        r_inv_m = float(r[0] * m_vec[0]) / sd2
        if T > 1:
            dr = r[1:] - rho * r[:-1]
            dm = m_vec[1:] - rho * m_vec[:-1]
            r_inv_r += float(np.dot(dr, dr)) / innov_var
            m_inv_m += float(np.dot(dm, dm)) / innov_var
            r_inv_m += float(np.dot(dr, dm)) / innov_var
        return logdet, r_inv_r, m_inv_m, r_inv_m

    q = sd2 * (1.0 - rho * rho)
    mr = 0.0
    mm = 0.0
    P = sd2
    logdet = 0.0
    r_inv_r = 0.0
    m_inv_m = 0.0
    r_inv_m = 0.0
    for t in range(T):
        S = P + sw2
        inv_S = 1.0 / S
        vr = float(r[t]) - mr
        vm = float(m_vec[t]) - mm
        logdet += math.log(S)
        r_inv_r += vr * vr * inv_S
        m_inv_m += vm * vm * inv_S
        r_inv_m += vr * vm * inv_S
        K = P * inv_S
        mr = rho * (mr + K * vr)
        mm = rho * (mm + K * vm)
        P = rho * rho * ((1.0 - K) * P) + q
    return logdet, r_inv_r, m_inv_m, r_inv_m


def ar1_kalman_gram_and_quad(
    columns: np.ndarray,
    residuals: np.ndarray | None,
    sigma_w: float,
    sigma_d: float,
    rho: float,
) -> tuple[np.ndarray, float]:
    """Compute M x M matrix U^T Sigma^-1 U and optionally r^T Sigma^-1 r in O(T * M)."""
    U = np.asarray(columns, dtype=float)
    if U.ndim == 1:
        U = U[:, None]
    T, M = U.shape
    sw2 = float(sigma_w) * float(sigma_w)
    sd2 = float(sigma_d) * float(sigma_d)
    if T == 0:
        return np.zeros((M, M), dtype=float), 0.0
    if sd2 <= 0.0:
        inv_sw2 = 1.0 / sw2
        gram = (U.T @ U) * inv_sw2
        quad = 0.0 if residuals is None else float(np.dot(residuals, residuals)) * inv_sw2
        return gram, quad

    q = sd2 * (1.0 - rho * rho)
    mu = np.zeros(M, dtype=float)
    mr = 0.0
    P = sd2
    gram = np.zeros((M, M), dtype=float)
    quad = 0.0
    for t in range(T):
        S = P + sw2
        inv_S = 1.0 / S
        vu = U[t] - mu
        gram += np.outer(vu, vu) * inv_S
        K = P * inv_S
        mu = rho * (mu + K * vu)
        if residuals is not None:
            vr = float(residuals[t]) - mr
            quad += vr * vr * inv_S
            mr = rho * (mr + K * vr)
        P = rho * rho * ((1.0 - K) * P) + q
    return gram, quad


def trace_log_likelihood_ar1_woodbury(
    residuals: np.ndarray,
    mean_vec: np.ndarray,
    sigma_w: float,
    sigma_d: float,
    rho: float,
    sigma_g: float,
) -> float:
    """Exact O(T) log-likelihood for Sigma_eff = Sigma_AR1 + sigma_g^2 * m m^T via Woodbury."""
    r = np.asarray(residuals, dtype=float).ravel()
    m = np.asarray(mean_vec, dtype=float).ravel()
    T = r.size
    if T == 0:
        return 0.0
    if m.size != T:
        raise ValueError("residuals and mean_vec must have equal length")
    if sigma_g <= 0.0:
        return trace_log_likelihood_ar1(r, sigma_w, sigma_d, rho)
    sg2 = float(sigma_g) * float(sigma_g)
    logdet, r_inv_r, m_inv_m, r_inv_m = _ar1_kalman_two_solves(r, m, sigma_w, sigma_d, rho)
    denom = 1.0 + sg2 * m_inv_m
    logdet_eff = logdet + math.log(denom)
    quad_eff = r_inv_r - (sg2 * r_inv_m * r_inv_m) / denom
    return float(-0.5 * (T * math.log(2.0 * math.pi) + logdet_eff + quad_eff))


def ar1_kalman_whiten(
    residuals: np.ndarray,
    sigma_w: float,
    sigma_d: float,
    rho: float,
) -> np.ndarray:
    """Return exact Cholesky-whitened vector D^{-1/2} L^{-1} r such that ||w||_2^2 = r^T Sigma^-1 r."""
    r = np.asarray(residuals, dtype=float).ravel()
    T = r.size
    if T == 0:
        return np.empty(0, dtype=float)
    sw2 = float(sigma_w) * float(sigma_w)
    sd2 = float(sigma_d) * float(sigma_d)
    if sd2 <= 0.0:
        return r / float(sigma_w)
    if sw2 <= 0.0:
        innov_sd = float(sigma_d) * math.sqrt(max(1.0 - rho * rho, 1e-15))
        out = np.empty(T, dtype=float)
        out[0] = r[0] / float(sigma_d)
        if T > 1:
            out[1:] = (r[1:] - rho * r[:-1]) / innov_sd
        return out
    q = sd2 * (1.0 - rho * rho)
    m = 0.0
    P = sd2
    out = np.empty(T, dtype=float)
    for t in range(T):
        S = P + sw2
        v = float(r[t]) - m
        out[t] = v / math.sqrt(S)
        K = P / S
        m = rho * (m + K * v)
        P = rho * rho * ((1.0 - K) * P) + q
    return out


def ar1_2obs_whiten(
    resid_obs: np.ndarray,
    resid_ref: np.ndarray,
    sigma_obs: float,
    sigma_ref: float,
    sigma_d: float,
    rho: float,
) -> np.ndarray:
    """Return exact Cholesky-whitened vector of length 2T for 2-obs shared AR(1) drift."""
    ro = np.asarray(resid_obs, dtype=float).ravel()
    rr = np.asarray(resid_ref, dtype=float).ravel()
    T = ro.size
    if T == 0:
        return np.empty(0, dtype=float)
    r1 = float(sigma_obs) * float(sigma_obs)
    r2 = float(sigma_ref) * float(sigma_ref)
    sd2 = float(sigma_d) * float(sigma_d)
    if sd2 <= 0.0:
        return np.concatenate((ro / float(sigma_obs), rr / float(sigma_ref)))
    q = sd2 * (1.0 - rho * rho)
    m = 0.0
    P = sd2
    out = np.empty(2 * T, dtype=float)
    for t in range(T):
        S1 = P + r1
        v1 = float(ro[t]) - m
        out[2 * t] = v1 / math.sqrt(S1)
        K1 = P / S1
        m = m + K1 * v1
        P = (1.0 - K1) * P

        S2 = P + r2
        v2 = float(rr[t]) - m
        out[2 * t + 1] = v2 / math.sqrt(S2)
        K2 = P / S2
        m = m + K2 * v2
        P = (1.0 - K2) * P

        m = rho * m
        P = rho * rho * P + q
    return out


def ar1_2obs_gram(
    columns_obs: np.ndarray,
    sigma_obs: float,
    sigma_ref: float,
    sigma_d: float,
    rho: float,
) -> np.ndarray:
    """Compute M x M Fisher Gram matrix [J_obs, 0]^T Sigma_2obs^-1 [J_obs, 0] in O(T * M)."""
    U = np.asarray(columns_obs, dtype=float)
    if U.ndim == 1:
        U = U[:, None]
    T, M = U.shape
    if T == 0:
        return np.zeros((M, M), dtype=float)
    r1 = float(sigma_obs) * float(sigma_obs)
    r2 = float(sigma_ref) * float(sigma_ref)
    sd2 = float(sigma_d) * float(sigma_d)
    if sd2 <= 0.0:
        return (U.T @ U) / r1
    q = sd2 * (1.0 - rho * rho)
    m = np.zeros(M, dtype=float)
    P = sd2
    gram = np.zeros((M, M), dtype=float)
    for t in range(T):
        S1 = P + r1
        v1 = U[t] - m
        gram += np.outer(v1, v1) / S1
        K1 = P / S1
        m = m + K1 * v1
        P = (1.0 - K1) * P

        S2 = P + r2
        v2 = -m
        gram += np.outer(v2, v2) / S2
        K2 = P / S2
        m = m + K2 * v2
        P = (1.0 - K2) * P

        m = rho * m
        P = rho * rho * P + q
    return gram


def trace_log_likelihood_2obs_ar1(
    resid_obs: np.ndarray,
    resid_ref: np.ndarray,
    sigma_obs: float,
    sigma_ref: float,
    sigma_d: float,
    rho: float,
) -> float:
    """Exact O(T) 2-observation Kalman likelihood for (obs, ref) sharing stationary AR(1) drift."""
    ro = np.asarray(resid_obs, dtype=float).ravel()
    rr = np.asarray(resid_ref, dtype=float).ravel()
    T = ro.size
    if rr.size != T:
        raise ValueError("resid_obs and resid_ref must have equal length")
    if T == 0:
        return 0.0
    r1 = float(sigma_obs) * float(sigma_obs)
    r2 = float(sigma_ref) * float(sigma_ref)
    sd2 = float(sigma_d) * float(sigma_d)
    if r1 <= 0.0 or r2 <= 0.0:
        raise ValueError("observation noise SDs must be positive")
    if sd2 <= 0.0:
        return trace_log_likelihood_white(ro, sigma_obs) + trace_log_likelihood_white(rr, sigma_ref)

    q = sd2 * (1.0 - rho * rho)
    m = 0.0
    P = sd2
    ll = -T * math.log(2.0 * math.pi)
    for t in range(T):
        # Observation 1 (channel obs)
        S1 = P + r1
        v1 = float(ro[t]) - m
        ll -= 0.5 * (math.log(S1) + (v1 * v1) / S1)
        K1 = P / S1
        m = m + K1 * v1
        P = (1.0 - K1) * P
        # Observation 2 (optical drift reference)
        S2 = P + r2
        v2 = float(rr[t]) - m
        ll -= 0.5 * (math.log(S2) + (v2 * v2) / S2)
        K2 = P / S2
        m = m + K2 * v2
        P = (1.0 - K2) * P
        # State time transition
        m = rho * m
        P = rho * rho * P + q
    return float(ll)


class ExactLikelihoodModel(ABC):
    """Abstract exact-likelihood interface shared across all ORGANON gyms."""

    gym_name: str

    def __init__(self, level_spec: Any | None = None) -> None:
        self.level_spec = level_spec

    @abstractmethod
    def record_log_likelihood(self, params: Any, record: ObservedRecord) -> float:
        """Return exact Gaussian log-likelihood log p(record | params)."""

    def log_likelihood(self, params: Any, records: Sequence[ObservedRecord]) -> float:
        """Sum exact log-likelihood across independent observed records."""
        total = 0.0
        for rec in records:
            total += self.record_log_likelihood(params, rec)
        return float(total)


class ThermalExactLikelihood(ExactLikelihoodModel):
    """Exact AR(1) & per-cell thermopile likelihood for Thermal v2."""

    gym_name = "thermal"

    def __init__(self, level_spec: Any | None = None) -> None:
        super().__init__(level_spec)
        self.bias_grid = tuple(_world_param(level_spec, "bias_grid", thermal_mod.BIAS_GRID))
        self.drift_rho = float(_world_param(level_spec, "drift_rho", thermal_mod.DRIFT_RHO))
        self.thermal_noise = float(_world_param(level_spec, "thermal_noise", thermal_mod.THERMAL_NOISE))
        self.thermal_drift = float(_world_param(level_spec, "thermal_drift", thermal_mod.THERMAL_DRIFT))
        self.thermopile_noise = float(_world_param(level_spec, "thermopile_noise", thermal_mod.THERMOPILE_NOISE))
        self.thermopile_drift = float(_world_param(level_spec, "thermopile_drift", thermal_mod.THERMOPILE_DRIFT))
        self.coarse_noise = float(_world_param(level_spec, "coarse_noise", thermal_mod.COARSE_NOISE))
        self.locator_noise = float(_world_param(level_spec, "locator_noise", thermal_mod.LOCATOR_NOISE))

    @staticmethod
    def _as_member(params: Any) -> dict[str, Any]:
        if isinstance(params, Mapping):
            if "members" in params:
                member = dict(params["members"][0])
                member.setdefault("edges", [])
                member.setdefault("gain", 1.0)
                return member
            if "nodes" in params and "transitions" in params:
                member = dict(params)
                member.setdefault("edges", [])
                member.setdefault("gain", 1.0)
                return member
            if "transition_centers" in params:
                member = thermal_mod.validate_predictor(thermal_mod.default_predictor())["members"][0]
                member["gain"] = float(params.get("differential_calibration", 1.0))
                member["transitions"] = [
                    {
                        "class": str(cls_name),
                        "center_k": float(center),
                        "strength": float(strength),
                        "width_k": float(params.get("width_k", thermal_base.WIDTH_K)),
                    }
                    for cls_name, center, strength in zip(
                        params["transition_classes"],
                        params["transition_centers"],
                        params["transition_strengths"],
                        strict=True,
                    )
                ]
                return member
        if hasattr(params, "transition_centers"):
            return thermal_mod.validate_predictor(thermal_mod.oracle_predictor(params))["members"][0]
        raise TypeError("unsupported params type for ThermalExactLikelihood")

    def predict_channels(
        self,
        params: Any,
        config: Mapping[str, Any],
        *,
        instrument: Mapping[str, Any] | None = None,
    ) -> dict[str, np.ndarray]:
        member = self._as_member(params)
        checked = thermal_mod.validate_experiment({k: v for k, v in config.items() if k != "episode_seed"})
        inst = thermal_mod.validate_instrument(instrument) if instrument is not None else None
        arr = thermal_mod._predict_member(member, checked, instrument=inst)
        return {name: arr[:, idx] for idx, name in enumerate(thermal_mod.SENSORS)}

    def record_log_likelihood(self, params: Any, record: ObservedRecord) -> float:
        checked = thermal_mod.validate_experiment({k: v for k, v in record.config.items() if k != "episode_seed"})
        protocol = checked["protocol"]
        inst = record.instrument
        if isinstance(inst, Sequence) and not isinstance(inst, (str, bytes)):
            inst = inst[0] if inst else None
        if inst is not None:
            inst = thermal_mod.validate_instrument(inst)
        pred = self.predict_channels(params, checked, instrument=inst)

        ll = 0.0
        if protocol in ("coarse", "locator"):
            if inst is not None:
                if "differential_k" in record.channels:
                    ll += trace_log_likelihood_white(
                        record.channels["differential_k"] - pred["differential_k"], self.thermopile_noise
                    )
                if "isolated_k" in record.channels:
                    ll += trace_log_likelihood_white(
                        record.channels["isolated_k"] - pred["isolated_k"], self.thermopile_noise
                    )
            else:
                witness_noise = self.coarse_noise if protocol == "coarse" else self.locator_noise
                if "expansion" in record.channels:
                    ll += trace_log_likelihood_white(
                        record.channels["expansion"] - pred["expansion"], witness_noise
                    )
                if "isolated_k" in record.channels:
                    ll += trace_log_likelihood_white(
                        record.channels["isolated_k"] - pred["isolated_k"], self.thermal_noise
                    )
            return float(ll)

        n_steps = len(checked["power_w"])
        if inst is not None:
            n_cells = len(self.bias_grid) if protocol == "sweep" else 1
            for ch in ("differential_k", "isolated_k"):
                if ch not in record.channels:
                    continue
                resid = record.channels[ch] - pred[ch]
                if resid.size != n_cells * n_steps:
                    raise ValueError(f"expected {n_cells * n_steps} samples for {ch}, got {resid.size}")
                segments = resid.reshape(n_cells, n_steps)
                for seg in segments:
                    ll += trace_log_likelihood_ar1(seg, self.thermopile_noise, self.thermopile_drift, self.drift_rho)
        else:
            cell_scale = math.sqrt(len(self.bias_grid)) if protocol == "sweep" else 1.0
            if "differential_k" in record.channels:
                ll += trace_log_likelihood_ar1(
                    record.channels["differential_k"] - pred["differential_k"],
                    self.thermal_noise * cell_scale,
                    self.thermal_drift * cell_scale,
                    self.drift_rho,
                )
            if "isolated_k" in record.channels:
                ll += trace_log_likelihood_ar1(
                    record.channels["isolated_k"] - pred["isolated_k"],
                    self.thermal_noise,
                    self.thermal_drift,
                    self.drift_rho,
                )
        return float(ll)


class KineticsExactLikelihood(ExactLikelihoodModel):
    """Exact OU AR(1) + rank-1 Woodbury gain marginalization likelihood for Kinetics v3."""

    gym_name = "kinetics"

    def __init__(self, level_spec: Any | None = None) -> None:
        super().__init__(level_spec)
        self.noise = float(_world_param(level_spec, "noise", kinetics_mod.NOISE))
        self.drift_sd = float(_world_param(level_spec, "drift_sd", kinetics_mod.DRIFT_SD))
        self.drift_time = float(_world_param(level_spec, "drift_time", kinetics_mod.DRIFT_TIME))
        self.gain_sd = float(_world_param(level_spec, "gain_sd", kinetics_mod.GAIN_SD))
        self.assay_noise = float(_world_param(level_spec, "assay_noise", kinetics_mod.ASSAY_NOISE))

    @staticmethod
    def _as_point(params: Any) -> dict[str, Any]:
        if isinstance(params, Mapping):
            if "members" in params:
                return dict(params["members"][0]["predictor"])
            if "latent_species" in params and "reactions" in params:
                return dict(params)
            if "topology" in params and "rates" in params:
                topo = params["topology"]
                if isinstance(topo, Mapping):
                    topo = kinetics_mod.Topology(**topo)
                return kinetics_mod.reaction_predictor(topo, tuple(params["rates"]))
        if hasattr(params, "topology") and hasattr(params, "rates"):
            return kinetics_mod.oracle_predictor(params)
        raise TypeError("unsupported params type for KineticsExactLikelihood")

    def predict_channels(
        self,
        params: Any,
        config: Mapping[str, Any],
        channels: tuple[str, ...] | None = None,
    ) -> dict[str, np.ndarray]:
        point = self._as_point(params)
        checked = kinetics_mod.validate_experiment({k: v for k, v in config.items() if k != "episode_seed"})
        ch_tuple = tuple(channels) if channels is not None else tuple(checked["channels"])
        _, values = kinetics_mod._point_readout(point, checked, ch_tuple)
        return {name: values[:, idx] for idx, name in enumerate(ch_tuple)}

    def record_log_likelihood(self, params: Any, record: ObservedRecord) -> float:
        checked = kinetics_mod.validate_experiment({k: v for k, v in record.config.items() if k != "episode_seed"})
        ch_tuple = tuple(k for k in kinetics_mod.MEASUREMENT_CHANNELS if k in record.channels)
        if not ch_tuple:
            return 0.0
        pred = self.predict_channels(params, checked, ch_tuple)
        rho = math.exp(-checked["sample_every"] / self.drift_time)
        ll = 0.0
        for name in ch_tuple:
            y = record.channels[name]
            m = pred[name]
            if not np.all(np.isfinite(m)):
                return -1e12
            if name == kinetics_mod.ASSAY_CHANNEL:
                ll += trace_log_likelihood_white(y - m, self.assay_noise)
            else:
                ll += trace_log_likelihood_ar1_woodbury(
                    y - m, m, self.noise, self.drift_sd, rho, self.gain_sd
                )
        return float(ll)


class GeneExactLikelihood(ExactLikelihoodModel):
    """Exact 1D AR(1) and 2-observation Kalman likelihood for Gene Regulation v2."""

    gym_name = "gene_regulation"

    def __init__(self, level_spec: Any | None = None) -> None:
        super().__init__(level_spec)
        self.noise_scale = float(_world_param(level_spec, "noise_scale", gene_mod.NOISE_SCALE))
        self.drift_scale = float(_world_param(level_spec, "drift_scale", gene_mod.DRIFT_SCALE))
        self.drift_decay = float(_world_param(level_spec, "drift_decay", gene_mod.DRIFT_DECAY))
        self.proxy_noise_scale = float(_world_param(level_spec, "proxy_noise_scale", gene_mod.PROXY_NOISE_SCALE))

    @staticmethod
    def _as_member(params: Any) -> dict[str, Any]:
        if isinstance(params, Mapping):
            if "members" in params:
                return dict(params["members"][0])
            if "nodes" in params:
                return {"nodes": list(params["nodes"]), "edges": list(params.get("edges", []))}
        if hasattr(params, "node_coefficients") and hasattr(params, "link_coefficients"):
            return gene_mod.oracle_predictor(params)["members"][0]
        raise TypeError("unsupported params type for GeneExactLikelihood")

    def predict_channels(
        self,
        params: Any,
        config: Mapping[str, Any],
        *,
        include_proxies: bool = False,
    ) -> dict[str, np.ndarray]:
        member = self._as_member(params)
        checked = gene_mod.validate_experiment({k: v for k, v in config.items() if k != "episode_seed"})
        stride = round(checked["sample_every"] / gene_mod.INTERNAL_STEP)
        names, trace = gene_mod._integrate(member, [checked])
        readings = gene_mod._readings(names, trace)[0, ::stride]
        out = {
            "a": readings[:, 0],
            "b": readings[:, 1],
            "reporter": readings[:, 2],
        }
        if include_proxies:
            latent_names = [n["id"] for n in member["nodes"] if n["id"] not in gene_mod.shared.OBSERVED]
            for idx, proxy_col in enumerate(gene_mod.PROXIES):
                if idx < len(latent_names):
                    col_idx = names.index(latent_names[idx])
                    out[proxy_col] = trace[0, ::stride, col_idx]
                else:
                    out[proxy_col] = np.zeros(len(readings), dtype=float)
        return out

    def record_log_likelihood(self, params: Any, record: ObservedRecord) -> float:
        checked = gene_mod.validate_experiment({k: v for k, v in record.config.items() if k != "episode_seed"})
        has_proxy = (
            record.instrument is not None
            or any(c in record.channels for c in (*gene_mod.PROXIES, *gene_mod.DRIFT_REFERENCES))
        )
        pred = self.predict_channels(params, checked, include_proxies=has_proxy)
        rho = math.exp(-self.drift_decay * checked["sample_every"])
        ll = 0.0
        for obs_name, ref_name in zip(gene_mod.shared.OBSERVED, gene_mod.DRIFT_REFERENCES, strict=True):
            if obs_name not in record.channels:
                continue
            r_obs = record.channels[obs_name] - pred[obs_name]
            if has_proxy and ref_name in record.channels:
                r_ref = record.channels[ref_name]
                ll += trace_log_likelihood_2obs_ar1(
                    r_obs, r_ref, self.noise_scale, self.proxy_noise_scale, self.drift_scale, rho
                )
            else:
                ll += trace_log_likelihood_ar1(r_obs, self.noise_scale, self.drift_scale, rho)
        if "reporter" in record.channels:
            ll += trace_log_likelihood_ar1(
                record.channels["reporter"] - pred["reporter"], self.noise_scale, self.drift_scale, rho
            )
        if has_proxy:
            for proxy_name in gene_mod.PROXIES:
                if proxy_name in record.channels:
                    ll += trace_log_likelihood_white(
                        record.channels[proxy_name] - pred[proxy_name], self.proxy_noise_scale
                    )
        return float(ll)


def _mechanics_params_dict(params: Any) -> dict[str, Any]:
    """Normalize either a SimulationUniverse, a world-parameter mapping, or a RestrictedPredictor payload."""
    if hasattr(params, "_stiffness") and hasattr(params, "_latent_omega"):
        params._ensure_calibrated()
        return {
            "kind": "world",
            "size": int(params._size),
            "stiffness": np.asarray(params._stiffness, dtype=float),
            "drag": np.asarray(params._drag, dtype=float),
            "nonlinearity": int(params._nonlinearity),
            "nonlinear_strength": np.full(int(params._size), float(params._nonlinear_strength), dtype=float),
            "actuator_mix": np.asarray(params._actuator_mix, dtype=float),
            "nuisance_index": int(params._nuisance_index),
            "main_indices": tuple(int(i) for i in params._main_indices),
            "sensor_mix": np.asarray(params._sensor_mix, dtype=float),
            "sensor_bias": np.asarray(params._sensor_bias, dtype=float),
            "sensor_noise": float(params._sensor_noise),
            "nuisance_ar": float(params._nuisance_ar),
            "nuisance_innovation": float(params._nuisance_innovation),
            "latent_size": int(params._latent_size),
            "latent_coupling": np.diag(np.asarray(params._latent_omega, dtype=float) ** 2),
            "latent_damping": np.diag(
                2.0 * np.asarray(params._latent_damping, dtype=float) * np.asarray(params._latent_omega, dtype=float)
            ),
            "latent_initial": np.asarray(params._latent_initial, dtype=float),
            "latent_drive": np.asarray(params._latent_omega, dtype=float)[:, None] ** 2
            * np.asarray(params._latent_drive, dtype=float),
            "latent_actuator": (
                np.asarray(params._latent_omega, dtype=float) ** 2
                * np.asarray(params._latent_actuator_mix, dtype=float)
            ),
            "latent_port_mix": np.asarray(params._latent_port_mix, dtype=float),
            "latent_feedback": np.asarray(params._latent_feedback, dtype=float),
            "latent_reference": float(params._latent_reference),
        }

    if not isinstance(params, Mapping):
        raise TypeError("MechanicsExactLikelihood expects SimulationUniverse, parameter dict, or RestrictedPredictor dict")

    if "template" in params:
        rp = RestrictedPredictor.from_payload(params)
        dim = rp.state_dimension
        nuisance_idx = int(params.get("_nuisance_index", 4))
        main_indices = tuple(i for i in range(5) if i != nuisance_idx)
        obs = np.asarray(rp.observation_map, dtype=float)
        bias = np.asarray(rp.observation_bias, dtype=float)
        nl_map = {"cubic": 0, "signed_quadratic": 1, "tanh_residual": 2}
        band = rp.latent
        if band is None:
            l_size = 0
            l_coupling = np.zeros((0, 0))
            l_damping = np.zeros((0, 0))
            l_init = np.zeros(0)
            l_drive = np.zeros((0, dim))
            l_act = np.zeros((4, 0))
            l_fb = np.zeros((dim, 0))
            l_ref = 1.0
            l_port = np.zeros((4, 0))
        else:
            l_size = band.mode_count
            l_coupling = np.asarray(band.coupling_matrix, dtype=float)
            l_damping = np.asarray(band.damping_matrix, dtype=float)
            l_init = np.asarray(band.initial_amplitude, dtype=float)
            l_drive = np.asarray(band.drive_map, dtype=float)
            l_act = np.asarray(band.actuator_map, dtype=float)
            l_fb = np.asarray(band.feedback_map, dtype=float)
            l_ref = 2.0 * math.pi * band.reference_frequency
            l_port = np.zeros((4, l_size))
        return {
            "kind": "predictor",
            "size": dim,
            "stiffness": np.asarray(rp.coupling_matrix, dtype=float),
            "damping_matrix": np.asarray(rp.damping_matrix, dtype=float),
            "nonlinearity": nl_map[rp.nonlinearity],
            "nonlinear_strength": np.asarray(rp.nonlinear_strength, dtype=float),
            "actuator_mix": np.asarray(rp.actuator_map, dtype=float),
            "nuisance_index": nuisance_idx,
            "main_indices": main_indices,
            "observation_main": obs[list(main_indices)],
            "bias_main": bias[list(main_indices)],
            "sensor_noise": float(params.get("_sensor_noise", 0.014)),
            "nuisance_ar": float(params.get("_nuisance_ar", 0.86)),
            "nuisance_innovation": float(params.get("_nuisance_innovation", 0.10)),
            "latent_size": l_size,
            "latent_coupling": l_coupling,
            "latent_damping": l_damping,
            "latent_initial": l_init,
            "latent_drive": l_drive,
            "latent_actuator": l_act,
            "latent_port_mix": np.asarray(params.get("_latent_port_mix", l_port), dtype=float),
            "latent_feedback": l_fb,
            "latent_reference": l_ref,
        }

    # Explicit world parameter mapping
    size = int(params["_size"] if "_size" in params else params["size"])
    nuisance_idx = int(params["_nuisance_index"] if "_nuisance_index" in params else params["nuisance_index"])
    main_indices = tuple(
        int(i) for i in (params["_main_indices"] if "_main_indices" in params else [i for i in range(5) if i != nuisance_idx])
    )
    if "_stiffness" in params:
        stiffness = np.asarray(params["_stiffness"], dtype=float)
    else:
        rates = np.asarray(params["_rates"], dtype=float)
        omega = 2.0 * math.pi * rates
        edges = np.asarray(params.get("_edges", np.zeros((size, size))), dtype=float)
        lap = np.diag(edges.sum(axis=1)) - edges
        stiffness = np.diag(omega ** 2) + (2.0 * math.pi) ** 2 * lap
    if "_drag" in params:
        drag = np.asarray(params["_drag"], dtype=float)
    else:
        rates = np.asarray(params["_rates"], dtype=float)
        damping = np.asarray(params["_damping"], dtype=float)
        drag = 2.0 * damping * (2.0 * math.pi * rates)

    l_omega = np.asarray(params["_latent_omega"], dtype=float)
    l_damp = np.asarray(params["_latent_damping"], dtype=float)
    l_size = int(l_omega.size)
    l_drive_raw = np.asarray(params.get("_latent_drive", np.zeros((l_size, size))), dtype=float)
    l_act_raw = np.asarray(params["_latent_actuator_mix"], dtype=float)
    l_ref = float(params.get("_latent_reference", np.mean(l_omega) if l_size else 1.0))

    nl_raw = params.get("_nonlinearity", 0)
    if isinstance(nl_raw, str):
        nl_raw = {"cubic": 0, "signed_quadratic": 1, "tanh_residual": 2}[nl_raw]
    nl_str = np.asarray(params.get("_nonlinear_strength", 0.0), dtype=float)
    if nl_str.ndim == 0:
        nl_str = np.full(size, float(nl_str), dtype=float)

    return {
        "kind": "world",
        "size": size,
        "stiffness": stiffness,
        "drag": drag,
        "nonlinearity": int(nl_raw),
        "nonlinear_strength": nl_str,
        "actuator_mix": np.asarray(params["_actuator_mix"], dtype=float),
        "nuisance_index": nuisance_idx,
        "main_indices": main_indices,
        "sensor_mix": np.asarray(params["_sensor_mix"], dtype=float),
        "sensor_bias": np.asarray(params["_sensor_bias"], dtype=float),
        "sensor_noise": float(params["_sensor_noise"]),
        "nuisance_ar": float(params["_nuisance_ar"]),
        "nuisance_innovation": float(params["_nuisance_innovation"]),
        "latent_size": l_size,
        "latent_coupling": np.diag(l_omega ** 2),
        "latent_damping": np.diag(2.0 * l_damp * l_omega),
        "latent_initial": np.asarray(params["_latent_initial"], dtype=float),
        "latent_drive": (l_omega[:, None] ** 2 * l_drive_raw) if l_size else np.zeros((0, size)),
        "latent_actuator": (l_omega ** 2 * l_act_raw) if l_size else np.zeros((4, 0)),
        "latent_port_mix": np.asarray(params["_latent_port_mix"], dtype=float),
        "latent_feedback": np.asarray(params["_latent_feedback"], dtype=float),
        "latent_reference": l_ref,
    }


def _simulate_mechanics_batch(
    p: dict[str, Any],
    config: Mapping[str, Any],
    initial_perturbations: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Vectorized RK4 integration matching organon/sim/engine.py internal grid."""
    duration = float(config.get("duration", 4.0))
    step_cfg = float(config.get("step", 0.01))
    sample_every = int(config.get("sample_every", 5))
    drive_amp = float(config.get("drive_amplitude", 0.25))
    drive_rate = float(config.get("drive_rate", 0.8))
    actuator = int(config.get("actuator", 0))
    impulse = float(config.get("impulse", 0.0))

    size = p["size"]
    l_size = p["latent_size"]
    width = 2 * (size + l_size)
    op = np.zeros((width, width), dtype=float)
    op[:size, size : 2 * size] = np.eye(size)
    op[size : 2 * size, :size] = -p["stiffness"]
    if "drag" in p:
        op[size : 2 * size, size : 2 * size] = -np.diag(p["drag"])
    else:
        op[size : 2 * size, size : 2 * size] = -p["damping_matrix"]
    if l_size > 0:
        op[2 * size : 2 * size + l_size, 2 * size + l_size :] = np.eye(l_size)
        op[2 * size + l_size :, 2 * size : 2 * size + l_size] = -p["latent_coupling"]
        op[2 * size + l_size :, 2 * size + l_size :] = -p["latent_damping"]
        op[2 * size + l_size :, :size] = p["latent_drive"]

    forcing = np.zeros(width, dtype=float)
    forcing[size : 2 * size] = p["actuator_mix"][actuator]
    if l_size > 0:
        forcing[2 * size + l_size :] = p["latent_actuator"][actuator]

    pairs = tuple((i, j) for i in range(l_size) for j in range(i, l_size))
    p_first = np.asarray([item[0] for item in pairs], dtype=int)
    p_second = np.asarray([item[1] for item in pairs], dtype=int)
    inv_ref2 = 1.0 / (p["latent_reference"] ** 2) if l_size > 0 else 1.0

    step_count = int(math.ceil(duration / MECH_INTERNAL_STEP))
    sample_stride = max(1, int(round(step_cfg * sample_every / MECH_INTERNAL_STEP)))
    chosen = np.arange(0, step_count + 1, sample_stride, dtype=np.int64)
    if chosen[-1] != step_count:
        chosen = np.append(chosen, step_count)

    base_state = np.zeros(width, dtype=float)
    base_state[size : 2 * size] = p["actuator_mix"][actuator] * impulse
    if l_size > 0:
        base_state[2 * size : 2 * size + l_size] = p["latent_initial"]
        base_state[2 * size + l_size :] = p["latent_actuator"][actuator] * impulse

    if initial_perturbations is None:
        B = 1
        states_cur = base_state[None, :].copy()
    else:
        B = 1 + len(initial_perturbations)
        states_cur = np.repeat(base_state[None, :], B, axis=0)
        states_cur[1:, : 2 * size] += initial_perturbations

    all_states = np.empty((step_count + 1, B, width), dtype=float)
    all_states[0] = states_cur
    nl_type = p["nonlinearity"]
    nl_str = p["nonlinear_strength"]
    feedback = p["latent_feedback"]
    h = MECH_INTERNAL_STEP
    op_T = op.T

    def deriv(t: float, s: np.ndarray) -> np.ndarray:
        pos = s[:, :size]
        if nl_type == 0:
            nl = nl_str * (pos ** 3)
        elif nl_type == 1:
            nl = nl_str * np.sign(pos) * (pos ** 2)
        else:
            nl = nl_str * (np.tanh(1.4 * pos) - pos)
        d = s @ op_T + (drive_amp * math.sin(2.0 * math.pi * drive_rate * t)) * forcing[None, :]
        d[:, size : 2 * size] -= nl
        if l_size > 0:
            lp = s[:, 2 * size : 2 * size + l_size]
            lv = s[:, 2 * size + l_size :]
            intensity = lp[:, p_first] * lp[:, p_second] + lv[:, p_first] * lv[:, p_second] * inv_ref2
            d[:, size : 2 * size] -= intensity @ feedback.T
        return d

    for idx in range(step_count):
        t = idx * h
        k1 = deriv(t, states_cur)
        k2 = deriv(t + 0.5 * h, states_cur + 0.5 * h * k1)
        k3 = deriv(t + 0.5 * h, states_cur + 0.5 * h * k2)
        k4 = deriv(t + h, states_cur + h * k3)
        states_cur = states_cur + (h / 6.0) * (k1 + 2.0 * k2 + 2.0 * k3 + k4)
        all_states[idx + 1] = states_cur

    sampled = all_states[chosen]  # (T_obs, B, width)
    if p["kind"] == "world":
        main_pred = np.tanh(0.85 * (sampled[:, :, :size] @ p["sensor_mix"].T + p["sensor_bias"]))
    else:
        main_pred = np.tanh(sampled[:, :, :size] @ p["observation_main"].T + p["bias_main"])

    # Port fields on internal grid: (step_count + 1, B, 4)
    ports = all_states[:, :, :size] @ p["actuator_mix"].T
    if l_size > 0:
        ports = ports + all_states[:, :, 2 * size : 2 * size + l_size] @ p["latent_port_mix"].T
    internal_times = np.arange(step_count + 1, dtype=float) * h
    return internal_times[chosen], chosen, main_pred, ports


def _apply_resonator_trace(
    port_field: np.ndarray,
    sample_indices: np.ndarray,
    center: float,
    quality: float,
    gain: float,
) -> np.ndarray:
    """Apply exact FOH damped resonator kernel matching engine.py:_apply_instrument."""
    omega = 2.0 * math.pi * float(center)
    m00, m01, m10, m11, a0, a1, b0, b1 = _resonator_kernel(omega, float(quality), MECH_INTERNAL_STEP)
    n = len(port_field)
    pos = 0.0
    vel = 0.0
    resp = np.empty(n, dtype=float)
    quad = np.empty(n, dtype=float)
    last = n - 1
    for idx in range(n):
        resp[idx] = pos
        quad[idx] = vel / omega
        leading = float(port_field[idx])
        trailing = float(port_field[idx + 1]) if idx < last else leading
        pos, vel = (
            m00 * pos + m01 * vel + a0 * leading + b0 * trailing,
            m10 * pos + m11 * vel + a1 * leading + b1 * trailing,
        )
    s_resp = float(gain) * resp[sample_indices]
    s_quad = float(gain) * quad[sample_indices]
    energy = 0.5 * (s_resp ** 2 + s_quad ** 2)
    return np.column_stack((s_resp, s_quad, energy))


class MechanicsExactLikelihood(ExactLikelihoodModel):
    """Exact sensor + AR(1) nuisance + resonator port likelihood for Mechanics."""

    gym_name = "mechanics"

    def __init__(self, level_spec: Any | None = None, *, port_sigma: float = 5e-4) -> None:
        super().__init__(level_spec)
        self.port_sigma = float(_world_param(level_spec, "port_sigma", port_sigma))

    @staticmethod
    def _parse_resonator_spec(spec: Any) -> tuple[float, float, int, float]:
        if isinstance(spec, Sequence) and not isinstance(spec, (str, bytes)):
            r, c = spec[0], spec[1]
            return float(r["center"]), float(r["quality"]), int(c["port"]), float(c.get("gain", 1.0))
        if "resonator" in spec and "coupler" in spec:
            return (
                float(spec["resonator"]["center"]),
                float(spec["resonator"]["quality"]),
                int(spec["coupler"]["port"]),
                float(spec["coupler"].get("gain", 1.0)),
            )
        if "components" in spec:
            r, c = spec["components"]
            return float(r["center"]), float(r["quality"]), int(c["port"]), float(c.get("gain", 1.0))
        return (
            float(spec["center"]),
            float(spec["quality"]),
            int(spec["port"]),
            float(spec.get("gain", 1.0)),
        )

    def record_log_likelihood(self, params: Any, record: ObservedRecord) -> float:
        p = _mechanics_params_dict(params)
        initial_scale = float(record.config.get("initial_scale", 0.0))
        eps = 1e-4
        perturb = None
        if initial_scale > 0.0:
            perturb = eps * np.eye(2 * p["size"], dtype=float)
        _, chosen, main_pred, ports = _simulate_mechanics_batch(p, record.config, initial_perturbations=perturb)
        if not np.all(np.isfinite(main_pred)):
            return -1e12

        mean_main = main_pred[:, 0, :]  # (T_obs, 4)
        obs_main = np.column_stack([record.channels[f"c{i}"] for i in p["main_indices"]])
        resid_main = (obs_main - mean_main).ravel()
        sn = p["sensor_noise"]

        if initial_scale <= 0.0:
            ll_main = trace_log_likelihood_white(resid_main, sn)
        else:
            # Marginalize slow initial draw (x0, v0) ~ N(0, initial_scale^2 I) via Woodbury.
            # J0 has shape (T_obs * 4, 2 * size)
            J0 = ((main_pred[:, 1:, :] - main_pred[:, :1, :]) / eps).transpose(0, 2, 1).reshape(-1, 2 * p["size"])
            T_main = resid_main.size
            sw2 = sn * sn
            s02 = initial_scale * initial_scale
            # Sigma = sw2 I + s02 J0 J0^T -> M = I + (s02 / sw2) J0^T J0
            M = np.eye(2 * p["size"]) + (s02 / sw2) * (J0.T @ J0)
            sign, logdet_M = np.linalg.slogdet(M)
            if sign <= 0.0:
                return -1e12
            logdet_eff = T_main * math.log(sw2) + float(logdet_M)
            jr = J0.T @ resid_main
            quad_eff = float(np.dot(resid_main, resid_main)) / sw2 - (s02 / (sw2 * sw2)) * float(
                jr @ np.linalg.solve(M, jr)
            )
            ll_main = -0.5 * (T_main * math.log(2.0 * math.pi) + logdet_eff + quad_eff)

        # Nuisance AR(1) channel
        nuis_key = f"c{p['nuisance_index']}"
        if nuis_key in record.channels:
            phi = p["nuisance_ar"]
            nuis_sd = p["nuisance_innovation"] / math.sqrt(max(1.0 - phi * phi, 1e-12))
            ll_nuis = trace_log_likelihood_ar1(record.channels[nuis_key], 0.0, nuis_sd, phi)
        else:
            ll_nuis = 0.0

        # Resonator port outputs (p0, p1, p2)
        ll_ports = 0.0
        if record.instrument_readouts:
            items = (
                list(record.instrument_readouts.values())
                if isinstance(record.instrument_readouts, Mapping)
                else list(record.instrument_readouts)
            )
            for item in items:
                inst_spec = item.get("instrument", item)
                center, quality, port, gain = self._parse_resonator_spec(inst_spec)
                pred_port = _apply_resonator_trace(ports[:, 0, port], chosen, center, quality, gain)
                if "channels" in item:
                    ch_map = item["channels"]
                    obs_p0 = np.asarray(ch_map["p0"], dtype=float)
                    obs_p1 = np.asarray(ch_map["p1"], dtype=float)
                    ll_ports += trace_log_likelihood_white(obs_p0 - pred_port[:, 0], self.port_sigma)
                    ll_ports += trace_log_likelihood_white(obs_p1 - pred_port[:, 1], self.port_sigma)
                elif "rows" in item:
                    arr = np.asarray(item["rows"], dtype=float)
                    ll_ports += trace_log_likelihood_white(arr[:, 0] - pred_port[:, 0], self.port_sigma)
                    ll_ports += trace_log_likelihood_white(arr[:, 1] - pred_port[:, 1], self.port_sigma)

        return float(ll_main + ll_nuis + ll_ports)


def make_likelihood_model(gym_name: str, level_spec: Any | None = None) -> ExactLikelihoodModel:
    """Factory returning the exact likelihood model for the named gym."""
    key = str(gym_name).lower()
    if key in ("thermal", "thermal_v2", "v1-thermal"):
        return ThermalExactLikelihood(level_spec)
    if key in ("kinetics", "kinetics_v3", "v1-kinetics"):
        return KineticsExactLikelihood(level_spec)
    if key in ("gene_regulation", "gene", "gene_regulation_v2", "v1-gene-regulation"):
        return GeneExactLikelihood(level_spec)
    if key in ("mechanics", "v1-mechanics"):
        return MechanicsExactLikelihood(level_spec)
    raise ValueError(f"unknown gym name: {gym_name!r}")
